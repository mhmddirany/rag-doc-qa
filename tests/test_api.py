from unittest.mock import MagicMock

import anthropic
import httpx


def upload(client, name: str, content: bytes):
    return client.post("/api/documents", files=[("files", (name, content, "text/plain"))])


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model": "fake-model", "documents": 0, "chunks": 0}


def test_index_page_is_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "RAG Document Q&amp;A" in res.text


def test_upload_list_and_delete(client):
    res = upload(client, "policy.md", b"Employees get 25 vacation days per year.")
    assert res.status_code == 200
    assert res.json() == [{"source": "policy.md", "chunks": 1}]
    assert client.get("/api/documents").json() == [{"source": "policy.md", "chunks": 1}]

    assert client.delete("/api/documents/policy.md").status_code == 200
    assert client.get("/api/documents").json() == []
    assert client.delete("/api/documents/policy.md").status_code == 404


def test_upload_rejects_unsupported_and_oversized_files(client):
    assert upload(client, "photo.jpg", b"\xff\xd8").status_code == 422
    assert upload(client, "big.txt", b"a" * (1024 * 1024 + 1)).status_code == 413


def test_ask_returns_answer_and_sources(client, generator):
    upload(client, "policy.md", b"Employees get 25 vacation days per year.")
    upload(client, "menu.txt", b"The cafeteria serves pasta on Fridays.")

    res = client.post("/api/ask", json={"question": "How many vacation days?", "top_k": 2})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "Answer based on the documents [1]."
    assert body["model"] == "fake-model"
    assert body["cited_ids"] == [1]
    assert body["sources"][0]["source"] == "policy.md"
    assert body["sources"][0]["cited"] is True
    assert body["sources"][1]["cited"] is False
    question, passages = generator.calls[-1]
    assert question == "How many vacation days?"
    assert len(passages) == 2


def test_ask_validates_input(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "q", "top_k": 99}).status_code == 422


def test_ask_maps_auth_error_to_502(client, pipeline):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(401, request=request)
    pipeline.generator = MagicMock(model_name="m")
    pipeline.generator.generate.side_effect = anthropic.AuthenticationError(
        "bad key", response=response, body=None
    )
    upload(client, "a.txt", b"text")
    res = client.post("/api/ask", json={"question": "q"})
    assert res.status_code == 502
    assert "ANTHROPIC_API_KEY" in res.json()["detail"]


def test_load_sample_documents(client):
    res = client.post("/api/documents/sample")
    assert res.status_code == 200
    names = {d["source"] for d in res.json()}
    assert names == {"employee_handbook.md", "orbit_product_faq.md", "incident_runbook.txt"}


def test_ask_without_api_key_returns_503_with_help(client, pipeline):
    from app.llm import MISSING_KEY_HELP, MissingCredentialsError

    pipeline.generator = MagicMock(model_name="m")
    pipeline.generator.generate.side_effect = MissingCredentialsError(MISSING_KEY_HELP)
    upload(client, "a.txt", b"text")
    res = client.post("/api/ask", json={"question": "q"})
    assert res.status_code == 503
    assert ".env" in res.json()["detail"]
