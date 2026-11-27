import json

import httpx
import pytest

from app.llm import NOT_FOUND, LocalGenerator, LocalModelError
from app.store import RetrievedChunk

PASSAGES = [RetrievedChunk("Employees get 25 days.", "handbook.md", None, 0, 0.8)]


def make_generator(handler) -> LocalGenerator:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return LocalGenerator(base_url="http://local:1234/v1/", model="qwen", client=client)


def test_sends_openai_style_request_and_parses_answer():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "qwen",
                "choices": [{"message": {"role": "assistant", "content": " 25 days [1]. "}}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 6},
            },
        )

    answer = make_generator(handler).generate("How many days?", PASSAGES)

    assert seen["url"] == "http://local:1234/v1/chat/completions"
    assert seen["body"]["model"] == "qwen"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]
    assert "Employees get 25 days." in seen["body"]["messages"][1]["content"]
    assert answer.text == "25 days [1]."
    assert (answer.input_tokens, answer.output_tokens) == (90, 6)


def test_server_not_running_gives_helpful_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LocalModelError, match="lms server start"):
        make_generator(handler).generate("q", PASSAGES)


def test_unknown_model_gives_helpful_error():
    def handler(request):
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(LocalModelError, match="RAG_LOCAL_MODEL"):
        make_generator(handler).generate("q", PASSAGES)


def test_no_passages_skips_the_model():
    def handler(request):  # pragma: no cover - must not be called
        raise AssertionError("model should not be called")

    assert make_generator(handler).generate("q", []).text == NOT_FOUND
