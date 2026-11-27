from types import SimpleNamespace
from unittest.mock import MagicMock

from app.llm import (
    NOT_FOUND,
    ClaudeGenerator,
    ExtractiveGenerator,
    build_user_message,
    parse_citations,
)
from app.store import RetrievedChunk


def chunk(text: str, source: str = "doc.md", page: int | None = None) -> RetrievedChunk:
    return RetrievedChunk(text=text, source=source, page=page, chunk_index=0, score=0.9)


def fake_response(text: str = "It is 25 days [1].", stop_reason: str = "end_turn"):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=120, output_tokens=12),
    )


def test_user_message_numbers_passages_and_escapes_source():
    msg = build_user_message("Q?", [chunk("first", 'a"b.md'), chunk("second", "c.pdf", page=2)])
    assert '<passage id="1" source="a&quot;b.md">' in msg
    assert '<passage id="2" source="c.pdf" page="2">' in msg
    assert "Question: Q?" in msg
    assert msg.endswith("such as [1].")


def test_parse_citations_dedupes_and_drops_out_of_range():
    assert parse_citations("A [2]. B [1][2]. C [9]. D [0].", n_passages=3) == [1, 2]


def test_claude_generator_sends_expected_request():
    client = MagicMock()
    client.beta.messages.create.return_value = fake_response()
    gen = ClaudeGenerator(model="claude-opus-5-5", effort="low", client=client)

    answer = gen.generate("How many days?", [chunk("25 days of leave")])

    kwargs = client.beta.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["fallbacks"] == "default"
    assert "25 days of leave" in kwargs["messages"][0]["content"]
    assert answer.text == "It is 25 days [1]."
    assert (answer.input_tokens, answer.output_tokens) == (120, 12)
    assert not answer.refused


def test_claude_generator_handles_refusal():
    client = MagicMock()
    client.beta.messages.create.return_value = fake_response("", stop_reason="refusal")
    answer = ClaudeGenerator(model="m", client=client).generate("q", [chunk("x")])
    assert answer.refused
    assert "declined" in answer.text


def test_claude_generator_skips_api_call_without_passages():
    client = MagicMock()
    answer = ClaudeGenerator(model="m", client=client).generate("q", [])
    assert answer.text == NOT_FOUND
    client.beta.messages.create.assert_not_called()


def test_extractive_generator_returns_top_passage_with_citation():
    answer = ExtractiveGenerator().generate("q", [chunk("best"), chunk("second")])
    assert answer.text == "best [1]"


def test_missing_api_key_raises_clear_error(monkeypatch, tmp_path):
    import pytest

    from app.llm import MissingCredentialsError

    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))  # no saved profiles
    gen = ClaudeGenerator(model="m")  # builds its client lazily, like the app does
    with pytest.raises(MissingCredentialsError, match="ANTHROPIC_API_KEY"):
        gen.generate("q", [chunk("x")])
