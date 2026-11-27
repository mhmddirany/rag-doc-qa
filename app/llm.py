"""Answer generation: turn a question and retrieved passages into a cited answer."""

import re
from dataclasses import dataclass
from html import escape
from typing import Protocol

import anthropic
import httpx

from app.store import RetrievedChunk

SYSTEM_PROMPT = """\
You answer questions about the user's documents. The user message contains numbered \
passages retrieved from those documents, followed by a question.

How to answer:
- Use only the passages. If they don't contain the answer, say that the documents don't \
cover it, and stop. Don't fill gaps from general knowledge.
- End every sentence with the number of the passage it came from, in square brackets, \
such as [1] or [3]. Cite only passages you used.
- If passages disagree, say so and cite both.
- Be concise: a few sentences or a short list. Plain text, no headings."""

NOT_FOUND = "I couldn't find anything about that in the uploaded documents."
MISSING_KEY_HELP = (
    "No Anthropic API key found. Copy .env.example to .env, set ANTHROPIC_API_KEY, and "
    "restart the server. Or set RAG_GENERATOR=extractive to run without an API key."
)


class MissingCredentialsError(RuntimeError):
    """No API key or other Claude credentials are configured."""


@dataclass
class GeneratedAnswer:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False


class AnswerGenerator(Protocol):
    model_name: str

    def generate(self, question: str, passages: list[RetrievedChunk]) -> GeneratedAnswer: ...


def format_passages(passages: list[RetrievedChunk]) -> str:
    blocks = []
    for i, p in enumerate(passages, start=1):
        page = f' page="{p.page}"' if p.page is not None else ""
        blocks.append(f'<passage id="{i}" source="{escape(p.source)}"{page}>\n{p.text}\n</passage>')
    return "\n".join(blocks)


def build_user_message(question: str, passages: list[RetrievedChunk]) -> str:
    # The closing reminder matters for small local models, which follow the
    # most recent instruction much more reliably than the system prompt.
    return (
        f"<passages>\n{format_passages(passages)}\n</passages>\n\n"
        f"Question: {question}\n\n"
        "Answer from the passages only. End each sentence with its passage number "
        "in square brackets, such as [1]."
    )


_CITATION = re.compile(r"\[(\d+)\]")


def parse_citations(text: str, n_passages: int) -> list[int]:
    """Return the sorted, de-duplicated passage numbers cited in the answer."""
    found = {int(m) for m in _CITATION.findall(text)}
    return sorted(n for n in found if 1 <= n <= n_passages)


class ClaudeGenerator:
    """Calls the Claude Messages API."""

    def __init__(
        self,
        model: str,
        effort: str = "medium",
        max_tokens: int = 4096,
        api_key: str | None = None,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model_name = model
        self.effort = effort
        self.max_tokens = max_tokens
        # With no key passed, the SDK reads ANTHROPIC_API_KEY (or an `ant auth login` profile).
        self.client = client or (anthropic.Anthropic(api_key=api_key) if api_key else None)

    def _client(self) -> anthropic.Anthropic:
        if self.client is None:
            self.client = anthropic.Anthropic()
        return self.client

    def generate(self, question: str, passages: list[RetrievedChunk]) -> GeneratedAnswer:
        if not passages:
            return GeneratedAnswer(text=NOT_FOUND, model=self.model_name)

        try:
            response = self._client().beta.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                output_config={"effort": self.effort},
                # If the model declines for policy reasons, the API retries on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": build_user_message(question, passages)}],
            )
        except TypeError as exc:
            # The SDK raises TypeError when it finds no API key or other credentials.
            if "authentication" in str(exc).lower():
                raise MissingCredentialsError(MISSING_KEY_HELP) from exc
            raise
        except anthropic.CredentialsError as exc:
            # Raised when a credentials profile is configured but can't be loaded.
            raise MissingCredentialsError(f"{MISSING_KEY_HELP} ({exc})") from exc

        usage = response.usage
        if response.stop_reason == "refusal":
            return GeneratedAnswer(
                text="The model declined to answer this question.",
                model=response.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                refused=True,
            )

        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if response.stop_reason == "max_tokens":
            text += " …(answer truncated)"
        return GeneratedAnswer(
            text=text or NOT_FOUND,
            model=response.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )


class LocalModelError(RuntimeError):
    """The local model server is unreachable or rejected the request."""


class LocalGenerator:
    """Runs a free, local model through an OpenAI-compatible chat endpoint.

    Works with LM Studio (default, http://localhost:1234/v1) and Ollama
    (http://localhost:11434/v1). No API key and no cost; answers are slower and
    less reliable than Claude's on a laptop CPU.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        max_tokens: int = 1024,
        timeout: float = 180.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.max_tokens = max_tokens
        self.client = client or httpx.Client(timeout=timeout)

    def generate(self, question: str, passages: list[RetrievedChunk]) -> GeneratedAnswer:
        if not passages:
            return GeneratedAnswer(text=NOT_FOUND, model=self.model_name)

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(question, passages)},
            ],
            "temperature": 0.1,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        try:
            response = self.client.post(url, json=payload)
        except httpx.ConnectError as exc:
            raise LocalModelError(
                f"Can't reach the local model server at {self.base_url}. Start it first: "
                "in LM Studio run `lms server start`, or for Ollama run `ollama serve`."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LocalModelError(
                "The local model took too long to answer. Try a smaller model or a lower RAG_TOP_K."
            ) from exc

        if response.status_code != 200:
            raise LocalModelError(
                f"The local model server returned {response.status_code}: {response.text[:300]}. "
                f"Check that the model '{self.model_name}' is downloaded and RAG_LOCAL_MODEL "
                "matches its name."
            )

        data = response.json()
        text = (data["choices"][0]["message"].get("content") or "").strip()
        usage = data.get("usage") or {}
        return GeneratedAnswer(
            text=text or NOT_FOUND,
            model=data.get("model", self.model_name),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


class ExtractiveGenerator:
    """Offline fallback with no LLM: returns the best-matching passage as the answer.

    Useful for demos without an API key and as a baseline to compare Claude against.
    """

    model_name = "extractive-baseline"

    def generate(self, question: str, passages: list[RetrievedChunk]) -> GeneratedAnswer:
        if not passages:
            return GeneratedAnswer(text=NOT_FOUND, model=self.model_name)
        best = passages[0].text.strip()
        if len(best) > 600:
            best = best[:600].rsplit(" ", 1)[0] + " …"
        return GeneratedAnswer(text=f"{best} [1]", model=self.model_name)
