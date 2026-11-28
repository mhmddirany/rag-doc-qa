# RAG Document Q&A

[![CI](https://github.com/mhmddirany/rag-doc-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/mhmddirany/rag-doc-qa/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Tests: 42](https://img.shields.io/badge/tests-42%20passing-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**In short:** a web app that answers questions about your own documents (PDFs, notes, company policies) and shows the exact passage behind every answer. It runs for free on a local AI model, or with the Claude API, and it measures its own accuracy with an evaluation suite.

**What this project shows**

- **Building an AI application end to end:** document ingestion, vector search, prompting a language model, a REST API and a web UI.
- **Measuring AI quality, not guessing:** a 20-question evaluation set found real problems, and the fixes are backed by numbers. For example, one prompt change raised the share of answers with a source citation from about 50% to 100%.
- **Engineering practice:** 42 automated tests, CI on every push, Docker, and clear configuration.

![The app answering a question about the sample employee handbook, with the cited passage highlighted, running on a free local model](docs/screenshot.png)

**How it works, in one line:** upload documents, which are split into chunks and indexed in a vector database (Chroma); each question retrieves the most relevant chunks, and a language model (Claude, or a local model through LM Studio or Ollama) answers using only those chunks, with inline citations like `[2]`.

**Stack:** Python 3.12 · FastAPI · ChromaDB · sentence embeddings (all-MiniLM-L6-v2, ONNX) · Claude API (Anthropic SDK) · local LLMs via LM Studio/Ollama · pytest · Docker · GitHub Actions

---

## What it does

- **Ingest:** upload `.pdf`, `.md` or `.txt` files from the web UI or the API. Text is split into overlapping chunks, embedded, and stored in Chroma. PDF page numbers are kept for citations.
- **Ask:** your question is embedded, the most similar chunks are retrieved, and the language model writes an answer **using only those chunks**, with inline citations like `[2]`.
- **Show sources:** the UI lists every retrieved passage with its similarity score. Cited passages are highlighted, and clicking a citation scrolls to its passage.
- **Say "I don't know":** if the documents don't contain the answer, the model is told to say so instead of guessing.
- **Evaluate:** `python -m eval.run_eval` scores retrieval (hit@k, MRR) and, optionally, answers (accuracy, citation quality, abstention).
- **Run for free:** with `RAG_GENERATOR=local` the answers come from a small open model (for example Qwen2.5) running on your own machine through LM Studio or Ollama. No API key, no cost.
- **Run with no LLM at all:** with `RAG_GENERATOR=extractive` the app returns the best passage as the answer. This is also the baseline that the LLMs are compared against.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        U[Upload .pdf/.md/.txt] --> L[Loader<br/>pypdf / utf-8]
        L --> C[Chunker<br/>800 chars, 150 overlap]
        C --> E1[Embed<br/>MiniLM-L6-v2]
        E1 --> V[(Chroma<br/>cosine HNSW)]
    end
    subgraph Ask
        Q[Question] --> E2[Embed]
        E2 --> R[Top-k search]
        V --> R
        R --> P[Prompt with numbered passages]
        P --> LLM[Claude<br/>claude-opus-5-5]
        LLM --> A[Answer + citations]
        A --> S[Map citations to sources]
    end
```

| Module | Responsibility |
| --- | --- |
| [`app/loaders.py`](app/loaders.py) | Reads PDF (page by page), Markdown and text; rejects unsupported or empty files |
| [`app/chunking.py`](app/chunking.py) | Recursive splitter: paragraph → line → sentence → word boundaries, with overlap |
| [`app/embeddings.py`](app/embeddings.py) | Embedding functions: MiniLM (default) or a no-download hashing embedding for tests and CI |
| [`app/store.py`](app/store.py) | Chroma wrapper: add/replace/delete documents, similarity search with metadata |
| [`app/llm.py`](app/llm.py) | Prompt, Claude call, refusal handling, citation parsing, offline extractive baseline |
| [`app/rag.py`](app/rag.py) | The pipeline that wires retrieval and generation together |
| [`app/main.py`](app/main.py) | FastAPI routes, upload limits, API error mapping, static UI |
| [`eval/run_eval.py`](eval/run_eval.py) | Evaluation harness over [`eval/questions.jsonl`](eval/questions.jsonl) |

### Design decisions

- **Local embeddings, hosted LLM.** Embedding runs on CPU with a small ONNX model, so indexing is free and documents only leave the machine for the passages sent with a question.
- **Answer only from the passages.** The system prompt tells Claude to use only the passages, cite each claim, point out passages that disagree, and say when the documents don't answer the question. Passages go in XML tags with their source and page, so the model can tell them apart.
- **Citations are checked, not trusted.** Citation numbers are parsed from the answer and kept only if they point to a passage that was actually retrieved. The API returns `cited: true/false` for each source.
- **Re-uploading a file replaces it**, so the index never holds stale duplicates.
- **Generators are swappable.** Claude, the local model and the extractive baseline all follow the same small `AnswerGenerator` interface, and you pick one with an environment variable. The local generator calls the OpenAI-compatible endpoint that LM Studio and Ollama both serve, so one class covers both. Tests use a fake one, so the test suite never calls the network.
- **Failures are explicit.** Bad API keys, rate limits and network errors become clear HTTP errors (502/429/503), not stack traces. If the model declines a request, the response says so (`refused: true`). The request also turns on Claude's server-side fallback, which retries a declined request on a fallback model.

## Quick start

Requirements: Python 3.11+, and **either** an [Anthropic API key](https://console.anthropic.com/) with credits **or** a free local model (see [Run for free with a local model](#run-for-free-with-a-local-model)). Commands are for PowerShell on Windows; on macOS or Linux, activate with `source .venv/bin/activate` instead.

```powershell
git clone <your-repo-url> rag-doc-qa
cd rag-doc-qa
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env   # then put your ANTHROPIC_API_KEY in .env
uvicorn app.main:create_app --factory --reload
```

Open http://localhost:8000, click **Load sample documents**, and try:

- *How many vacation days do full-time employees get?*
- *What should I do if the sync queue depth is above 50,000?*
- *Can I get a refund on an annual plan?*
- *What is the office address in Lisbon?* (not in the documents, so the model should say so)

The sample documents describe a fictional company, Lumen Labs. Because they're invented, Claude can't know the answers from its training data, so a correct answer shows that retrieval worked.

No API key yet? Use a free local model (next section), or run `$env:RAG_GENERATOR="extractive"` before starting the server to get the no-LLM baseline.

### Run for free with a local model

**LM Studio** (default settings):

```powershell
lms get https://huggingface.co/lmstudio-community/Qwen2.5-1.5B-Instruct-GGUF
lms server start
```

**Or Ollama:**

```powershell
ollama pull qwen2.5:1.5b
```

Then put this in `.env` and start the server as above:

```ini
RAG_GENERATOR=local
RAG_LOCAL_MODEL=qwen2.5-1.5b-instruct
# For Ollama, also set:
# RAG_LOCAL_BASE_URL=http://localhost:11434/v1
# RAG_LOCAL_MODEL=qwen2.5:1.5b
```

Small local models are slower on a laptop CPU and follow the "cite your sources" and "say when you don't know" instructions less reliably than Claude. The eval below measures exactly how much less.

The first start downloads the embedding model (about 80 MB) to `~/.cache/chroma`.

### Docker

```powershell
docker compose up --build
```

The image downloads the embedding model at build time and runs as a non-root user. The vector index is kept in a named volume.

## API

Interactive docs are at http://localhost:8000/docs.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Status, model, and document/chunk counts |
| `GET` | `/api/documents` | List indexed documents |
| `POST` | `/api/documents` | Upload one or more files (`multipart/form-data`, field `files`) |
| `POST` | `/api/documents/sample` | Index the bundled sample documents |
| `DELETE` | `/api/documents/{source}` | Remove a document |
| `POST` | `/api/ask` | `{"question": "...", "top_k": 5}` → answer, sources, usage, latency |

```powershell
curl.exe -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" -d '{\"question\": \"Where is customer data stored?\"}'
```

```json
{
  "answer": "All customer data is stored in data centers in Frankfurt, Germany [1].",
  "sources": [
    {"id": 1, "source": "orbit_product_faq.md", "page": null, "score": 0.54, "text": "...", "cited": true}
  ],
  "model": "claude-opus-5-5",
  "latency_ms": 2140,
  "input_tokens": 1450,
  "output_tokens": 24,
  "refused": false,
  "cited_ids": [1]
}
```

*(Example output; your wording, numbers and timings will differ.)*

## Evaluation

[`eval/questions.jsonl`](eval/questions.jsonl) has 20 questions about the sample documents. Seventeen have known answers. Three can't be answered from the documents, to test whether the model admits that.

```powershell
python -m eval.run_eval                  # retrieval only, free
python -m eval.run_eval --generate       # + answer quality, calls Claude (~20 short requests)
python -m eval.run_eval --embeddings hashing --chunk-size 300 -k 3   # compare settings
```

| Metric | What it measures |
| --- | --- |
| `source@1` | Top passage is from the right document |
| `hit@k` | A passage from the right document **that contains the answer** is in the top k |
| `mrr` | Mean reciprocal rank of that passage |
| `answer_accuracy` | The answer contains the expected fact |
| `citation_rate` | Answerable questions whose answer cites at least one passage |
| `citation_source_accuracy` | Cited passages come from the right document |
| `abstention_accuracy` | Unanswerable questions where the answer says the documents don't cover it |

### Retrieval results (measured)

| Embeddings | Chunk size | k | source@1 | hit@1 | hit@k | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| MiniLM (default) | 800 | 5 | 1.00 | 0.88 | **1.00** | **0.93** |
| MiniLM | 300 | 5 | 1.00 | 0.88 | 1.00 | 0.93 |
| MiniLM | 800 | 3 | 1.00 | 0.88 | 0.94 | 0.91 |
| Hashing (bag of words) | 800 | 5 | 1.00 | 0.88 | 0.94 | 0.91 |

What the numbers show: the right document is always ranked first, but in about 1 question out of 8 the passage holding the exact answer is ranked lower. For example, "yearly budget for courses, books and conferences" has to match "learning budget". That's why the app sends 5 passages to the model instead of 1. Semantic embeddings beat keyword hashing once k is small enough to matter.

### Answer results

| Generator | answer_accuracy | citation_rate | abstention_accuracy |
| --- | --- | --- | --- |
| Extractive baseline (top passage) | 0.82 | 1.00 | 0.00 |
| Local Qwen2.5 1.5B, first prompt | 0.94-1.00 | 0.47-0.53 | 1.00 |
| Local Qwen2.5 1.5B, final prompt (~3 s/answer on a laptop CPU) | 0.94 | **1.00** | 0.67 |
| Claude | run `python -m eval.run_eval --generate` with your API key | | |

The local model numbers come from three runs on a laptop (16 GB RAM, no real GPU); small models vary a little between runs.

**What the eval caught while building this:** the first version of the system prompt had an example sentence about vacation days. The 1.5B model copied that example word for word as its answer to an unrelated question. Replacing it with an abstract placeholder (`"<fact from passage 2> [2]."`) fixed that. The eval also found a bug in itself: the phrase matcher missed "does not contain", which counted a correct abstention as a failure. Citations were the next gap: with the first prompt the small model cited a source in only about half of its answers, and once it copied the placeholder itself into an answer. Moving the citation instruction to the end of the user message, right before the model answers, with a short example (`such as [1]`), raised the citation rate to 100%. The trade-off is that on one of the three unanswerable questions it now claims "Orbit Notes does not have an Android widget" instead of saying the documents don't mention it. That is a small hallucination the eval makes visible, and a stronger model such as Claude is the expected fix.

The baseline never abstains. It always returns *something*, which is exactly the failure that grounding instructions are meant to prevent. Every run is saved as JSON in `eval/results/`, so you can compare changes over time.

**Limits of this eval:** 20 questions over 3 short documents is a smoke test, not a benchmark. Answer accuracy is keyword-based, and abstention is detected with phrase matching. Both are simple and transparent, but they can miss correct paraphrases.

## Testing

```powershell
pytest -q          # 42 tests, ~2 s, no network or API key needed
ruff check .
```

The tests cover chunking edge cases, PDF/text loading (with a PDF generated in the test), vector store add/replace/delete/search, the Claude request shape and refusal handling (with a mocked client), every API route including error mapping, and an offline run of the eval harness. CI runs lint, tests and the retrieval eval on every push.

## Configuration

Settings come from environment variables or `.env` (see [`.env.example`](.env.example)).

| Variable | Default | Notes |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | none | Needed when `RAG_GENERATOR=claude` |
| `RAG_GENERATOR` | `claude` | `claude`, `local` (LM Studio/Ollama) or `extractive` (no LLM) |
| `RAG_LOCAL_BASE_URL` | `http://localhost:1234/v1` | LM Studio; Ollama is `http://localhost:11434/v1` |
| `RAG_LOCAL_MODEL` | `qwen2.5-1.5b-instruct` | Model name as the local server lists it |
| `RAG_CLAUDE_MODEL` | `claude-opus-5-5` | Any Claude model ID |
| `RAG_EFFORT` | `medium` | `low` / `medium` / `high`: trades answer depth for cost and latency |
| `RAG_EMBEDDINGS` | `default` | `default` (MiniLM) or `hashing` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `150` | Characters |
| `RAG_TOP_K` | `5` | Passages sent to the model |
| `RAG_CHROMA_DIR` | `data/chroma` | Where the index is stored |
| `RAG_MAX_UPLOAD_MB` | `20` | Per-file upload limit |

## Roadmap

- Hybrid search (BM25 + embeddings) and a cross-encoder re-ranker to raise hit@1
- Stream answers token by token to the UI
- LLM-as-judge grading for answer correctness, in place of keyword matching
- Multi-turn chat that remembers earlier questions
- OCR for scanned PDFs
- Prompt caching for repeated questions over the same documents

## Project layout

```
app/            FastAPI app, RAG pipeline, UI (app/static/index.html)
data/sample_docs/  Fictional documents for the demo and the eval
eval/           Evaluation questions and harness
tests/          pytest suite
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## License

MIT
