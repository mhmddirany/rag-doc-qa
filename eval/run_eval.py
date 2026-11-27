"""Evaluate retrieval and (optionally) answer quality on the sample documents.

Retrieval metrics need no API key:
    python -m eval.run_eval

Add answer metrics by calling the configured generator (Claude by default, which
costs API credits: about 20 short requests), or a free local model:
    python -m eval.run_eval --generate
    python -m eval.run_eval --generate --generator local

Metrics:
- source@1: the top passage comes from the document that holds the answer.
- hit@k / mrr: rank of the first passage that is from the right document AND contains
  the expected answer text. This is stricter than document-level matching.
- answer_accuracy: the answer contains every expected keyword.
- citation_rate / citation_source_accuracy: the answer cites a passage, and a cited
  passage comes from the right document.
- abstention_accuracy: for questions the documents can't answer, the answer says so.

Each run indexes data/sample_docs into a throwaway Chroma directory, so it never
touches your real index.
"""

import argparse
import json
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.rag import build_pipeline

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = Path(__file__).parent / "questions.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"

# Phrases that signal the model said the documents don't contain the answer.
ABSTAIN = re.compile(
    r"couldn't find|could not find|don't (?:cover|contain|mention|say)|"
    r"doesn't (?:cover|contain|mention|say)|do(?:es)? not (?:cover|contain|mention|say)|"
    r"not (?:mentioned|covered|specified|included)|no information",
    re.IGNORECASE,
)


@dataclass
class Case:
    question: str
    source: str | None  # None = the documents don't answer it
    keywords: list[str]


def load_cases(path: Path = QUESTIONS) -> list[Case]:
    return [Case(**json.loads(line)) for line in path.read_text("utf-8").splitlines() if line]


def evaluate(settings: Settings, cases: list[Case], k: int, generate: bool) -> dict:
    pipeline = build_pipeline(settings)
    pipeline.ingest_directory(ROOT / settings.sample_docs_dir)

    answerable = [c for c in cases if c.source]
    source_hits1 = hits1 = hitsk = 0
    rr_total = 0.0
    rows = []

    for case in answerable:
        passages = pipeline.retrieve(case.question, k)
        source_hits1 += bool(passages) and passages[0].source == case.source
        # A passage is relevant if it comes from the right document AND contains the answer.
        relevant = [
            i
            for i, p in enumerate(passages, start=1)
            if p.source == case.source and all(kw.lower() in p.text.lower() for kw in case.keywords)
        ]
        rank = relevant[0] if relevant else None
        hits1 += rank == 1
        hitsk += rank is not None
        rr_total += 1 / rank if rank else 0.0
        rows.append({"question": case.question, "expected": case.source, "rank": rank})

    report: dict = {
        "config": {
            "embeddings": settings.embeddings,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "k": k,
        },
        "retrieval": {
            "questions": len(answerable),
            "source@1": round(source_hits1 / len(answerable), 3),
            "hit@1": round(hits1 / len(answerable), 3),
            f"hit@{k}": round(hitsk / len(answerable), 3),
            "mrr": round(rr_total / len(answerable), 3),
        },
        "retrieval_cases": rows,
    }

    if generate:
        report["config"]["model"] = pipeline.generator.model_name
        report["generation"], report["generation_cases"] = _evaluate_answers(pipeline, cases, k)
    return report


def _evaluate_answers(pipeline, cases: list[Case], k: int) -> tuple[dict, list[dict]]:
    correct = cited = cited_right = abstained = 0
    answerable = [c for c in cases if c.source]
    unanswerable = [c for c in cases if not c.source]
    in_tokens = out_tokens = 0
    latencies = []
    rows = []

    for case in cases:
        result = pipeline.ask(case.question, k)
        in_tokens += result.input_tokens
        out_tokens += result.output_tokens
        latencies.append(result.latency_ms)
        row = {"question": case.question, "answer": result.answer, "cited": result.cited_ids}

        if case.source:
            ok = all(kw.lower() in result.answer.lower() for kw in case.keywords)
            correct += ok
            if result.cited_ids:
                cited += 1
                cited_sources = {result.sources[i - 1].source for i in result.cited_ids}
                cited_right += case.source in cited_sources
            row["correct"] = ok
        else:
            ok = bool(ABSTAIN.search(result.answer))
            abstained += ok
            row["abstained"] = ok
        rows.append(row)

    latencies.sort()
    summary = {
        "answer_accuracy": round(correct / len(answerable), 3),
        "citation_rate": round(cited / len(answerable), 3),
        "citation_source_accuracy": round(cited_right / cited, 3) if cited else 0.0,
        "abstention_accuracy": round(abstained / len(unanswerable), 3) if unanswerable else None,
        "median_latency_ms": latencies[len(latencies) // 2],
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
    }
    return summary, rows


def print_report(report: dict) -> None:
    print("\nConfig:", json.dumps(report["config"]))
    print("\n| Retrieval metric | Value |\n|---|---|")
    for key, value in report["retrieval"].items():
        print(f"| {key} | {value} |")
    misses = [r for r in report["retrieval_cases"] if r["rank"] != 1]
    if misses:
        print("\nNot ranked first:")
        for r in misses:
            print(f"  - rank {r['rank']}: {r['question']}")
    if "generation" in report:
        print("\n| Answer metric | Value |\n|---|---|")
        for key, value in report["generation"].items():
            print(f"| {key} | {value} |")
        for r in report["generation_cases"]:
            if r.get("correct") is False or r.get("abstained") is False:
                print(f"\n  FAIL: {r['question']}\n    -> {r['answer'][:300]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--generate", action="store_true", help="also score generated answers")
    parser.add_argument("-k", type=int, default=5, help="passages to retrieve per question")
    parser.add_argument("--embeddings", choices=["default", "hashing"], default=None)
    parser.add_argument("--generator", choices=["claude", "local", "extractive"], default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    args = parser.parse_args(argv)

    overrides = {
        key: value
        for key, value in {
            "embeddings": args.embeddings,
            "generator": args.generator,
            "chunk_size": args.chunk_size,
        }.items()
        if value is not None
    }

    # ignore_cleanup_errors: on Windows, Chroma can still hold its files open at exit.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = Settings(chroma_dir=tmp, collection="eval", **overrides)
        report = evaluate(settings, load_cases(), args.k, args.generate)

    print_report(report)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), "utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
