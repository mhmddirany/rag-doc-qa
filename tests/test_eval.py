from eval.run_eval import evaluate, load_cases


def test_eval_runs_offline_and_reports_metrics(settings):
    cases = load_cases()
    report = evaluate(settings, cases, k=5, generate=True)

    retrieval = report["retrieval"]
    assert retrieval["questions"] == sum(1 for c in cases if c.source)
    assert 0 <= retrieval["mrr"] <= retrieval["hit@5"] <= 1
    # Even the weak hashing embeddings should find the right document most of the time.
    assert retrieval["hit@5"] >= 0.7

    gen = report["generation"]
    assert set(gen) >= {"answer_accuracy", "citation_rate", "abstention_accuracy"}
    assert gen["citation_rate"] == 1.0  # the extractive baseline always cites [1]
