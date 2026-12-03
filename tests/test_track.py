"""Import des résultats d'évaluation dans MLflow."""

import json

import pytest

from lra.eval.track import flatten_metrics, generation_runs, metric_name, retrieval_runs

SUMMARY = {
    "n": 40,
    "correct": {"mean": 0.5, "ci95": [0.3, 0.7], "n": 26},
    "latency_ms_median": 1297.1,
    "invalid_outputs": 0,
}


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_metric_name():
    assert metric_name("hit@10") == "hit_at_10"


def test_flatten_metrics():
    assert flatten_metrics(SUMMARY) == {
        "n": 40,
        "correct": 0.5,
        "correct_ci_low": 0.3,
        "correct_ci_high": 0.7,
        "latency_ms_median": 1297.1,
        "invalid_outputs": 0,
    }


def test_retrieval_runs_split_method_and_config(tmp_path):
    path = write(
        tmp_path / "retrieval_20261201-235953_test.json",
        {
            "split": "test",
            "k": 10,
            "git_commit": "abc",
            "summary": {"keyword": {"hit@5": {"mean": 0.27, "ci95": [0.1, 0.4]}}, "rerank:bge-m3": {}},
        },
    )
    parent, children = retrieval_runs(path)
    assert parent["kind"] == "retrieval" and parent["git_commit"] == "abc"
    assert children[0] == (
        "keyword",
        {"method": "keyword", "embedding_config": "none"},
        {
            "hit_at_5": 0.27,
            "hit_at_5_ci_low": 0.1,
            "hit_at_5_ci_high": 0.4,
        },
    )
    assert children[1][1] == {"method": "rerank", "embedding_config": "bge-m3"}


def test_hosted_latency_kept_only_when_measured_per_request(tmp_path):
    summary = {"groq:qwen/qwen3.8-27b": SUMMARY, "ministral-3:3b": SUMMARY}
    (tmp_path / "answers_ministral-3-3b_20261202-004225.jsonl").write_text(
        json.dumps({"model": "ministral-3:3b", "prompt_version": "answer_v1@ab06fdff5444"}) + "\n",
        encoding="utf-8",
    )
    old = write(tmp_path / "generation_1_test.json", {"split": "test", "threshold": None, "summary": summary})
    _, children = generation_runs(old, tmp_path)
    by_model = {name: (params, metrics) for name, params, metrics in children}
    assert "latency_ms_median" not in by_model["groq:qwen/qwen3.8-27b"][1]
    assert by_model["ministral-3:3b"][1]["latency_ms_median"] == 1297.1
    assert by_model["ministral-3:3b"][0]["prompt_version"] == "answer_v1@ab06fdff5444"
    assert by_model["groq:qwen/qwen3.8-27b"][0]["hosted"] is True

    new = write(
        tmp_path / "generation_2_test.json",
        {"split": "test", "threshold": None, "latency_scope": "request_only", "summary": summary},
    )
    _, children = generation_runs(new, tmp_path)
    assert all("latency_ms_median" in metrics for _, _, metrics in children)


def test_import_is_idempotent(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    import mlflow

    from lra.eval.track import import_runs

    runs = tmp_path / "runs"
    runs.mkdir()
    write(runs / "generation_20261202-011342_test.json", {"split": "test", "summary": {"qwen3:4b": SUMMARY}})
    (runs / "review_20261202-011155.csv").write_text(
        "id;modele;verdict_juge;verdict_humain\nq1;m;correcte;correcte\nq2;m;partielle;fausse\n",
        encoding="utf-8-sig",
    )
    monkeypatch.chdir(tmp_path)  # les artefacts MLflow s'écrivent dans le dossier courant
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert import_runs(runs, uri, "test-exp") == [
        "generation_20261202-011342_test.json",
        "review_20261202-011155.csv",
    ]
    assert import_runs(runs, uri, "test-exp") == []

    df = mlflow.search_runs(experiment_names=["test-exp"])
    assert len(df) == 3  # 2 runs parents + 1 run enfant (qwen3:4b)
    review = df[df["tags.source_file"] == "review_20261202-011155.csv"]
    assert review["metrics.agreement"].iloc[0] == 0.5
