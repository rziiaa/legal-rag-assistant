"""Enregistre les résultats d'évaluation dans MLflow, pour les comparer dans son interface.

Usage :
    python -m lra.eval.track [--runs eval/runs] [--experiment lexcommande-eval]
    mlflow server --backend-store-uri sqlite:///mlflow.db   # interface sur http://127.0.0.1:5000

Les fichiers de eval/runs restent la source : ce script les relit et crée un run MLflow par fichier,
avec un run enfant par méthode de recherche ou par modèle. Un fichier déjà importé est ignoré, on peut
donc relancer le script après chaque nouvelle évaluation.

Ce qui est enregistré :
- recherche : méthode, configuration, commit, date du corpus ; hit@k, recall@k, MRR avec leurs
  intervalles de confiance, latence médiane ;
- génération : modèle, version du prompt, seuil, commit ; réponses correctes, refus justifiés et
  injustifiés, bonnes décisions, citations, avec intervalles de confiance ;
- relecture humaine : accord et kappa entre le juge et l'humain.

La latence d'un modèle hébergé n'est enregistrée que si le rapport indique qu'elle mesure la seule
requête (latency_scope = request_only). Avant ce correctif, elle incluait les pauses imposées par les
limites de débit et n'est donc pas comparable.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from lra.eval.generation import RUNS, agreement, normalize_verdict, read_jsonl, slug
from lra.generation.llm import PROVIDERS

DEFAULT_URI = "sqlite:///mlflow.db"
EXPERIMENT = "lexcommande-eval"
_STAMP = re.compile(r"_(\d{8}-\d{6})")


def metric_name(name: str) -> str:
    """MLflow refuse '@' dans les noms : hit@5 -> hit_at_5."""
    return name.replace("@", "_at_")


def flatten_metrics(summary: dict) -> dict[str, float]:
    """{'hit@5': {'mean': .8, 'ci95': [.6, .9]}, 'latency_ms_median': 18} -> métriques à plat."""
    out: dict[str, float] = {}
    for key, value in summary.items():
        name = metric_name(key)
        if isinstance(value, dict) and "mean" in value:
            out[name] = value["mean"]
            low, high = value.get("ci95", (None, None))
            if low is not None:
                out[f"{name}_ci_low"] = low
                out[f"{name}_ci_high"] = high
        elif isinstance(value, int | float) and not isinstance(value, bool):
            out[name] = value
    return out


def stamp_of(path: Path) -> str:
    m = _STAMP.search(path.name)
    return m.group(1) if m else ""


def prompt_version_of(model: str, runs_dir: Path) -> str | None:
    """Version du prompt lue dans le fichier de réponses du modèle (le plus récent s'il y en a plusieurs)."""
    files = sorted(runs_dir.glob(f"answers_{slug(model)}_*.jsonl"))
    for path in reversed(files):
        rows = read_jsonl(path)
        if rows and rows[0].get("prompt_version"):
            return rows[0]["prompt_version"]
    return None


def retrieval_runs(path: Path) -> tuple[dict, list[tuple[str, dict, dict]]]:
    """(paramètres du run parent, [(nom, paramètres, métriques) par méthode])."""
    data = json.loads(path.read_text(encoding="utf-8"))
    parent = {
        "kind": "retrieval",
        "split": data["split"],
        "k": data["k"],
        "corpus_date": data.get("corpus_date"),
        "git_commit": data.get("git_commit"),
        "n_answerable": data.get("n_answerable"),
    }
    children = []
    for method, summary in data["summary"].items():
        family, _, config = method.partition(":")
        params = {"method": family, "embedding_config": config or "none"}
        children.append((method, params, flatten_metrics(summary)))
    return parent, children


def generation_runs(path: Path, runs_dir: Path) -> tuple[dict, list[tuple[str, dict, dict]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    request_only = data.get("latency_scope") == "request_only"
    parent = {
        "kind": "generation",
        "split": data["split"],
        "threshold": data.get("threshold"),
        "git_commit": data.get("git_commit"),
        "latency_scope": data.get("latency_scope", "unknown"),
    }
    children = []
    for model, summary in data["summary"].items():
        metrics = flatten_metrics(summary)
        hosted = model.partition(":")[0] in PROVIDERS
        if hosted and not request_only:
            metrics.pop("latency_ms_median", None)
        params = {
            "model": model,
            "hosted": hosted,
            "prompt_version": prompt_version_of(model, runs_dir),
            "threshold": data.get("threshold"),
        }
        children.append((model, params, metrics))
    return parent, children


def review_metrics(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    pairs = [(normalize_verdict(r["verdict_juge"]), normalize_verdict(r["verdict_humain"])) for r in rows]
    res = agreement([(j, h) for j, h in pairs if h])
    return {"n_reviewed": res["n"], "agreement": res["agreement"], "kappa": res["kappa"]}


def already_imported(client, experiment_id: str, source: str) -> bool:
    found = client.search_runs([experiment_id], f"tags.source_file = '{source}'", max_results=1)
    return bool(found)


def import_runs(runs_dir: Path, tracking_uri: str, experiment: str) -> list[str]:
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.set_experiment(experiment)
    client = MlflowClient()
    imported = []

    for path in sorted(runs_dir.iterdir()):
        name = path.name
        if name.startswith("retrieval_") and path.suffix == ".json":
            parent, children = retrieval_runs(path)
        elif name.startswith("generation_") and path.suffix == ".json":
            parent, children = generation_runs(path, runs_dir)
        elif name.startswith("review_") and path.suffix == ".csv":
            parent, children = {"kind": "judge_review"}, []
        else:
            continue
        if already_imported(client, exp.experiment_id, name):
            continue

        tags = {"source_file": name, "run_stamp": stamp_of(path)}
        with mlflow.start_run(run_name=path.stem, tags=tags):
            mlflow.log_params({k: v for k, v in parent.items() if v is not None})
            if parent["kind"] == "judge_review":
                mlflow.log_metrics(review_metrics(path))
            mlflow.log_artifact(str(path))
            report = path.with_suffix(".md")
            if report.exists():
                mlflow.log_artifact(str(report))
            for child_name, params, metrics in children:
                with mlflow.start_run(run_name=child_name, nested=True, tags=tags):
                    merged = {**parent, **params}
                    mlflow.log_params({k: v for k, v in merged.items() if v is not None})
                    mlflow.log_metrics(metrics)
        imported.append(name)
    return imported


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--tracking-uri", default=DEFAULT_URI)
    p.add_argument("--experiment", default=EXPERIMENT)
    a = p.parse_args()
    imported = import_runs(a.runs, a.tracking_uri, a.experiment)
    for name in imported:
        print(f"importe : {name}")
    print(f"{len(imported)} fichier(s) importe(s) dans l'experience {a.experiment} ({a.tracking_uri})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
