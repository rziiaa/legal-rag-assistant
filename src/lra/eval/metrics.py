"""Métriques de recherche et intervalles de confiance par bootstrap. Fonctions pures, testées."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence


def expected_of(question: dict) -> tuple[list[str], str]:
    """Articles attendus et mode : 'all' (tous nécessaires) ou 'any' (un seul suffit)."""
    if question.get("expected_all"):
        return question["expected_all"], "all"
    return question.get("expected_any", []), "any"


def hit_at_k(retrieved: Sequence[str], expected: Sequence[str], mode: str, k: int) -> float:
    top = set(retrieved[:k])
    if mode == "all":
        return float(all(e in top for e in expected))
    return float(any(e in top for e in expected))


def recall_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    if not expected:
        return 0.0
    top = set(retrieved[:k])
    return sum(e in top for e in expected) / len(expected)


def reciprocal_rank(retrieved: Sequence[str], expected: Sequence[str]) -> float:
    """1 / rang du premier article attendu trouvé (0 s'il n'est pas dans la liste)."""
    wanted = set(expected)
    for i, num in enumerate(retrieved, start=1):
        if num in wanted:
            return 1.0 / i
    return 0.0


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] | None = None,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261108,
) -> tuple[float, float, float]:
    """Moyenne (ou autre statistique) et intervalle de confiance percentile à 1 - alpha."""
    if not values:
        return (float("nan"), float("nan"), float("nan"))
    stat = stat or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo = samples[int((alpha / 2) * n_resamples)]
    hi = samples[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return (stat(values), lo, hi)


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 20261108
) -> tuple[float, float, float]:
    """Différence moyenne a - b sur les mêmes questions, avec intervalle de confiance.

    Si l'intervalle contient 0, on ne peut pas conclure qu'une méthode est meilleure.
    """
    if len(a) != len(b):
        raise ValueError("les deux séries doivent porter sur les mêmes questions")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    return bootstrap_ci(diffs, n_resamples=n_resamples, alpha=alpha, seed=seed)
