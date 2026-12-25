"""Rank fusion and the conversion from scores to PSSM update weights.

Two rules, both learned the hard way:

* Never weight-sum raw metrics. ipSAE, pLDDT, RMSD and a dG are in
  incommensurate units, so any weighted sum silently encodes an arbitrary
  exchange rate between them. Rank each metric within the batch instead.
* Never use an absolute reward. As the population improves, an absolute
  score drifts and the matrix chases its own tail. Normalise within batch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MetricSpec:
    """One term of the composite score."""

    name: str
    higher_is_better: bool = True
    weight: float = 1.0


def rank_within_batch(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """Average ranks in [0, 1], 1.0 being best. NaN sinks to worst."""
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    out = np.zeros_like(v)
    if not finite.any():
        return out
    x = v[finite]
    if not higher_is_better:
        x = -x
    order = x.argsort()
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties so identical values do not get an arbitrary ordering
    for value in np.unique(x):
        mask = x == value
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    ranks = ranks / max(len(x) - 1, 1)
    out[finite] = ranks
    return out


def composite_rank(
    score_dicts: list[dict[str, float]], specs: list[MetricSpec]
) -> np.ndarray:
    """Weighted mean of per-metric ranks. Returns one value per design."""
    if not score_dicts:
        return np.zeros(0)
    total = np.zeros(len(score_dicts))
    total_w = 0.0
    for spec in specs:
        values = np.array(
            [d.get(spec.name, np.nan) for d in score_dicts], dtype=float
        )
        if not np.isfinite(values).any():
            continue
        total += spec.weight * rank_within_batch(values, spec.higher_is_better)
        total_w += spec.weight
    return total / total_w if total_w > 0 else total


def weights_from_ranks(ranks: np.ndarray, tau: float = 0.3) -> np.ndarray:
    """Softmax over composite rank. `tau` is the selection temperature.

    Small tau is greedy and collapses diversity fast; large tau keeps the
    matrix broad. This and the learning rate are the two knobs that decide
    exploration against exploitation, so they belong in the ablation.
    """
    r = np.asarray(ranks, dtype=float)
    if r.size == 0:
        return r
    if tau <= 0:
        out = np.zeros_like(r)
        out[int(r.argmax())] = 1.0
        return out
    z = (r - r.max()) / tau
    w = np.exp(z)
    s = w.sum()
    return w / s if s > 0 else np.full_like(r, 1.0 / len(r))


def truncation_weights(ranks: np.ndarray, keep_fraction: float = 0.2) -> np.ndarray:
    """Plain cross-entropy-method selection: uniform over the top fraction."""
    r = np.asarray(ranks, dtype=float)
    if r.size == 0:
        return r
    k = max(1, int(round(keep_fraction * len(r))))
    out = np.zeros_like(r)
    out[np.argsort(-r)[:k]] = 1.0 / k
    return out
