"""Tiered evaluation.

Each tier is (gates, folder, scorer, keep). Designs that fail a gate stop
there and carry the tier name and the blamed positions with them, because
where a design died is data, not bookkeeping: a sequence that failed the
epitope gate tells the matrix something specific about the position that
caused it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .design import Design, Structure
from .gates import Gate
from .scoring import MetricSpec, composite_rank


@dataclass
class Tier:
    name: str
    gates: list[Gate] = field(default_factory=list)
    folder: object | None = None          # Folder protocol, or None
    scorer: object | None = None          # Scorer protocol, or None
    n_seeds: int = 1
    keep_fraction: float = 1.0
    keep_n: int | None = None
    metrics: list[MetricSpec] = field(default_factory=list)


@dataclass
class CascadeResult:
    survivors: list[Design]
    all_designs: list[Design]
    structures: dict[str, Structure]
    tier_counts: dict[str, int]

    def failures(self) -> list[tuple[str, tuple[int, ...]]]:
        """(sequence, blamed positions) for everything that died at a gate."""
        return [
            (d.sequence, d.failed_positions())
            for d in self.all_designs
            if not d.alive and d.failed_positions()
        ]


class Cascade:
    def __init__(self, tiers: list[Tier], metrics: list[MetricSpec]):
        self.tiers = tiers
        self.metrics = metrics

    def run(
        self,
        designs: list[Design],
        progress: Callable[[str, int], None] | None = None,
    ) -> CascadeResult:
        alive = list(designs)
        dead: list[Design] = []
        structures: dict[str, Structure] = {}
        counts: dict[str, int] = {}

        for tier in self.tiers:
            if not alive:
                break

            if tier.folder is not None:
                folded = tier.folder.fold(alive, n_seeds=tier.n_seeds)
                for d, s in zip(alive, folded):
                    structures[d.id] = s

            if tier.scorer is not None:
                rows = tier.scorer.score(alive, [structures.get(d.id) for d in alive])
                alive = [d.with_scores(r) for d, r in zip(alive, rows)]
            else:
                alive = [
                    d.with_scores(structures[d.id].metrics())
                    if d.id in structures else d
                    for d in alive
                ]

            if tier.gates:
                checked = []
                for d in alive:
                    s = structures.get(d.id)
                    results = [g(d, s) for g in tier.gates]
                    checked.append(d.with_gates(results, tier.name))
                alive = [d for d in checked if d.alive]
                dead.extend(d for d in checked if not d.alive)

            # rank-truncate what is left before the next, costlier tier
            if alive and (tier.keep_n is not None or tier.keep_fraction < 1.0):
                specs = tier.metrics or self.metrics
                ranks = composite_rank([d.scores for d in alive], specs)
                k = tier.keep_n or max(1, int(round(tier.keep_fraction * len(alive))))
                k = min(k, len(alive))
                order = np.argsort(-ranks)
                kept_idx = set(order[:k].tolist())
                survivors, cut = [], []
                for i, d in enumerate(alive):
                    (survivors if i in kept_idx else cut).append(d)
                # being out-ranked is not a gate failure; mark it separately
                dead.extend(
                    replace(d, died_at=f"{tier.name}:rank") for d in cut
                )
                alive = survivors

            counts[tier.name] = len(alive)
            if progress:
                progress(tier.name, len(alive))

        # Two different numbers, for two different jobs.
        #
        # `composite` is a rank within this batch. That is what the PSSM
        # update must consume: an absolute reward drifts as the population
        # improves and the matrix then chases its own tail.
        #
        # `primary` is the raw value of the leading metric, sign-adjusted so
        # higher is better. Convergence detection and archive ordering must
        # use this one -- a rank is 1.0 for the best design of every batch,
        # so it can never show improvement across iterations.
        if alive:
            ranks = composite_rank([d.scores for d in alive], self.metrics)
            lead = self.metrics[0] if self.metrics else None
            out = []
            for d, r in zip(alive, ranks):
                extra = {"composite": float(r)}
                if lead is not None:
                    raw = d.scores.get(lead.name)
                    if raw is not None and raw == raw:
                        extra["primary"] = float(raw if lead.higher_is_better else -raw)
                out.append(d.with_scores(extra))
            alive = out

        return CascadeResult(
            survivors=alive,
            all_designs=alive + dead,
            structures=structures,
            tier_counts=counts,
        )
