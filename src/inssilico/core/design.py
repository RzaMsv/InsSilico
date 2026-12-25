"""Immutable records that flow through the cascade."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


def sequence_id(sequence: str) -> str:
    """Stable short id. The cache is keyed on this, so it must not change."""
    return hashlib.sha256(sequence.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    reason: str = ""
    # 0-based indices the gate blames for a failure; used for negative evidence.
    positions: tuple[int, ...] = ()


@dataclass(frozen=True)
class Design:
    """One candidate sequence and everything learned about it."""

    sequence: str
    iteration: int = 0
    parent: str | None = None
    origin: str = "designer"          # designer | archive | seed
    scores: dict[str, float] = field(default_factory=dict)
    gates: tuple[GateResult, ...] = ()
    died_at: str | None = None        # tier name, or None if it survived

    @property
    def id(self) -> str:
        return sequence_id(self.sequence)

    @property
    def alive(self) -> bool:
        return self.died_at is None

    def failed_positions(self) -> tuple[int, ...]:
        out: list[int] = []
        for g in self.gates:
            if not g.passed:
                out.extend(g.positions)
        return tuple(sorted(set(out)))

    def with_scores(self, new: dict[str, float]) -> "Design":
        merged = dict(self.scores)
        merged.update(new)
        return replace(self, scores=merged)

    def with_gates(self, results: list[GateResult], tier: str) -> "Design":
        gates = self.gates + tuple(results)
        died = self.died_at
        if died is None and any(not r.passed for r in results):
            died = tier
        return replace(self, gates=gates, died_at=died)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sequence": self.sequence,
            "iteration": self.iteration,
            "parent": self.parent,
            "origin": self.origin,
            "scores": self.scores,
            "died_at": self.died_at,
            "gates": [
                {"name": g.name, "passed": g.passed, "reason": g.reason,
                 "positions": list(g.positions)}
                for g in self.gates
            ],
        }


@dataclass
class Structure:
    """What a Folder returns. Real adapters fill these from tool output.

    Only the fields the gates and scorers actually read are modelled here;
    `path` points at the predicted complex on disk for anything else.
    """

    design_id: str
    path: str | None = None
    # per-residue confidence over the binder chain, 0-1
    binder_plddt: np.ndarray | None = None
    complex_plddt: float = float("nan")
    # mean predicted aligned error across the binder/target interface, angstroms
    interface_pae: float = float("nan")
    iptm: float = float("nan")
    ipsae: float = float("nan")
    # RMSD of the predicted binder to the design backbone, angstroms
    binder_rmsd: float = float("nan")
    # 0-based target indices contacted by the binder
    target_contacts: frozenset[int] = frozenset()
    # realised disulfide pairs as 0-based binder index pairs
    disulfides: tuple[tuple[int, int], ...] = ()
    # free-form extras, e.g. prodigy_dg, boltz_affinity
    extra: dict[str, float] = field(default_factory=dict)
    # dispersion across seeds, filled when n_seeds > 1
    n_seeds: int = 1
    seed_spread: float = 0.0

    def metrics(self) -> dict[str, float]:
        out = {
            "complex_plddt": self.complex_plddt,
            "interface_pae": self.interface_pae,
            "iptm": self.iptm,
            "ipsae": self.ipsae,
            "binder_rmsd": self.binder_rmsd,
            "seed_spread": self.seed_spread,
        }
        out.update(self.extra)
        return {k: v for k, v in out.items() if v == v}  # drop NaN
