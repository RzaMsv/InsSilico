"""The adaptive position-specific scoring matrix.

This is the only thing the loop carries between iterations besides the
archive. Two arrays:

    bias  (L, 21)  per-position amino-acid probabilities
    coef  (L,)     per-position trust, 0 = ignore the PSSM and let
                   ProteinMPNN's structural prior decide, 1 = PSSM only

`coef` is the adaptive parameter. It starts near zero everywhere and rises
at positions where the loop has accumulated evidence, which anneals the
search per position without touching the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# ProteinMPNN's alphabet, in its own order. Do not reorder.
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
N_AA = len(ALPHABET)
AA_INDEX = {a: i for i, a in enumerate(ALPHABET)}


def one_hot(sequence: str) -> np.ndarray:
    m = np.zeros((len(sequence), N_AA))
    for i, c in enumerate(sequence):
        m[i, AA_INDEX.get(c, AA_INDEX["X"])] = 1.0
    return m


@dataclass
class PSSM:
    bias: np.ndarray          # (L, 21), rows sum to 1
    coef: np.ndarray          # (L,), in [0, 1]
    mutable: np.ndarray       # (L,) bool; False positions are never changed
    # how many weighted observations each position has accumulated
    evidence: np.ndarray      # (L,)

    # -- construction -----------------------------------------------------

    @classmethod
    def from_sequences(
        cls,
        sequences: Sequence[str],
        mutable: Sequence[bool] | None = None,
        pseudocount: float = 0.01,
    ) -> "PSSM":
        """Build the initial matrix by aligning an equal-length library.

        Sample these from ProteinMPNN at temperature on the target backbone,
        not by random mutation of the parent: a fixed-rate random mutant
        library gives a matrix you could have written in closed form, and
        it encodes nothing about which positions tolerate what.
        """
        if not sequences:
            raise ValueError("no sequences")
        L = len(sequences[0])
        if any(len(s) != L for s in sequences):
            raise ValueError("sequences must be the same length")

        counts = np.zeros((L, N_AA))
        for s in sequences:
            counts += one_hot(s)
        counts += pseudocount
        bias = counts / counts.sum(axis=1, keepdims=True)

        mut = (
            np.ones(L, dtype=bool)
            if mutable is None
            else np.asarray(mutable, dtype=bool)
        )
        if mut.shape != (L,):
            raise ValueError("mutable mask length does not match sequences")

        return cls(
            bias=bias,
            coef=np.zeros(L),
            mutable=mut,
            evidence=np.zeros(L),
        )

    @property
    def length(self) -> int:
        return self.bias.shape[0]

    # -- the update -------------------------------------------------------

    def update(
        self,
        sequences: Sequence[str],
        weights: Sequence[float],
        eta: float = 0.2,
        coef_half_life: float = 20.0,
        coef_max: float = 0.8,
        failures: Iterable[tuple[str, tuple[int, ...]]] = (),
        failure_penalty: float = 0.5,
    ) -> None:
        """One estimation-of-distribution step.

        `weights` are already normalised and come from rank fusion over the
        batch, never from a raw score: an absolute reward drifts as the
        population improves and the matrix then chases its own tail.

        `failures` carries designs that died at a gate together with the
        positions blamed, so a hard rejection teaches the matrix something
        instead of vanishing.
        """
        if len(sequences) != len(weights):
            raise ValueError("sequences and weights differ in length")
        if not sequences:
            return

        w = np.asarray(weights, dtype=float)
        if w.sum() <= 0:
            return
        w = w / w.sum()

        observed = np.zeros_like(self.bias)
        for seq, wk in zip(sequences, w):
            if len(seq) != self.length:
                raise ValueError("sequence length does not match the matrix")
            observed += wk * one_hot(seq)

        # negative evidence from gate failures, at the blamed positions only
        for seq, positions in failures:
            oh = one_hot(seq)
            for i in positions:
                if 0 <= i < self.length and self.mutable[i]:
                    observed[i] -= failure_penalty * w.mean() * oh[i]

        observed = np.clip(observed, 0.0, None)
        rowsum = observed.sum(axis=1, keepdims=True)
        # positions with no signal this round keep their current distribution
        quiet = (rowsum[:, 0] <= 0)
        observed[quiet] = self.bias[quiet]
        rowsum[quiet] = 1.0
        observed = observed / rowsum

        upd = self.mutable[:, None]
        self.bias = np.where(upd, (1 - eta) * self.bias + eta * observed, self.bias)
        self.bias = self.bias / self.bias.sum(axis=1, keepdims=True)

        # evidence accrues only where something actually varied this round
        self.evidence = np.where(self.mutable & ~quiet, self.evidence + 1.0, self.evidence)
        # saturating anneal: coef -> coef_max as evidence grows
        self.coef = np.where(
            self.mutable,
            coef_max * (1.0 - 0.5 ** (self.evidence / coef_half_life)),
            1.0,  # fixed positions: trust the matrix completely
        )

    # -- diagnostics ------------------------------------------------------

    def entropy(self) -> np.ndarray:
        """Shannon entropy per position, in bits."""
        p = np.clip(self.bias, 1e-12, 1.0)
        return -(p * np.log2(p)).sum(axis=1)

    def mean_entropy(self, mutable_only: bool = True) -> float:
        e = self.entropy()
        return float(e[self.mutable].mean() if mutable_only else e.mean())

    def consensus(self) -> str:
        return "".join(ALPHABET[i] for i in self.bias.argmax(axis=1))

    # -- ProteinMPNN interchange -----------------------------------------

    def to_mpnn_dict(self, pdb_stem: str, chain: str) -> dict:
        """The structure ProteinMPNN's --pssm_jsonl expects.

        Keyed by PDB stem then chain. A file keyed by chain alone matches no
        structure and is silently ignored, which looks exactly like the PSSM
        having no effect.
        """
        log_odds = np.log(np.clip(self.bias, 1e-9, None) * N_AA)
        return {
            pdb_stem: {
                chain: {
                    "pssm_coef": self.coef.tolist(),
                    "pssm_bias": self.bias.tolist(),
                    "pssm_log_odds": log_odds.tolist(),
                }
            }
        }

    def write_mpnn_jsonl(self, path: str | Path, pdb_stem: str, chain: str) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_mpnn_dict(pdb_stem, chain)) + "\n")
        return path

    def write_fixed_positions_jsonl(
        self, path: str | Path, pdb_stem: str, chain: str
    ) -> Path:
        """Hard constraints go here, not into the matrix.

        Positions are ProteinMPNN's 1-based positions, which count up from
        the chain's lowest residue number -- not PDB residue numbers.
        """
        fixed = [int(i) + 1 for i in np.where(~self.mutable)[0]]
        path = Path(path)
        path.write_text(json.dumps({pdb_stem: {chain: fixed}}) + "\n")
        return path

    # -- persistence ------------------------------------------------------

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            bias=self.bias,
            coef=self.coef,
            mutable=self.mutable,
            evidence=self.evidence,
        )

    @classmethod
    def load(cls, path: str | Path) -> "PSSM":
        d = np.load(path)
        return cls(
            bias=d["bias"], coef=d["coef"],
            mutable=d["mutable"], evidence=d["evidence"],
        )
