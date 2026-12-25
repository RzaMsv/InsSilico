"""In-silico-free stand-ins, so the loop can be developed and tested without
a GPU, a ProteinMPNN checkout or a network.

The mock folder scores a design by its distance to a hidden target sequence.
That makes convergence verifiable: a working loop must walk the matrix
toward the hidden sequence, and the tests assert exactly that.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.design import Design, Structure
from ..core.pssm import ALPHABET, PSSM


class MockDesigner:
    """Samples straight from the matrix, honouring the mutable mask."""

    def __init__(self, reference: str, temperature: float = 1.0):
        self.reference = reference
        self.temperature = temperature

    def design(self, pssm: PSSM, n: int, rng=None) -> list[Design]:
        rng = rng or np.random.default_rng()
        out = []
        p = pssm.bias ** (1.0 / max(self.temperature, 1e-6))
        p[:, ALPHABET.index("X")] = 0.0      # real MPNN never emits X
        p = p / p.sum(axis=1, keepdims=True)
        for _ in range(n):
            chars = []
            for i in range(pssm.length):
                if not pssm.mutable[i]:
                    chars.append(self.reference[i])
                else:
                    chars.append(ALPHABET[rng.choice(len(ALPHABET), p=p[i])])
            out.append(Design(sequence="".join(chars)))
        return out


class MockFolder:
    """Synthesises a Structure whose quality tracks distance to `hidden`."""

    def __init__(
        self,
        hidden: str,
        epitope: Sequence[int] = (),
        disulfides: Sequence[tuple[int, int]] = (),
        noise: float = 0.05,
        seed: int = 0,
    ):
        self.hidden = hidden
        self.epitope = list(epitope)
        self.disulfides = [tuple(p) for p in disulfides]
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def _identity(self, seq: str) -> float:
        n = min(len(seq), len(self.hidden))
        if n == 0:
            return 0.0
        return sum(1 for a, b in zip(seq, self.hidden) if a == b) / n

    def _contacts(self, q: float) -> list[int]:
        """How much of the epitope a design of quality `q` reaches.

        Continuous, so a loop can climb into the gate rather than needing
        to clear it by luck on the first batch.
        """
        if not self.epitope:
            return []
        n = int(np.clip(round(q * 2.0 * len(self.epitope)), 1, len(self.epitope)))
        return self.epitope[:n]

    def fold(self, designs: Sequence[Design], n_seeds: int = 1) -> list[Structure]:
        out = []
        for d in designs:
            q = self._identity(d.sequence)
            jitter = self.rng.normal(0, self.noise / max(n_seeds, 1) ** 0.5)
            q_obs = float(np.clip(q + jitter, 0.0, 1.0))

            # better designs: higher confidence, lower PAE, lower RMSD
            structure = Structure(
                design_id=d.id,
                binder_plddt=np.full(len(d.sequence), 0.45 + 0.5 * q_obs),
                complex_plddt=0.45 + 0.5 * q_obs,
                interface_pae=float(np.clip(18.0 - 15.0 * q_obs, 0.5, 30.0)),
                iptm=q_obs * 0.9,
                ipsae=q_obs,
                binder_rmsd=float(np.clip(4.0 - 3.5 * q_obs, 0.2, 10.0)),
                target_contacts=frozenset(self._contacts(q_obs)),
                disulfides=tuple(self.disulfides) if "C" in d.sequence or not
                self.disulfides else (),
                n_seeds=n_seeds,
                seed_spread=float(abs(jitter)),
                extra={"prodigy_dg": -4.0 - 8.0 * q_obs},
            )
            out.append(structure)
        return out


class MockScorer:
    """Passes the structure's own metrics through unchanged."""

    def score(self, designs, structures) -> list[dict[str, float]]:
        return [s.metrics() if s is not None else {} for s in structures]
