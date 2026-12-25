"""Elite store.

A PSSM is a factorised distribution and cannot represent epistasis: it has
no way to say "E at 14 is good only if K at 22". Since binding interfaces
are full of cooperative contacts, that is a real ceiling on the method.

The cheap mitigation is to keep whole sequences as well as the matrix and
re-seed part of every batch from them, so good combinations survive even
when the marginals cannot express them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .design import Design


def hamming(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


@dataclass
class Archive:
    capacity: int = 200
    min_distance: int = 1          # reject near-duplicates
    members: list[Design] = field(default_factory=list)

    def add(self, designs: list[Design], rank_key: str = "primary") -> int:
        added = 0
        for d in designs:
            if not d.alive:
                continue
            if any(hamming(d.sequence, m.sequence) < self.min_distance
                   for m in self.members):
                continue
            self.members.append(d)
            added += 1
        self.members.sort(key=lambda m: m.scores.get(rank_key, 0.0), reverse=True)
        del self.members[self.capacity:]
        return added

    def best(self, n: int = 1) -> list[Design]:
        return self.members[:n]

    def sample(self, n: int, rng: np.random.Generator) -> list[Design]:
        """Draw seeds for the next batch, biased toward the better members."""
        if not self.members or n <= 0:
            return []
        k = min(n, len(self.members))
        # rank-proportional, so the tail still gets drawn occasionally
        p = 1.0 / (1.0 + np.arange(len(self.members)))
        p = p / p.sum()
        idx = rng.choice(len(self.members), size=k, replace=False, p=p)
        return [self.members[i] for i in idx]

    def diversity(self) -> float:
        """Mean pairwise Hamming distance; a convergence diagnostic."""
        if len(self.members) < 2:
            return 0.0
        seqs = [m.sequence for m in self.members[:50]]
        d = [hamming(a, b) for i, a in enumerate(seqs) for b in seqs[i + 1:]]
        return float(np.mean(d)) if d else 0.0
