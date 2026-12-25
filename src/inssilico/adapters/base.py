"""The entire surface between the optimizer and the outside world.

Three protocols. `core` defines them and imports nothing from this package;
adapters implement them and may import freely from `core`. That direction is
the whole reason the test suite runs in seconds with no GPU.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..core.design import Design, Structure
from ..core.pssm import PSSM


class Designer(Protocol):
    """Proposes sequences given the current matrix."""

    def design(
        self, pssm: PSSM, n: int, rng: np.random.Generator | None = None
    ) -> list[Design]: ...


class Folder(Protocol):
    """Predicts the binder-target complex for each design."""

    def fold(self, designs: Sequence[Design], n_seeds: int = 1) -> list[Structure]: ...


class Scorer(Protocol):
    """Turns a design plus its structure into named numbers."""

    def score(
        self, designs: Sequence[Design], structures: Sequence[Structure | None]
    ) -> list[dict[str, float]]: ...
