"""Plateau detection.

Do not stop on "the sequences look similar". Track two curves and require
both to flatten: mean PSSM entropy, and best composite score over a sliding
window. These are also the two panels of the figure that shows the loop
working, so log them every iteration whether or not you stop on them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConvergenceMonitor:
    window: int = 5
    entropy_tol: float = 0.01      # bits
    score_tol: float = 1e-3
    min_iterations: int = 5
    entropy_history: list[float] = field(default_factory=list)
    best_history: list[float] = field(default_factory=list)

    def record(self, mean_entropy: float, best_score: float) -> None:
        self.entropy_history.append(float(mean_entropy))
        self.best_history.append(float(best_score))

    def converged(self) -> tuple[bool, str]:
        n = len(self.entropy_history)
        if n < max(self.min_iterations, self.window + 1):
            return False, ""
        ent = self.entropy_history[-(self.window + 1):]
        best = self.best_history[-(self.window + 1):]
        entropy_flat = abs(ent[0] - ent[-1]) < self.entropy_tol
        score_flat = (max(best) - best[0]) < self.score_tol
        if entropy_flat and score_flat:
            return True, (
                f"entropy moved {abs(ent[0]-ent[-1]):.4f} bits and best score "
                f"gained {max(best)-best[0]:.5f} over {self.window} iterations"
            )
        return False, ""
