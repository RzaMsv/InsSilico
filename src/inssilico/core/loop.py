"""The optimizer. Everything stateful lives here; everything else is a
pure function of its inputs.

State is exactly four things -- pssm, archive, iteration, rng -- which is
what makes a checkpoint cheap and a resume exact. These runs die at 3am;
resuming should cost nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .archive import Archive
from .cascade import Cascade, CascadeResult
from .convergence import ConvergenceMonitor
from .design import Design
from .pssm import PSSM
from .scoring import truncation_weights, weights_from_ranks


@dataclass
class LoopConfig:
    batch_size: int = 100
    max_iterations: int = 30
    eta: float = 0.2                 # PSSM learning rate
    tau: float = 0.3                 # selection temperature
    selection: str = "softmax"       # softmax | truncation
    keep_fraction: float = 0.2       # for truncation selection
    archive_fraction: float = 0.2    # share of each batch re-seeded from elites
    coef_half_life: float = 20.0
    coef_max: float = 0.8
    failure_penalty: float = 0.5
    use_failures: bool = True
    seed: int = 0


@dataclass
class IterationReport:
    iteration: int
    n_generated: int
    n_survived: int
    tier_counts: dict[str, int]
    mean_entropy: float
    best_primary: float
    archive_size: int
    archive_diversity: float
    best_sequence: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Loop:
    def __init__(
        self,
        pssm: PSSM,
        designer,
        cascade: Cascade,
        config: LoopConfig,
        archive: Archive | None = None,
        monitor: ConvergenceMonitor | None = None,
    ):
        self.pssm = pssm
        self.designer = designer
        self.cascade = cascade
        self.config = config
        self.archive = archive or Archive()
        self.monitor = monitor or ConvergenceMonitor()
        self.iteration = 0
        self.rng = np.random.default_rng(config.seed)
        self.history: list[IterationReport] = []
        self.seen: set[str] = set()

    # -- one iteration ----------------------------------------------------

    def step(self, on_tier: Callable[[str, int], None] | None = None) -> IterationReport:
        cfg = self.config
        self.iteration += 1

        n_archive = int(round(cfg.archive_fraction * cfg.batch_size))
        n_new = cfg.batch_size - n_archive

        designs = self.designer.design(self.pssm, n_new, rng=self.rng)
        designs = [
            Design(sequence=d.sequence, iteration=self.iteration, origin="designer")
            for d in designs
        ]
        for seed in self.archive.sample(n_archive, self.rng):
            designs.append(
                Design(
                    sequence=seed.sequence,
                    iteration=self.iteration,
                    parent=seed.id,
                    origin="archive",
                )
            )

        # content-addressed dedupe: re-folding a sequence is pure waste
        fresh, n_dup = [], 0
        for d in designs:
            if d.id in self.seen:
                n_dup += 1
                continue
            self.seen.add(d.id)
            fresh.append(d)

        result = self.cascade.run(fresh, progress=on_tier)
        self._update(result)
        self.archive.add(result.survivors)

        best = max(
            (d.scores.get("primary", float("-inf")) for d in result.survivors),
            default=float("-inf"),
        )
        best = 0.0 if best == float("-inf") else float(best)
        best_seq = (
            max(result.survivors,
                key=lambda d: d.scores.get("primary", float("-inf"))).sequence
            if result.survivors else ""
        )
        report = IterationReport(
            iteration=self.iteration,
            n_generated=len(fresh),
            n_survived=len(result.survivors),
            tier_counts=result.tier_counts,
            mean_entropy=self.pssm.mean_entropy(),
            best_primary=float(best),
            archive_size=len(self.archive.members),
            archive_diversity=self.archive.diversity(),
            best_sequence=best_seq,
        )
        self.history.append(report)
        self.monitor.record(report.mean_entropy, report.best_primary)
        return report

    def _update(self, result: CascadeResult) -> None:
        cfg = self.config
        survivors = result.survivors
        if not survivors:
            return
        ranks = np.array([d.scores.get("composite", 0.0) for d in survivors])
        if cfg.selection == "truncation":
            weights = truncation_weights(ranks, cfg.keep_fraction)
        else:
            weights = weights_from_ranks(ranks, cfg.tau)

        self.pssm.update(
            [d.sequence for d in survivors],
            weights,
            eta=cfg.eta,
            coef_half_life=cfg.coef_half_life,
            coef_max=cfg.coef_max,
            failures=result.failures() if cfg.use_failures else (),
            failure_penalty=cfg.failure_penalty,
        )

    # -- driving ----------------------------------------------------------

    def run(
        self,
        checkpoint_dir: str | Path | None = None,
        on_iteration: Callable[[IterationReport], None] | None = None,
    ) -> list[IterationReport]:
        for _ in range(self.config.max_iterations - self.iteration):
            report = self.step()
            if on_iteration:
                on_iteration(report)
            if checkpoint_dir:
                self.save(checkpoint_dir)
            done, why = self.monitor.converged()
            if done:
                report.tier_counts["converged"] = 1
                if on_iteration:
                    on_iteration(report)
                break
        return self.history

    # -- persistence ------------------------------------------------------

    def save(self, directory: str | Path) -> Path:
        d = Path(directory) / f"iter_{self.iteration:04d}"
        d.mkdir(parents=True, exist_ok=True)
        self.pssm.save(d / "pssm.npz")
        (d / "state.json").write_text(json.dumps({
            "iteration": self.iteration,
            "config": self.config.__dict__,
            "rng": self.rng.bit_generator.state,
            "seen": sorted(self.seen),
            "history": [h.to_dict() for h in self.history],
        }, indent=2, default=str))
        (d / "archive.json").write_text(json.dumps(
            [m.to_dict() for m in self.archive.members], indent=2
        ))
        return d

    def load_state(self, directory: str | Path) -> None:
        d = Path(directory)
        self.pssm = PSSM.load(d / "pssm.npz")
        state = json.loads((d / "state.json").read_text())
        self.iteration = state["iteration"]
        self.seen = set(state["seen"])
        self.history = [IterationReport(**h) for h in state["history"]]
        for h in self.history:
            self.monitor.record(h.mean_entropy, h.best_primary)
        archive = json.loads((d / "archive.json").read_text())
        self.archive.members = [
            Design(
                sequence=m["sequence"], iteration=m["iteration"],
                parent=m["parent"], origin=m["origin"], scores=m["scores"],
            )
            for m in archive
        ]
