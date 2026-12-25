"""Hard constraints. A gate answers pass/fail and says why.

Gates are deliberately a different type from scorers. The temptation is to
fold something like the epitope check into the composite score with a large
weight; don't. A weighted sum will eventually trade a confident complex at
the wrong site against a tentative one at the right site, and the loop will
enrich for designs that bind somewhere plausible and useless.
"""

from __future__ import annotations

import re
from typing import Protocol, Sequence

import numpy as np

from .design import Design, GateResult, Structure

GLYCOSYLATION = re.compile(r"N[^P][ST]")
KEX2 = re.compile(r"(KR|RR)")


class Gate(Protocol):
    name: str

    def __call__(self, design: Design, structure: Structure | None) -> GateResult: ...


# -- sequence-only gates, free, run before folding ------------------------


class NoNewCysteine:
    """Extra cysteines scramble an existing disulfide pattern."""

    name = "no_new_cysteine"

    def __init__(self, reference: str):
        self.allowed = sum(1 for c in reference if c == "C")

    def __call__(self, design: Design, structure=None) -> GateResult:
        idx = [i for i, c in enumerate(design.sequence) if c == "C"]
        if len(idx) <= self.allowed:
            return GateResult(self.name, True)
        return GateResult(
            self.name, False,
            f"{len(idx)} cysteines, reference has {self.allowed}",
            tuple(idx),
        )


class NoGlycosylationSequon:
    """N-X-S/T gets glycosylated in yeast; a glycan on the interface wastes a sort."""

    name = "no_glycosylation_sequon"

    def __call__(self, design: Design, structure=None) -> GateResult:
        hits = [m.start() for m in GLYCOSYLATION.finditer(design.sequence)]
        if not hits:
            return GateResult(self.name, True)
        return GateResult(
            self.name, False, f"sequon at {hits}", tuple(hits)
        )


class NoProteaseSite:
    """Dibasic KR/RR sites are cleaved in the yeast secretory pathway."""

    name = "no_protease_site"

    def __call__(self, design: Design, structure=None) -> GateResult:
        hits = [m.start() for m in KEX2.finditer(design.sequence)]
        if not hits:
            return GateResult(self.name, True)
        return GateResult(self.name, False, f"KEX2 site at {hits}", tuple(hits))


class FixedPositionsUnchanged:
    """Catches an index-mapping bug before it costs you a run."""

    name = "fixed_positions_unchanged"

    def __init__(self, reference: str, mutable: Sequence[bool]):
        self.reference = reference
        self.mutable = np.asarray(mutable, dtype=bool)

    def __call__(self, design: Design, structure=None) -> GateResult:
        bad = [
            i for i in range(len(self.reference))
            if not self.mutable[i] and design.sequence[i] != self.reference[i]
        ]
        if not bad:
            return GateResult(self.name, True)
        return GateResult(
            self.name, False, f"fixed positions changed: {bad}", tuple(bad)
        )


class LengthUnchanged:
    name = "length_unchanged"

    def __init__(self, reference: str):
        self.n = len(reference)

    def __call__(self, design: Design, structure=None) -> GateResult:
        ok = len(design.sequence) == self.n
        return GateResult(
            self.name, ok, "" if ok else f"length {len(design.sequence)} != {self.n}"
        )


# -- structure gates ------------------------------------------------------


class MonomerFold:
    """Did it stay the scaffold? Catches failures before the interface ones."""

    name = "monomer_fold"

    def __init__(self, max_rmsd: float = 1.5, min_plddt: float = 0.70):
        self.max_rmsd = max_rmsd
        self.min_plddt = min_plddt

    def __call__(self, design: Design, structure: Structure | None) -> GateResult:
        if structure is None:
            return GateResult(self.name, False, "no structure")
        rmsd = structure.binder_rmsd
        plddt = (
            float(np.mean(structure.binder_plddt))
            if structure.binder_plddt is not None
            else structure.complex_plddt
        )
        if rmsd == rmsd and rmsd > self.max_rmsd:
            return GateResult(self.name, False, f"binder rmsd {rmsd:.2f} A")
        if plddt == plddt and plddt < self.min_plddt:
            return GateResult(self.name, False, f"binder pLDDT {plddt:.2f}")
        return GateResult(self.name, True)


class DisulfideConnectivity:
    """Checks the pairing, not merely that cysteines exist.

    No standard confidence metric covers this, and for a scaffold whose whole
    premise is its disulfides a design that folds with the wrong connectivity
    is a failure the scores will happily call a success.
    """

    name = "disulfide_connectivity"

    def __init__(self, expected: Sequence[tuple[int, int]]):
        self.expected = {tuple(sorted(p)) for p in expected}

    def __call__(self, design: Design, structure: Structure | None) -> GateResult:
        if not self.expected:
            return GateResult(self.name, True)
        if structure is None:
            return GateResult(self.name, False, "no structure")
        got = {tuple(sorted(p)) for p in structure.disulfides}
        if got == self.expected:
            return GateResult(self.name, True)
        missing = self.expected - got
        blamed = tuple(sorted({i for pair in missing for i in pair}))
        return GateResult(
            self.name, False, f"expected {sorted(self.expected)}, got {sorted(got)}", blamed
        )


class EpitopeContact:
    """Is it on the intended site? A hard gate, never a score term."""

    name = "epitope_contact"

    def __init__(self, epitope: Sequence[int], min_fraction: float = 0.5):
        self.epitope = frozenset(int(i) for i in epitope)
        self.min_fraction = min_fraction

    def __call__(self, design: Design, structure: Structure | None) -> GateResult:
        if not self.epitope:
            return GateResult(self.name, True)
        if structure is None:
            return GateResult(self.name, False, "no structure")
        if not structure.target_contacts:
            return GateResult(self.name, False, "no interface contacts")
        hit = self.epitope & structure.target_contacts
        frac = len(hit) / len(self.epitope)
        if frac >= self.min_fraction:
            return GateResult(self.name, True)
        return GateResult(
            self.name, False, f"only {frac:.0%} of the epitope contacted"
        )


class MetricThreshold:
    """Generic numeric gate, configured from YAML."""

    def __init__(self, metric: str, minimum: float | None = None,
                 maximum: float | None = None):
        self.metric = metric
        self.minimum = minimum
        self.maximum = maximum
        self.name = f"threshold_{metric}"

    def __call__(self, design: Design, structure: Structure | None) -> GateResult:
        value = design.scores.get(self.metric)
        if value is None and structure is not None:
            value = structure.metrics().get(self.metric)
        if value is None or value != value:
            return GateResult(self.name, False, f"{self.metric} missing")
        if self.minimum is not None and value < self.minimum:
            return GateResult(self.name, False, f"{self.metric} {value:.3f} < {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            return GateResult(self.name, False, f"{self.metric} {value:.3f} > {self.maximum}")
        return GateResult(self.name, True)
