"""InsSilico -- adaptive PSSM-guided binder optimisation.

A closed-loop sequence optimiser: each round re-weights a position-specific
scoring matrix by how the last round's designs scored, so the generator's
prior moves toward the region of sequence space that is working.

Generic in the target and the binder: give it any two proteins, one to bind
and one to design.
"""

__version__ = "0.1.0"

from .core import (
    Archive, Cascade, ConvergenceMonitor, Design, Loop, LoopConfig,
    MetricSpec, PSSM, ResidueMap, Structure, Tier,
)

__all__ = [
    "Archive", "Cascade", "ConvergenceMonitor", "Design", "Loop",
    "LoopConfig", "MetricSpec", "PSSM", "ResidueMap", "Structure", "Tier",
    "__version__",
]
