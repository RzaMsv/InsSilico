"""End-to-end behaviour, on the mock. No GPU, no external tools.

The mock folder scores a design by its identity to a hidden sequence, so a
working loop must move the matrix toward that sequence. If these pass, the
optimiser is sound and only the adapters are in question.
"""

import numpy as np
import pytest

from inssilico.adapters.mock import MockDesigner, MockFolder, MockScorer
from inssilico.core.archive import Archive
from inssilico.core.cascade import Cascade, Tier
from inssilico.core.convergence import ConvergenceMonitor
from inssilico.core.loop import Loop, LoopConfig
from inssilico.core.pssm import PSSM
from inssilico.core.scoring import MetricSpec

HIDDEN = "ACDEFGHIKLMN"
START = "ACDWWWWWWWWW"      # shares the first three, far from the rest


def build(seed=0, **kw):
    mutable = np.ones(len(HIDDEN), dtype=bool)
    mutable[0] = False
    pssm = PSSM.from_sequences([START], mutable=mutable, pseudocount=0.8)
    folder = MockFolder(hidden=HIDDEN, epitope=[0, 1], noise=0.02, seed=seed)
    cascade = Cascade(
        [Tier(name="fold", folder=folder, scorer=MockScorer(), n_seeds=2)],
        [MetricSpec("ipsae", True), MetricSpec("interface_pae", False)],
    )
    cfg = LoopConfig(batch_size=60, max_iterations=20, eta=0.4, tau=0.2, seed=seed)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return Loop(pssm, MockDesigner(reference=START), cascade, cfg,
                archive=Archive(capacity=30),
                monitor=ConvergenceMonitor(window=4, min_iterations=5))


def identity(seq):
    return sum(1 for a, b in zip(seq, HIDDEN) if a == b) / len(HIDDEN)


def test_one_step_runs_and_reports():
    loop = build()
    r = loop.step()
    assert r.iteration == 1
    assert r.n_generated > 0
    assert np.isfinite(r.mean_entropy)


def test_loop_improves_identity_to_the_hidden_target():
    loop = build(seed=3)
    before = identity(loop.pssm.consensus())
    loop.run()
    after = identity(loop.pssm.consensus())
    assert after > before + 0.25, f"{before:.2f} -> {after:.2f}"


def test_entropy_decreases():
    loop = build(seed=4)
    start = loop.pssm.mean_entropy()
    loop.run()
    assert loop.pssm.mean_entropy() < start


def test_coef_anneals_from_zero():
    loop = build(seed=5)
    assert np.allclose(loop.pssm.coef[loop.pssm.mutable], 0.0)
    loop.run()
    assert loop.pssm.coef[loop.pssm.mutable].mean() > 0.1


def test_fixed_position_is_never_mutated():
    loop = build(seed=6)
    loop.run()
    assert all(d.sequence[0] == START[0] for d in loop.archive.members)


def test_archive_fills_and_orders_by_absolute_score():
    loop = build(seed=7)
    loop.run()
    assert loop.archive.members
    primaries = [m.scores.get("primary", 0.0) for m in loop.archive.members]
    assert primaries == sorted(primaries, reverse=True)


def test_duplicate_sequences_are_not_refolded():
    loop = build(seed=8)
    loop.run()
    assert len(loop.seen) >= max(h.n_generated for h in loop.history)
    # as the matrix sharpens, fresh designs per batch must fall
    assert loop.history[-1].n_generated <= loop.history[0].n_generated


def test_checkpoint_resume_is_exact(tmp_path):
    loop = build(seed=9)
    for _ in range(3):
        loop.step()
    path = loop.save(tmp_path)

    revived = build(seed=9)
    revived.load_state(path)
    assert revived.iteration == loop.iteration
    assert np.allclose(revived.pssm.bias, loop.pssm.bias)
    assert np.allclose(revived.pssm.coef, loop.pssm.coef)
    assert revived.seen == loop.seen
    assert len(revived.archive.members) == len(loop.archive.members)


def test_truncation_selection_also_converges():
    loop = build(seed=10, selection="truncation", keep_fraction=0.25)
    before = identity(loop.pssm.consensus())
    loop.run()
    assert identity(loop.pssm.consensus()) > before


def test_convergence_monitor_eventually_fires():
    loop = build(seed=11, max_iterations=60)
    loop.run()
    done, why = loop.monitor.converged()
    assert done and why


def test_zero_survivors_does_not_crash_the_update():
    """A batch where everything dies must leave the matrix untouched,
    not divide by zero."""
    from inssilico.core.gates import MetricThreshold
    loop = build(seed=12)
    loop.cascade.tiers[0].gates = [MetricThreshold("ipsae", minimum=99.0)]
    r = loop.step()
    assert r.n_survived == 0
    assert np.isfinite(loop.pssm.bias).all()
