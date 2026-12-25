import numpy as np

from inssilico.core.scoring import (
    MetricSpec, composite_rank, rank_within_batch, truncation_weights,
    weights_from_ranks,
)


def test_rank_is_direction_aware():
    v = np.array([1.0, 2.0, 3.0])
    assert rank_within_batch(v, True).argmax() == 2
    assert rank_within_batch(v, False).argmax() == 0


def test_nan_sinks_to_worst():
    r = rank_within_batch(np.array([1.0, np.nan, 3.0]), True)
    assert r[1] == 0.0
    assert r[2] == 1.0


def test_ties_get_equal_rank():
    r = rank_within_batch(np.array([1.0, 1.0, 5.0]), True)
    assert r[0] == r[1]


def test_composite_fuses_incommensurate_units():
    """ipsae in [0,1] and pae in angstroms must not need a shared scale."""
    scores = [
        {"ipsae": 0.9, "interface_pae": 3.0},
        {"ipsae": 0.2, "interface_pae": 25.0},
    ]
    specs = [MetricSpec("ipsae", True), MetricSpec("interface_pae", False)]
    r = composite_rank(scores, specs)
    assert r[0] > r[1]


def test_composite_ignores_absent_metrics():
    scores = [{"ipsae": 0.9}, {"ipsae": 0.2}]
    specs = [MetricSpec("ipsae", True), MetricSpec("nonexistent", True)]
    r = composite_rank(scores, specs)
    assert r[0] > r[1]


def test_weights_sum_to_one():
    w = weights_from_ranks(np.array([0.0, 0.5, 1.0]), tau=0.3)
    assert np.isclose(w.sum(), 1.0)


def test_lower_tau_is_greedier():
    r = np.array([0.0, 0.5, 1.0])
    greedy = weights_from_ranks(r, tau=0.05)
    broad = weights_from_ranks(r, tau=2.0)
    assert greedy.max() > broad.max()


def test_truncation_keeps_only_the_top_fraction():
    w = truncation_weights(np.linspace(0, 1, 10), keep_fraction=0.2)
    assert (w > 0).sum() == 2
    assert np.isclose(w.sum(), 1.0)
