import numpy as np

from inssilico.adapters.mock import MockFolder, MockScorer
from inssilico.core.cascade import Cascade, Tier
from inssilico.core.design import Design
from inssilico.core.gates import EpitopeContact, NoProteaseSite
from inssilico.core.scoring import MetricSpec

METRICS = [MetricSpec("ipsae", True), MetricSpec("interface_pae", False)]


def test_gate_failure_stops_a_design_and_records_the_tier():
    c = Cascade([Tier(name="seq", gates=[NoProteaseSite()])], METRICS)
    r = c.run([Design(sequence="AAKRAA"), Design(sequence="AAAAAA")])
    assert len(r.survivors) == 1
    dead = [d for d in r.all_designs if not d.alive][0]
    assert dead.died_at == "seq"


def test_failures_carry_blamed_positions_for_negative_evidence():
    c = Cascade([Tier(name="seq", gates=[NoProteaseSite()])], METRICS)
    r = c.run([Design(sequence="AAKRAA")])
    seq, positions = r.failures()[0]
    assert seq == "AAKRAA" and positions == (2,)


def test_rank_truncation_is_not_a_gate_failure():
    folder = MockFolder(hidden="AAAAAA", epitope=[0])
    c = Cascade(
        [Tier(name="fold", folder=folder, scorer=MockScorer(), keep_fraction=0.5)],
        METRICS,
    )
    r = c.run([Design(sequence="AAAAAA"), Design(sequence="WWWWWW")])
    assert len(r.survivors) == 1
    cut = [d for d in r.all_designs if not d.alive][0]
    assert cut.died_at == "fold:rank"
    assert all(g.passed for g in cut.gates)


def test_better_design_survives_truncation():
    folder = MockFolder(hidden="AAAAAA", epitope=[0], noise=0.0)
    c = Cascade(
        [Tier(name="fold", folder=folder, scorer=MockScorer(), keep_fraction=0.5)],
        METRICS,
    )
    r = c.run([Design(sequence="WWWWWW"), Design(sequence="AAAAAA")])
    assert r.survivors[0].sequence == "AAAAAA"


def test_epitope_gate_runs_after_folding():
    folder = MockFolder(hidden="AAAAAA", epitope=[0, 1, 2, 3], noise=0.0)
    c = Cascade(
        [Tier(name="fold", folder=folder, scorer=MockScorer(),
              gates=[EpitopeContact([0, 1, 2, 3], 0.5)])],
        METRICS,
    )
    r = c.run([Design(sequence="AAAAAA"), Design(sequence="WWWWWW")])
    assert [d.sequence for d in r.survivors] == ["AAAAAA"]


def test_survivors_get_both_composite_and_primary():
    folder = MockFolder(hidden="AAAAAA", epitope=[0], noise=0.0)
    c = Cascade([Tier(name="fold", folder=folder, scorer=MockScorer())], METRICS)
    r = c.run([Design(sequence="AAAAAA"), Design(sequence="AAAAWW")])
    for d in r.survivors:
        assert "composite" in d.scores and "primary" in d.scores


def test_composite_is_relative_but_primary_is_absolute():
    """The top design of every batch has composite 1.0, so only `primary`
    can show improvement across iterations."""
    folder = MockFolder(hidden="AAAA", epitope=[0], noise=0.0)
    c = Cascade([Tier(name="fold", folder=folder, scorer=MockScorer())], METRICS)
    weak = c.run([Design(sequence="WWWW"), Design(sequence="WWWA")])
    strong = c.run([Design(sequence="AAAW"), Design(sequence="AAAA")])
    assert max(d.scores["composite"] for d in weak.survivors) == \
           max(d.scores["composite"] for d in strong.survivors)
    assert max(d.scores["primary"] for d in strong.survivors) > \
           max(d.scores["primary"] for d in weak.survivors)


def test_empty_batch_is_safe():
    c = Cascade([Tier(name="seq", gates=[NoProteaseSite()])], METRICS)
    r = c.run([])
    assert r.survivors == []
