import numpy as np

from inssilico.core.design import Design, Structure
from inssilico.core.gates import (
    DisulfideConnectivity, EpitopeContact, FixedPositionsUnchanged,
    MetricThreshold, MonomerFold, NoGlycosylationSequon, NoNewCysteine,
    NoProteaseSite,
)


def d(seq, **kw):
    return Design(sequence=seq, **kw)


def test_no_new_cysteine_allows_the_reference_count():
    gate = NoNewCysteine("ACDCF")
    assert gate(d("ACDCF")).passed
    assert gate(d("WCDCF")).passed          # still two cysteines
    assert not gate(d("ACDCC")).passed      # three


def test_new_cysteine_blames_its_positions():
    gate = NoNewCysteine("AAAA")
    r = gate(d("CACA"))
    assert not r.passed and r.positions == (0, 2)


def test_glycosylation_sequon_detected():
    gate = NoGlycosylationSequon()
    assert gate(d("AAAAA")).passed
    assert not gate(d("AANGTA")).passed     # N-G-T
    assert gate(d("AANPTA")).passed         # N-P-T is not a sequon


def test_kex2_site_detected():
    gate = NoProteaseSite()
    assert gate(d("AAAA")).passed
    assert not gate(d("AAKRAA")).passed
    assert not gate(d("AARRAA")).passed


def test_fixed_positions_gate_catches_index_bugs():
    gate = FixedPositionsUnchanged("ACDEF", [True, False, True, True, True])
    assert gate(d("WCDEF")).passed
    r = gate(d("AWDEF"))
    assert not r.passed and r.positions == (1,)


def test_monomer_fold_rejects_high_rmsd():
    gate = MonomerFold(max_rmsd=1.5, min_plddt=0.7)
    good = Structure("x", binder_rmsd=1.0, binder_plddt=np.full(5, 0.9))
    bad = Structure("x", binder_rmsd=3.0, binder_plddt=np.full(5, 0.9))
    assert gate(d("ACDEF"), good).passed
    assert not gate(d("ACDEF"), bad).passed


def test_monomer_fold_rejects_low_confidence():
    gate = MonomerFold(max_rmsd=1.5, min_plddt=0.7)
    s = Structure("x", binder_rmsd=1.0, binder_plddt=np.full(5, 0.4))
    assert not gate(d("ACDEF"), s).passed


def test_disulfide_gate_checks_pairing_not_presence():
    """Right cysteines, wrong partners, must fail."""
    gate = DisulfideConnectivity([(2, 20), (7, 25)])
    right = Structure("x", disulfides=((2, 20), (7, 25)))
    scrambled = Structure("x", disulfides=((2, 7), (20, 25)))
    assert gate(d("A"), right).passed
    assert not gate(d("A"), scrambled).passed


def test_epitope_gate_needs_enough_of_the_site():
    gate = EpitopeContact([10, 11, 12, 13], min_fraction=0.5)
    on = Structure("x", target_contacts=frozenset({10, 11, 12}))
    off = Structure("x", target_contacts=frozenset({10}))
    elsewhere = Structure("x", target_contacts=frozenset({90, 91, 92}))
    assert gate(d("A"), on).passed
    assert not gate(d("A"), off).passed
    assert not gate(d("A"), elsewhere).passed


def test_metric_threshold_reads_scores_or_structure():
    gate = MetricThreshold("ipsae", minimum=0.5)
    assert gate(d("A", scores={"ipsae": 0.8}), None).passed
    assert not gate(d("A", scores={"ipsae": 0.2}), None).passed
    assert gate(d("A"), Structure("x", ipsae=0.9)).passed


def test_metric_threshold_fails_closed_when_missing():
    gate = MetricThreshold("ipsae", minimum=0.5)
    assert not gate(d("A"), None).passed
