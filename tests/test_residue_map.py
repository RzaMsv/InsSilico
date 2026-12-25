"""The index map is the most dangerous object in the codebase: get it wrong
and you mutate a constrained residue, get plausible scores, and never see
an error. These tests exist because nothing else will catch that."""

import pytest

from inssilico.core.residue_map import ResidueId, ResidueMap

PDB = """\
ATOM      1  CA  MET A  10      0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  ALA A  11      1.000   0.000   0.000  1.00  0.00           C
ATOM      3  CA  CYS A  11A     2.000   0.000   0.000  1.00  0.00           C
ATOM      4  CA  GLY A  11B     3.000   0.000   0.000  1.00  0.00           C
ATOM      5  CA  LYS A  14      4.000   0.000   0.000  1.00  0.00           C
ATOM      6  CA  TRP B  10      5.000   0.000   0.000  1.00  0.00           C
"""


@pytest.fixture
def pdb(tmp_path):
    p = tmp_path / "binder.pdb"
    p.write_text(PDB)
    return str(p)


def test_reads_one_chain_only(pdb):
    m = ResidueMap.from_pdb(pdb, "A")
    assert m.sequence == "MACGK"
    assert m.n_positions == 5


def test_insertion_codes_take_their_own_position(pdb):
    m = ResidueMap.from_pdb(pdb, "A")
    # 11, 11A, 11B are three distinct positions, in letter order
    assert m.index_of(11) == 1
    assert m.index_of(11, "A") == 2
    assert m.index_of(11, "B") == 3


def test_mpnn_positions_are_sequential_not_pdb_numbers(pdb):
    """The gap between 11B and 14 must NOT create empty MPNN positions."""
    m = ResidueMap.from_pdb(pdb, "A")
    assert m.mpnn_position(m.index_of(14)) == 5
    assert m.mpnn_position(m.index_of(10)) == 1


def test_mpnn_roundtrip(pdb):
    m = ResidueMap.from_pdb(pdb, "A")
    for i in range(m.n_positions):
        assert m.from_mpnn(m.mpnn_position(i)) == i


def test_author_labels_with_insertion_codes(pdb):
    m = ResidueMap.from_pdb(pdb, "A")
    assert m.indices_from_pdb([10, "11A", 14]) == [0, 2, 4]
    assert m.mpnn_positions_from_pdb([10, "11A", 14]) == [1, 3, 5]


def test_missing_residue_raises_rather_than_guessing(pdb):
    m = ResidueMap.from_pdb(pdb, "A")
    with pytest.raises(KeyError):
        m.index_of(12)


def test_unknown_chain_raises(pdb):
    with pytest.raises(ValueError):
        ResidueMap.from_pdb(pdb, "Z")


def test_from_sequence_offsets():
    m = ResidueMap.from_sequence("ACDEF", start=100)
    assert m.index_of(100) == 0
    assert m.index_of(104) == 4
    assert m.mpnn_position(4) == 5


def test_rejects_unsorted_input():
    with pytest.raises(ValueError):
        ResidueMap([ResidueId(5), ResidueId(1)], "AC")


def test_rejects_length_mismatch():
    with pytest.raises(ValueError):
        ResidueMap([ResidueId(1), ResidueId(2)], "ACD")
