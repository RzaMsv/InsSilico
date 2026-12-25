import numpy as np
import pytest

from inssilico.core.pssm import ALPHABET, PSSM


def test_rows_are_distributions():
    p = PSSM.from_sequences(["ACDEF", "ACDEG"])
    assert np.allclose(p.bias.sum(axis=1), 1.0)


def test_coef_starts_at_zero():
    """coef is the adaptive parameter: zero means defer entirely to MPNN's
    structural prior until the loop has learned something."""
    p = PSSM.from_sequences(["ACDEF"])
    assert np.allclose(p.coef, 0.0)


def test_weighted_update_moves_toward_the_winner():
    p = PSSM.from_sequences(["AAAA", "CCCC"])
    before = p.bias[0, ALPHABET.index("A")]
    p.update(["AAAA", "CCCC"], [1.0, 0.0], eta=0.5)
    assert p.bias[0, ALPHABET.index("A")] > before


def test_update_lowers_entropy_when_selection_is_sharp():
    p = PSSM.from_sequences(["ACDEF", "GHIKL", "MNPQR"])
    start = p.mean_entropy()
    for _ in range(5):
        p.update(["ACDEF", "GHIKL"], [0.95, 0.05], eta=0.4)
    assert p.mean_entropy() < start


def test_fixed_positions_never_move():
    p = PSSM.from_sequences(["ACDEF"], mutable=[True, False, True, True, True])
    before = p.bias[1].copy()
    p.update(["AWDEF", "AYDEF"], [0.5, 0.5], eta=0.9)
    assert np.allclose(p.bias[1], before)


def test_coef_anneals_upward_with_evidence():
    p = PSSM.from_sequences(["ACDEF", "ACDEG"])
    for _ in range(30):
        p.update(["ACDEF", "ACDEG"], [0.7, 0.3], eta=0.2, coef_half_life=5.0)
    assert p.coef[0] > 0.3
    assert (p.coef <= 0.8 + 1e-9).all()


def test_fixed_positions_get_full_trust():
    p = PSSM.from_sequences(["ACDEF"], mutable=[True, False, True, True, True])
    p.update(["ACDEF"], [1.0], eta=0.2)
    assert p.coef[1] == pytest.approx(1.0)


def test_failures_push_the_blamed_residue_down():
    p = PSSM.from_sequences(["AAAA"] * 5 + ["WAAA"] * 5, pseudocount=0.5)
    w_index = ALPHABET.index("W")
    before = p.bias[0, w_index]
    for _ in range(5):
        p.update(["AAAA"], [1.0], eta=0.3,
                 failures=[("WAAA", (0,))], failure_penalty=2.0)
    assert p.bias[0, w_index] < before


def test_mpnn_jsonl_is_keyed_by_pdb_stem_then_chain(tmp_path):
    """A file keyed by chain alone matches no structure and is silently
    ignored, which looks exactly like the PSSM having no effect."""
    p = PSSM.from_sequences(["ACDEF"])
    path = p.write_mpnn_jsonl(tmp_path / "p.jsonl", "mybackbone", "A")
    import json
    d = json.loads(path.read_text())
    assert list(d) == ["mybackbone"]
    assert list(d["mybackbone"]) == ["A"]
    assert len(d["mybackbone"]["A"]["pssm_coef"]) == 5
    assert np.array(d["mybackbone"]["A"]["pssm_bias"]).shape == (5, 21)


def test_fixed_positions_jsonl_is_one_based(tmp_path):
    p = PSSM.from_sequences(["ACDEF"], mutable=[True, False, True, False, True])
    path = p.write_fixed_positions_jsonl(tmp_path / "f.jsonl", "bb", "A")
    import json
    d = json.loads(path.read_text())
    assert d["bb"]["A"] == [2, 4]       # 1-based, not 0-based


def test_save_load_roundtrip(tmp_path):
    p = PSSM.from_sequences(["ACDEF", "ACDEG"])
    p.update(["ACDEF"], [1.0], eta=0.3)
    p.save(tmp_path / "p.npz")
    q = PSSM.load(tmp_path / "p.npz")
    assert np.allclose(p.bias, q.bias)
    assert np.allclose(p.coef, q.coef)
    assert (p.mutable == q.mutable).all()


def test_rejects_ragged_library():
    with pytest.raises(ValueError):
        PSSM.from_sequences(["ACDEF", "ACD"])
