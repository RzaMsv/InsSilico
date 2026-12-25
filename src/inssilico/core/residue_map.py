"""Single source of truth for residue position indexing.

Four coordinate systems coexist in this pipeline and silently disagreeing
about them is the most likely way to corrupt a run:

1. PDB residue identifiers -- (resseq, icode), with gaps and insertion codes.
2. ProteinMPNN positions   -- 1-based, counted up from the chain's lowest
                              residue, where a missing number still takes a
                              slot and each insertion code takes its own slot.
3. Array indices           -- 0-based rows of the PSSM and of score vectors.
4. Author-supplied labels  -- e.g. epitope residues quoted from a paper,
                              which are PDB numbers, not array indices.

Every conversion in the codebase goes through this object. Nothing else is
allowed to do index arithmetic on residues.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # common alternates
    "MSE": "M", "HIE": "H", "HID": "H", "HIP": "H", "CYX": "C", "SEC": "U",
}


@dataclass(frozen=True)
class ResidueId:
    """A PDB residue identifier: sequence number plus insertion code."""

    resseq: int
    icode: str = ""

    def __str__(self) -> str:
        return f"{self.resseq}{self.icode}".strip()

    @property
    def sort_key(self) -> tuple[int, str]:
        # Plain residue sorts before its insertion codes: "" < "A" < "B".
        return (self.resseq, self.icode)


class ResidueMap:
    """Bidirectional map between PDB residue ids and 0-based array indices."""

    def __init__(self, residues: Sequence[ResidueId], sequence: str, chain: str = "A"):
        if len(residues) != len(sequence):
            raise ValueError(
                f"residues ({len(residues)}) and sequence ({len(sequence)}) differ in length"
            )
        ordered = sorted(range(len(residues)), key=lambda i: residues[i].sort_key)
        if ordered != list(range(len(residues))):
            raise ValueError("residues must be supplied already sorted by (resseq, icode)")
        if len(set(residues)) != len(residues):
            raise ValueError("duplicate residue ids")

        self._residues = tuple(residues)
        self.sequence = sequence
        self.chain = chain
        self._by_id = {r: i for i, r in enumerate(residues)}

    # -- construction -----------------------------------------------------

    @classmethod
    def from_pdb(cls, path: str, chain: str = "A") -> "ResidueMap":
        """Read one chain's residues from a PDB file, in MPNN's own order."""
        seen: dict[ResidueId, str] = {}
        with open(path) as fh:
            for line in fh:
                if not line.startswith(("ATOM  ", "HETATM")):
                    continue
                if line[21] != chain:
                    continue
                resname = line[17:20].strip().upper()
                one = THREE_TO_ONE.get(resname, "X")
                rid = ResidueId(int(line[22:26]), line[26].strip())
                seen.setdefault(rid, one)
        if not seen:
            raise ValueError(f"no residues found for chain {chain!r} in {path}")
        residues = sorted(seen, key=lambda r: r.sort_key)
        sequence = "".join(seen[r] for r in residues)
        return cls(residues, sequence, chain=chain)

    @classmethod
    def from_sequence(cls, sequence: str, chain: str = "A", start: int = 1) -> "ResidueMap":
        """Trivial map for a gapless chain numbered from `start`."""
        residues = [ResidueId(start + i) for i in range(len(sequence))]
        return cls(residues, sequence, chain=chain)

    # -- conversions ------------------------------------------------------

    def __len__(self) -> int:
        return len(self._residues)

    @property
    def n_positions(self) -> int:
        return len(self._residues)

    def index_of(self, resseq: int, icode: str = "") -> int:
        """PDB number -> 0-based array index."""
        rid = ResidueId(resseq, icode)
        if rid not in self._by_id:
            raise KeyError(f"residue {rid} not present in chain {self.chain}")
        return self._by_id[rid]

    def residue_at(self, index: int) -> ResidueId:
        """0-based array index -> PDB number."""
        return self._residues[index]

    def mpnn_position(self, index: int) -> int:
        """0-based array index -> ProteinMPNN's 1-based position."""
        if not 0 <= index < len(self._residues):
            raise IndexError(index)
        return index + 1

    def from_mpnn(self, position: int) -> int:
        """ProteinMPNN's 1-based position -> 0-based array index."""
        if not 1 <= position <= len(self._residues):
            raise IndexError(position)
        return position - 1

    def indices_from_pdb(self, labels: Iterable[int | str]) -> list[int]:
        """Resolve author-supplied PDB labels (``58`` or ``"100A"``) to indices."""
        out = []
        for label in labels:
            text = str(label).strip()
            if text and not text[-1].isdigit():
                out.append(self.index_of(int(text[:-1]), text[-1]))
            else:
                out.append(self.index_of(int(text)))
        return out

    def mpnn_positions_from_pdb(self, labels: Iterable[int | str]) -> list[int]:
        return [self.mpnn_position(i) for i in self.indices_from_pdb(labels)]

    def unknown_indices(self) -> list[int]:
        """Positions whose residue could not be read as a standard amino acid."""
        return [i for i, c in enumerate(self.sequence) if c == "X"]
