"""Interface scorers.

NOT EXERCISED BY THE TEST SUITE (external binaries). Use `MockScorer` for
development and `inssilico check-scorers` against your install.

On metric choice: prefer ipSAE over raw ipTM. ipTM is diluted across the
whole complex, so a short binder against a large target gets a score
dominated by the target. ipSAE restricts the TM-like transformation to the
interface and separates true from false complexes more reliably.
PRODIGY is a cheap contacts-based dG and carries no licence entanglement;
Rosetta InterfaceAnalyzer is better but needs a relax first and PyRosetta
is not free for commercial use, so keep it optional and late.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from ..core.design import Design, Structure


class IpsaeScorer:
    """Wraps DunbrackLab/IPSAE, which reads AF2, AF3 and Boltz output and
    emits ipSAE alongside pDockQ, pDockQ2 and LIS in a single pass."""

    def __init__(self, script: str | Path, pae_cutoff: int = 10,
                 dist_cutoff: int = 10, python: str = "python"):
        self.script = Path(script)
        self.pae_cutoff = pae_cutoff
        self.dist_cutoff = dist_cutoff
        self.python = python

    def check(self) -> dict[str, object]:
        problems = [] if self.script.exists() else [f"missing {self.script}"]
        return {"ok": not problems, "problems": problems}

    def score(self, designs: Sequence[Design],
              structures: Sequence[Structure | None]) -> list[dict[str, float]]:
        out = []
        for structure in structures:
            if structure is None or not structure.path:
                out.append({})
                continue
            pae_json = Path(structure.path).with_suffix(".json")
            if not pae_json.exists():
                out.append({})
                continue
            proc = subprocess.run(
                [self.python, str(self.script), str(pae_json), str(structure.path),
                 str(self.pae_cutoff), str(self.dist_cutoff)],
                capture_output=True, text=True,
            )
            out.append(self._parse(proc.stdout) if proc.returncode == 0 else {})
        return out

    @staticmethod
    def _parse(text: str) -> dict[str, float]:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) < 2:
            return {}
        head, row = lines[0].split(), lines[1].split()
        wanted = {"ipSAE": "ipsae", "pDockQ": "pdockq", "pDockQ2": "pdockq2",
                  "LIS": "lis", "ipTM_af": "iptm"}
        out = {}
        for i, col in enumerate(head):
            if col in wanted and i < len(row):
                try:
                    out[wanted[col]] = float(row[i])
                except ValueError:
                    pass
        return out


class ProdigyScorer:
    """Contacts-based interface dG. Fast, free, no licence entanglement."""

    def __init__(self, executable: str = "prodigy", temperature: float = 25.0):
        self.executable = executable
        self.temperature = temperature

    def check(self) -> dict[str, object]:
        found = shutil.which(self.executable)
        return {"ok": bool(found), "problems": [] if found else
                [f"{self.executable} not on PATH"]}

    def score(self, designs, structures) -> list[dict[str, float]]:
        out = []
        for structure in structures:
            if structure is None or not structure.path:
                out.append({})
                continue
            proc = subprocess.run(
                [self.executable, structure.path, "--temperature", str(self.temperature)],
                capture_output=True, text=True,
            )
            value = {}
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    low = line.lower()
                    if "binding affinity" in low or "delta g" in low:
                        try:
                            value["prodigy_dg"] = float(line.split()[-1])
                        except ValueError:
                            pass
            out.append(value)
        return out


class CompositeScorer:
    """Runs several scorers over the same batch and merges their columns."""

    def __init__(self, scorers: Sequence[object]):
        self.scorers = list(scorers)

    def score(self, designs, structures) -> list[dict[str, float]]:
        merged: list[dict[str, float]] = [
            dict(s.metrics()) if s is not None else {} for s in structures
        ]
        for scorer in self.scorers:
            rows = scorer.score(designs, structures)
            for target, row in zip(merged, rows):
                target.update(row)
        return merged
