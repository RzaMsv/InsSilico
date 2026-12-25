"""ProteinMPNN as a Designer.

NOT EXERCISED BY THE TEST SUITE. It shells out to a ProteinMPNN checkout,
which the CI environment does not have. Run `inssilico check-mpnn` once
against your install before trusting a long run.

ProteinMPNN has first-class PSSM support, so the matrix goes in through the
model's own interface rather than through a logit patch:

    --pssm_jsonl        the matrix
    --pssm_multi        global weight on it, 0-1
    --pssm_bias_flag    use pssm_bias
    --pssm_log_odds_flag / --pssm_threshold   optional log-odds masking

The file is keyed by PDB stem, then chain. Keyed by chain alone it matches
no structure and is silently ignored -- which looks exactly like the PSSM
having no effect at all. The same applies to --fixed_positions_jsonl.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..core.design import Design
from ..core.pssm import PSSM


class ProteinMPNNDesigner:
    def __init__(
        self,
        repo: str | Path,
        pdb: str | Path,
        chain: str = "A",
        model_name: str = "v_48_002",
        sampling_temp: float = 0.2,
        pssm_multi: float = 0.3,
        use_soluble_model: bool = False,
        batch_size: int = 8,
        python: str = "python",
        extra_args: list[str] | None = None,
    ):
        self.repo = Path(repo)
        self.pdb = Path(pdb)
        self.chain = chain
        # v_48_002 is the low-noise checkpoint, for close-to-native redesign.
        # The default v_48_020 is tuned for de novo backbones and costs
        # sequence recovery on a natural scaffold.
        self.model_name = model_name
        self.sampling_temp = sampling_temp
        self.pssm_multi = pssm_multi
        self.use_soluble_model = use_soluble_model
        self.batch_size = batch_size
        self.python = python
        self.extra_args = extra_args or []

    @property
    def stem(self) -> str:
        return self.pdb.stem

    @property
    def runner(self) -> Path:
        return self.repo / "protein_mpnn_run.py"

    def check(self) -> dict[str, object]:
        """Verify the install before committing to a long run."""
        problems = []
        if not self.runner.exists():
            problems.append(f"missing {self.runner}")
        if not self.pdb.exists():
            problems.append(f"missing {self.pdb}")
        weights = self.repo / (
            "soluble_model_weights" if self.use_soluble_model else "vanilla_model_weights"
        )
        if not weights.exists():
            problems.append(f"missing {weights}")
        return {"ok": not problems, "problems": problems}

    def design(self, pssm: PSSM, n: int, rng: np.random.Generator | None = None) -> list[Design]:
        work = Path(tempfile.mkdtemp(prefix="mpnn_"))
        try:
            pssm_path = work / "pssm.jsonl"
            fixed_path = work / "fixed.jsonl"
            pssm.write_mpnn_jsonl(pssm_path, self.stem, self.chain)
            pssm.write_fixed_positions_jsonl(fixed_path, self.stem, self.chain)

            out = work / "out"
            out.mkdir()
            seed = int(rng.integers(1, 2**31 - 1)) if rng is not None else 37

            cmd = [
                self.python, str(self.runner),
                "--pdb_path", str(self.pdb),
                "--pdb_path_chains", self.chain,
                "--out_folder", str(out),
                "--num_seq_per_target", str(n),
                "--sampling_temp", str(self.sampling_temp),
                "--batch_size", str(min(self.batch_size, n)),
                "--seed", str(seed),
                "--model_name", self.model_name,
                "--pssm_jsonl", str(pssm_path),
                "--pssm_multi", str(self.pssm_multi),
                "--pssm_bias_flag", "1",
                "--fixed_positions_jsonl", str(fixed_path),
                *self.extra_args,
            ]
            if self.use_soluble_model:
                cmd.append("--use_soluble_model")

            env_path = str(self.repo)
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                env={"PYTHONPATH": env_path, "PATH": __import__("os").environ["PATH"]},
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ProteinMPNN failed ({proc.returncode}):\n{proc.stderr[-2000:]}"
                )
            if "is NOT loaded" in proc.stdout:
                # the single most common silent failure: a jsonl path that
                # matched no file, or a file keyed by chain instead of stem
                raise RuntimeError(
                    "ProteinMPNN reported a jsonl input was NOT loaded; the PSSM or "
                    "fixed-positions file did not apply. Check the outer key is the "
                    f"PDB stem {self.stem!r}.\n{proc.stdout[-1000:]}"
                )
            return self._parse(out / "seqs" / f"{self.stem}.fa")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    @staticmethod
    def _parse(fasta: Path) -> list[Design]:
        if not fasta.exists():
            raise FileNotFoundError(f"ProteinMPNN wrote no sequences at {fasta}")
        records, header, buf = [], None, []
        for line in fasta.read_text().splitlines():
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(buf)))
                header, buf = line[1:], []
            elif line.strip():
                buf.append(line.strip())
        if header is not None:
            records.append((header, "".join(buf)))
        # the first record is the input sequence, not a design
        designs = []
        for head, seq in records[1:]:
            scores = {}
            for part in head.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    try:
                        scores[f"mpnn_{k.strip()}"] = float(v)
                    except ValueError:
                        pass
            designs.append(Design(sequence=seq.split("/")[0], scores=scores))
        return designs
