"""ESMFold2-Fast as a Folder.

NOT EXERCISED BY THE TEST SUITE (no GPU in CI). Validate with
`inssilico check-folder` before a long run.

ESMFold2-Fast is the inner-loop choice because it is a genuine all-atom
co-folder that takes a single sequence -- no MSA step in the loop at all,
which suits designed binders that have no meaningful alignment anyway --
and because all-atom means your disulfides are actually modelled.

Accuracy is bought back with seeds rather than by switching model, so
`n_seeds` is the tier dial: a couple of seeds to kill obvious failures,
many on the survivors. Seed dispersion is itself a discriminator and is
returned as `seed_spread`.

Official sources: github.com/Biohub/esm and huggingface.co/biohub/ESMFold2.
Several circulating mirrors are unofficial reimplementations -- do not pin
reproducibility to one. Check the licence text and the model card's data
cutoff and record both in your methods.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.design import Design, Structure


class ESMFold2Folder:
    def __init__(
        self,
        target_sequence: str,
        model: str = "biohub/ESMFold2-Fast",
        device: str = "cuda",
        contact_cutoff: float = 8.0,
        disulfide_cutoff: float = 2.5,
        reference_coords=None,
        cache=None,
    ):
        self.target_sequence = target_sequence
        self.model_name = model
        self.device = device
        self.contact_cutoff = contact_cutoff
        self.disulfide_cutoff = disulfide_cutoff
        self.reference_coords = reference_coords
        self.cache = cache
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

            self._model = ESMFold2Model.from_pretrained(self.model_name)
            self._model = self._model.to(self.device).eval()
        return self._model

    def check(self) -> dict[str, object]:
        problems = []
        try:
            import torch
            if self.device.startswith("cuda") and not torch.cuda.is_available():
                problems.append("CUDA requested but torch reports no GPU")
        except ImportError:
            problems.append("torch not installed")
        try:
            import transformers  # noqa: F401
        except ImportError:
            problems.append("transformers not installed")
        return {"ok": not problems, "problems": problems}

    def fold(self, designs: Sequence[Design], n_seeds: int = 1) -> list[Structure]:
        model = self._load()
        out = []
        for d in designs:
            if self.cache is not None:
                hit = self.cache.get(d.id, n_seeds)
                if hit is not None:
                    out.append(hit)
                    continue
            per_seed = [self._fold_once(model, d, s) for s in range(n_seeds)]
            structure = self._consensus(d, per_seed, n_seeds)
            if self.cache is not None:
                self.cache.put(d.id, n_seeds, structure)
            out.append(structure)
        return out

    def _fold_once(self, model, design: Design, seed: int) -> dict:
        """One prediction. Returns the raw numbers the Structure needs.

        Kept deliberately thin: the exact call signature differs between the
        `esm` package path and the HuggingFace path, so adjust here only.
        """
        import torch

        torch.manual_seed(seed)
        with torch.inference_mode():
            result = model.predict(
                sequences=[design.sequence, self.target_sequence]
            )
        pae = np.asarray(result["pae"])
        plddt = np.asarray(result["plddt"])
        n_b = len(design.sequence)
        inter = np.concatenate(
            [pae[:n_b, n_b:].ravel(), pae[n_b:, :n_b].ravel()]
        )
        coords = np.asarray(result["coordinates"])
        return {
            "pae": pae,
            "plddt": plddt,
            "interface_pae": float(inter.mean()) if inter.size else float("nan"),
            "iptm": float(result.get("iptm", float("nan"))),
            "coords": coords,
            "n_binder": n_b,
        }

    def _consensus(self, design: Design, seeds: list[dict], n_seeds: int) -> Structure:
        ipae = np.array([s["interface_pae"] for s in seeds], dtype=float)
        best = seeds[int(np.nanargmin(ipae))]
        n_b = best["n_binder"]
        coords = best["coords"]
        return Structure(
            design_id=design.id,
            binder_plddt=best["plddt"][:n_b] / 100.0,
            complex_plddt=float(np.nanmean(best["plddt"])) / 100.0,
            interface_pae=float(np.nanmedian(ipae)),
            iptm=best["iptm"],
            binder_rmsd=self._rmsd(coords[:n_b]),
            target_contacts=self._contacts(coords, n_b),
            disulfides=self._disulfides(design.sequence, coords[:n_b]),
            n_seeds=n_seeds,
            seed_spread=float(np.nanstd(ipae)) if n_seeds > 1 else 0.0,
        )

    def _contacts(self, coords: np.ndarray, n_binder: int) -> frozenset[int]:
        binder, target = coords[:n_binder], coords[n_binder:]
        if binder.size == 0 or target.size == 0:
            return frozenset()
        d = np.linalg.norm(binder[:, None, :] - target[None, :, :], axis=-1)
        return frozenset(np.where((d < self.contact_cutoff).any(axis=0))[0].tolist())

    def _disulfides(self, sequence: str, binder_coords: np.ndarray):
        cys = [i for i, c in enumerate(sequence) if c == "C"]
        pairs = []
        for a_i, a in enumerate(cys):
            for b in cys[a_i + 1:]:
                if np.linalg.norm(binder_coords[a] - binder_coords[b]) < self.disulfide_cutoff:
                    pairs.append((a, b))
        return tuple(pairs)

    def _rmsd(self, binder_coords: np.ndarray) -> float:
        if self.reference_coords is None:
            return float("nan")
        ref = np.asarray(self.reference_coords)
        n = min(len(ref), len(binder_coords))
        if n == 0:
            return float("nan")
        a, b = binder_coords[:n], ref[:n]
        a = a - a.mean(0)
        b = b - b.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        dsign = np.sign(np.linalg.det(u @ vt))
        r = u @ np.diag([1.0, 1.0, dsign]) @ vt
        return float(np.sqrt(((a @ r - b) ** 2).sum(axis=1).mean()))
