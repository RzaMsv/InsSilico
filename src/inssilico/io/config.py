"""YAML in, configured Loop out.

Every knob is data. The three experimental arms -- one-shot, fixed PSSM,
adaptive PSSM -- are three config files, not three code paths, which is
what makes the equal-compute comparison credible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..core.archive import Archive
from ..core.cascade import Cascade, Tier
from ..core.convergence import ConvergenceMonitor
from ..core.gates import (
    DisulfideConnectivity, EpitopeContact, FixedPositionsUnchanged,
    LengthUnchanged, MetricThreshold, MonomerFold, NoGlycosylationSequon,
    NoNewCysteine, NoProteaseSite,
)
from ..core.loop import Loop, LoopConfig
from ..core.pssm import PSSM
from ..core.residue_map import ResidueMap
from ..core.scoring import MetricSpec

GATE_REGISTRY = {
    "no_new_cysteine": NoNewCysteine,
    "no_glycosylation_sequon": NoGlycosylationSequon,
    "no_protease_site": NoProteaseSite,
    "fixed_positions_unchanged": FixedPositionsUnchanged,
    "length_unchanged": LengthUnchanged,
    "monomer_fold": MonomerFold,
    "disulfide_connectivity": DisulfideConnectivity,
    "epitope_contact": EpitopeContact,
    "metric_threshold": MetricThreshold,
}


@dataclass
class ProjectConfig:
    raw: dict[str, Any]
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> "ProjectConfig":
        p = Path(path)
        return cls(raw=yaml.safe_load(p.read_text()) or {}, path=p)

    def get(self, *keys, default=None):
        node: Any = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node


def build_residue_map(cfg: ProjectConfig) -> ResidueMap:
    pdb = cfg.get("binder", "pdb")
    chain = cfg.get("binder", "chain", default="A")
    if pdb:
        return ResidueMap.from_pdb(pdb, chain)
    sequence = cfg.get("binder", "sequence")
    if not sequence:
        raise ValueError("config needs binder.pdb or binder.sequence")
    return ResidueMap.from_sequence(sequence, chain, cfg.get("binder", "start", default=1))


def build_mutable_mask(cfg: ProjectConfig, rmap: ResidueMap) -> np.ndarray:
    """Mutable by default; `fixed` and `mutable_segments` narrow it.

    Labels in the config are PDB residue numbers, resolved through the
    ResidueMap. Nothing else in the codebase does index arithmetic.
    """
    L = rmap.n_positions
    segments = cfg.get("binder", "mutable_segments")
    if segments:
        mask = np.zeros(L, dtype=bool)
        for seg in segments:
            lo = rmap.indices_from_pdb([seg[0]])[0]
            hi = rmap.indices_from_pdb([seg[1]])[0]
            mask[min(lo, hi):max(lo, hi) + 1] = True
    else:
        mask = np.ones(L, dtype=bool)
    for idx in rmap.indices_from_pdb(cfg.get("binder", "fixed", default=[])):
        mask[idx] = False
    # a residue that could not be read as a standard amino acid is never designed
    for idx in rmap.unknown_indices():
        mask[idx] = False
    return mask


def build_metrics(cfg: ProjectConfig) -> list[MetricSpec]:
    specs = cfg.get("scoring", "metrics", default=[])
    if not specs:
        # sensible default: interface confidence first, fold quality second
        return [
            MetricSpec("ipsae", True, 1.0),
            MetricSpec("interface_pae", False, 1.0),
            MetricSpec("complex_plddt", True, 0.5),
            MetricSpec("binder_rmsd", False, 0.5),
        ]
    return [
        MetricSpec(
            s["name"],
            s.get("higher_is_better", True),
            float(s.get("weight", 1.0)),
        )
        for s in specs
    ]


def build_gate(spec: dict, reference: str, mutable: np.ndarray,
               rmap: ResidueMap, target_map: ResidueMap | None) -> object:
    kind = spec["type"]
    args = {k: v for k, v in spec.items() if k != "type"}
    cls = GATE_REGISTRY[kind]
    if kind == "no_new_cysteine":
        return cls(reference)
    if kind == "length_unchanged":
        return cls(reference)
    if kind == "fixed_positions_unchanged":
        return cls(reference, mutable)
    if kind == "epitope_contact":
        labels = args.get("epitope", [])
        idx = target_map.indices_from_pdb(labels) if target_map else [int(i) for i in labels]
        return cls(idx, float(args.get("min_fraction", 0.5)))
    if kind == "disulfide_connectivity":
        pairs = [
            tuple(rmap.indices_from_pdb(list(p))) for p in args.get("pairs", [])
        ]
        return cls(pairs)
    return cls(**args)


def build_loop(
    cfg: ProjectConfig,
    designer,
    folder=None,
    scorer=None,
    initial_sequences: list[str] | None = None,
) -> Loop:
    rmap = build_residue_map(cfg)
    mutable = build_mutable_mask(cfg, rmap)
    reference = rmap.sequence

    target_map = None
    if cfg.get("target", "pdb"):
        target_map = ResidueMap.from_pdb(
            cfg.get("target", "pdb"), cfg.get("target", "chain", default="B")
        )
    elif cfg.get("target", "sequence"):
        target_map = ResidueMap.from_sequence(
            cfg.get("target", "sequence"),
            cfg.get("target", "chain", default="B"),
            cfg.get("target", "start", default=1),
        )

    seqs = initial_sequences or [reference]
    pssm = PSSM.from_sequences(seqs, mutable=mutable)

    metrics = build_metrics(cfg)
    tiers = []
    for t in cfg.get("cascade", default=[]):
        gates = [
            build_gate(g, reference, mutable, rmap, target_map)
            for g in t.get("gates", [])
        ]
        tiers.append(Tier(
            name=t["name"],
            gates=gates,
            folder=folder if t.get("fold") else None,
            scorer=scorer if t.get("score") else None,
            n_seeds=int(t.get("n_seeds", 1)),
            keep_fraction=float(t.get("keep_fraction", 1.0)),
            keep_n=t.get("keep_n"),
        ))

    loop_cfg = LoopConfig(**(cfg.get("loop", default={}) or {}))
    archive_cfg = cfg.get("archive", default={}) or {}
    return Loop(
        pssm=pssm,
        designer=designer,
        cascade=Cascade(tiers, metrics),
        config=loop_cfg,
        archive=Archive(**archive_cfg),
        monitor=ConvergenceMonitor(**(cfg.get("convergence", default={}) or {})),
    )
