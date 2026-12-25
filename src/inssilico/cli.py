"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .adapters.mock import MockDesigner, MockFolder, MockScorer
from .core.archive import Archive
from .core.cascade import Cascade, Tier
from .core.convergence import ConvergenceMonitor
from .core.gates import EpitopeContact, MonomerFold, NoNewCysteine
from .core.loop import Loop, LoopConfig
from .core.pssm import PSSM
from .core.scoring import MetricSpec
from .io.config import ProjectConfig, build_loop


def _print_report(r) -> None:
    print(
        f"  iter {r.iteration:>3}  generated {r.n_generated:>4}  "
        f"survived {r.n_survived:>4}  entropy {r.mean_entropy:6.3f}  "
        f"best {r.best_primary:6.3f}  archive {r.archive_size:>3} "
        f"(diversity {r.archive_diversity:5.2f})"
    )


def cmd_demo(args) -> int:
    """Full loop on synthetic data. No GPU, no external tools, a few seconds.

    The mock folder scores designs by distance to a hidden sequence, so a
    working loop must walk the matrix toward it. Watch identity climb.
    """
    rng = np.random.default_rng(args.seed)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    L = args.length
    hidden = "".join(rng.choice(list(alphabet), size=L))
    # Start from a weak but real binder, which is the regime the method is
    # for: a natural scaffold that already engages the target poorly. From a
    # uniformly random sequence nothing clears the epitope gate and the loop
    # has no gradient to climb.
    start = list(hidden)
    for i in rng.choice(L, size=int(0.62 * L), replace=False):
        start[i] = rng.choice(list(alphabet))
    start = "".join(start)

    mutable = np.ones(L, dtype=bool)
    mutable[0] = False                      # pretend position 1 is constrained
    start = hidden[0] + start[1:]

    pssm = PSSM.from_sequences([start], mutable=mutable, pseudocount=0.6)
    designer = MockDesigner(reference=start)
    folder = MockFolder(hidden=hidden, epitope=[1, 2, 3], seed=args.seed)

    cascade = Cascade(
        tiers=[
            Tier(name="sequence", gates=[NoNewCysteine(hidden)]),
            Tier(name="fold_cheap", folder=folder, scorer=MockScorer(),
                 n_seeds=1, gates=[MonomerFold(max_rmsd=3.6, min_plddt=0.0)],
                 keep_fraction=0.5),
            Tier(name="fold_deep", folder=folder, scorer=MockScorer(),
                 n_seeds=8, gates=[EpitopeContact([1, 2, 3], 0.5)]),
        ],
        metrics=[
            MetricSpec("ipsae", True, 1.0),
            MetricSpec("interface_pae", False, 1.0),
            MetricSpec("complex_plddt", True, 0.5),
        ],
    )

    loop = Loop(
        pssm=pssm,
        designer=designer,
        cascade=cascade,
        config=LoopConfig(
            batch_size=args.batch, max_iterations=args.iterations,
            eta=0.35, tau=0.25, archive_fraction=0.2, seed=args.seed,
        ),
        archive=Archive(capacity=50),
        monitor=ConvergenceMonitor(window=4, min_iterations=6),
    )

    def identity(seq: str) -> float:
        return sum(1 for a, b in zip(seq, hidden) if a == b) / len(hidden)

    print(f"\nhidden target : {hidden}")
    print(f"starting point: {start}   identity {identity(start):.0%}\n")

    out = Path(args.out) if args.out else None
    for _ in range(args.iterations):
        r = loop.step()
        _print_report(r)
        if out:
            loop.save(out)
        done, why = loop.monitor.converged()
        if done:
            print(f"\nconverged: {why}")
            break

    best = loop.archive.best(1)
    print(f"\nconsensus     : {loop.pssm.consensus()}   "
          f"identity {identity(loop.pssm.consensus()):.0%}")
    if best:
        print(f"best design   : {best[0].sequence}   "
              f"identity {identity(best[0].sequence):.0%}")
    print(f"mean coef     : {loop.pssm.coef[loop.pssm.mutable].mean():.3f}  "
          f"(started at 0.000)")
    return 0


def _epitope_indices(cfg) -> list[int]:
    """Resolve whatever epitope the config's gates ask for, so the mock
    folder reports contacts the gate can actually accept."""
    from .core.residue_map import ResidueMap

    labels = []
    for tier in cfg.get("cascade", default=[]) or []:
        for gate in tier.get("gates", []):
            if gate.get("type") == "epitope_contact":
                labels.extend(gate.get("epitope", []))
    if not labels:
        return []
    seq = cfg.get("target", "sequence")
    if seq:
        tmap = ResidueMap.from_sequence(
            seq, cfg.get("target", "chain", default="B"),
            cfg.get("target", "start", default=1),
        )
        return tmap.indices_from_pdb(labels)
    return [int(x) for x in labels]


def _mock_target(reference: str, cfg) -> str:
    """A hidden 'ideal' sequence for the mock to optimise toward.

    Derived from the reference by perturbing the mutable positions, so the
    config path has something to climb and the fixed positions still match.
    """
    import numpy as np

    from .io.config import build_mutable_mask, build_residue_map

    rmap = build_residue_map(cfg)
    mutable = build_mutable_mask(cfg, rmap)
    rng = np.random.default_rng(cfg.get("loop", "seed", default=0) + 1)
    alphabet = list("ADEFGHIKLMNPQRSTVWY")
    hidden = list(reference)
    for i in np.where(mutable)[0]:
        if rng.random() < 0.5:
            hidden[i] = rng.choice(alphabet)
    return "".join(hidden)


def cmd_run(args) -> int:
    cfg = ProjectConfig.load(args.config)
    backend = cfg.get("backend", default="mock")
    if backend == "mock":
        print("backend: mock (no external tools). Set backend: real to use "
              "ProteinMPNN and ESMFold2.", file=sys.stderr)
        reference = cfg.get("binder", "sequence") or ""
        hidden = _mock_target(reference, cfg)
        designer = MockDesigner(reference=reference)
        folder = MockFolder(hidden=hidden, epitope=_epitope_indices(cfg),
                            seed=cfg.get("loop", "seed", default=0))
        scorer = MockScorer()
    else:
        from .adapters.mpnn import ProteinMPNNDesigner
        from .adapters.esmfold2 import ESMFold2Folder

        designer = ProteinMPNNDesigner(**cfg.get("mpnn", default={}))
        folder = ESMFold2Folder(
            target_sequence=cfg.get("target", "sequence"),
            **cfg.get("folder", default={}),
        )
        scorer = None

    loop = build_loop(cfg, designer=designer, folder=folder, scorer=scorer)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    loop.run(checkpoint_dir=out, on_iteration=_print_report)
    (out / "history.json").write_text(
        json.dumps([h.to_dict() for h in loop.history], indent=2)
    )
    print(f"\nwrote {out}/history.json and per-iteration checkpoints")
    return 0


def cmd_resume(args) -> int:
    cfg = ProjectConfig.load(args.config)
    loop = build_loop(cfg, designer=MockDesigner(reference=cfg.get("binder", "sequence")))
    checkpoints = sorted(Path(args.run).glob("iter_*"))
    if not checkpoints:
        print(f"no checkpoints in {args.run}", file=sys.stderr)
        return 1
    loop.load_state(checkpoints[-1])
    print(f"resumed from {checkpoints[-1]} at iteration {loop.iteration}")
    loop.run(checkpoint_dir=args.run, on_iteration=_print_report)
    return 0


def cmd_check(args) -> int:
    """Validate external tool installs before committing to a long run."""
    cfg = ProjectConfig.load(args.config)
    ok = True
    from .adapters.mpnn import ProteinMPNNDesigner

    checks = {}
    if cfg.get("mpnn"):
        checks["ProteinMPNN"] = ProteinMPNNDesigner(**cfg.get("mpnn")).check()
    if cfg.get("folder"):
        from .adapters.esmfold2 import ESMFold2Folder
        checks["ESMFold2"] = ESMFold2Folder(
            target_sequence=cfg.get("target", "sequence") or "",
            **cfg.get("folder"),
        ).check()
    for name, result in checks.items():
        mark = "ok" if result["ok"] else "FAIL"
        print(f"[{mark}] {name}")
        for p in result["problems"]:
            ok = False
            print(f"       {p}")
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="inssilico",
        description="Adaptive PSSM-guided binder optimisation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="run the whole loop on synthetic data, no GPU")
    d.add_argument("--length", type=int, default=24)
    d.add_argument("--batch", type=int, default=120)
    d.add_argument("--iterations", type=int, default=25)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", default=None)
    d.set_defaults(func=cmd_demo)

    r = sub.add_parser("run", help="run from a config file")
    r.add_argument("--config", required=True)
    r.add_argument("--out", default="runs/latest")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("resume", help="resume from the last checkpoint")
    s.add_argument("--config", required=True)
    s.add_argument("--run", required=True)
    s.set_defaults(func=cmd_resume)

    c = sub.add_parser("check", help="validate external tool installs")
    c.add_argument("--config", required=True)
    c.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
