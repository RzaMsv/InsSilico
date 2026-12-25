# InsSilico

Adaptive binder optimisation. Each round re-weights a position-specific
scoring matrix by how the last round's designs scored, so the generator's
prior moves toward the region of sequence space that is working.

Generic in both proteins: give it any **target** to bind and any **binder**
to redesign.

```
ProteinMPNN(PSSM) → sequence filters → co-fold → monomer gate
      ↑                                              ↓
 PSSM update ← rank fusion ← interface scores ← epitope gate
```

> **Status: under development, not yet benchmarked.** The open question is
> whether feedback-guided sampling beats one-shot ProteinMPNN and a fixed
> sequence prior. `configs/arms/` holds all three arms so the comparison can
> be run on equal compute. No claim of improvement is made here.

---

## Quick start

```bash
git clone https://github.com/RzaMsv/InsSilico.git
cd InsSilico
pip install -e ".[dev]"

inssilico demo          # full loop on synthetic data, no GPU, ~5 seconds
pytest -q               # 60 tests, ~1 second
```

`demo` invents a hidden target sequence and a weak starting binder, then
runs the real optimiser against a mock folder that scores by distance to
the hidden sequence. A working loop must recover it:

```
hidden target : LMSYADTWFHVKGTGKPMCAVSTM
starting point: LGMRGYTWGHVDGTGKPKMRWKHE   identity 42%

  iter   1  generated   96  survived    1  entropy  3.587  best  0.118  ...
  iter  25  generated   74  survived   37  entropy  0.493  best  0.969  ...

consensus     : LMSYADTWFHVKGTGKPMCAVSTM   identity 100%
mean coef     : 0.464  (started at 0.000)
```

That is the whole method, with the biology replaced by a known answer.

---

## It is not a pipeline

A pipeline is a DAG. This has a cycle, and the distinction drives the
design. Snakemake resolves its graph up front and cannot express "repeat
until converged"; Nextflow's recursion is awkward. So:

- **the loop is plain Python** — it owns the state and decides when to stop
- **the fan-out is yours** — a job array, a cluster submission, whatever

In method terms this is an **estimation-of-distribution algorithm**: a
factorised categorical distribution over sequence space, reweighted by
fitness. Cousin of the cross-entropy method.

---

## Architecture

```
src/inssilico/
├── core/          pure python + numpy. no gpu, no subprocess, no file formats
│   ├── residue_map.py   the single source of truth for position indices
│   ├── pssm.py          bias (L,21) + coef (L); the update rule
│   ├── gates.py         hard constraints — pass/fail with a reason
│   ├── scoring.py       rank fusion; ranks → update weights
│   ├── cascade.py       tiers; records where each design died
│   ├── archive.py       elites, re-seeded into later batches
│   ├── convergence.py   entropy and best-score plateau detection
│   └── loop.py          the optimiser; owns all mutable state
├── adapters/      one file per external tool, behind three protocols
└── io/            config, checkpoints, content-addressed cache
```

**`core` imports nothing from `adapters`.** That one rule is why the test
suite runs in a second on a laptop with no GPU, no ProteinMPNN checkout and
no network. The entire external surface is three protocols:

```python
Designer.design(pssm, n)          -> list[Design]
Folder.fold(designs, n_seeds)     -> list[Structure]
Scorer.score(designs, structures) -> list[dict[str, float]]
```

Swapping ESMFold2-Fast for Boltz-2 is a config line.

---

## The method

### The matrix

Two arrays, and the second is the interesting one:

| | shape | meaning |
|---|---|---|
| `bias` | `(L, 21)` | per-position amino-acid probabilities |
| `coef` | `(L,)` | per-position **trust**: 0 = ignore the matrix and let ProteinMPNN's structural prior decide, 1 = matrix only |

ProteinMPNN takes both natively (`--pssm_jsonl`, `--pssm_multi`,
`--pssm_bias_flag`), so nothing is patched into the model. `coef` starts at
zero everywhere and anneals upward only at positions where the loop has
accumulated evidence — per-position annealing for free.

### The update

```
1. cascade → composite rank per surviving design (within batch)
2. w_k = softmax(-rank_k / τ)
3. counts[i][seq_k[i]] += w_k          for each mutable position i
4. F = normalise(counts)
5. bias ← (1-η)·bias + η·F
6. coef[i] ← coef_max · (1 - 2^(-evidence_i / half_life))
```

Two deliberate choices:

**Ranks, not raw scores.** ipSAE, pLDDT, RMSD and a ΔG are in incommensurate
units; a weighted sum silently encodes an arbitrary exchange rate between
them. Each metric is ranked within the batch, then fused.

**Relative, not absolute.** An absolute reward drifts as the population
improves and the matrix chases its own tail. Everything is normalised within
batch.

The consequence is a subtlety worth knowing: `composite` is 1.0 for the best
design of *every* batch, so it can never show improvement. Convergence
detection and archive ordering use `primary`, the raw value of the leading
metric. Both numbers are carried on every design.

**Failures count.** A design that dies at a gate contributes negative
evidence at the position that killed it, instead of vanishing. Set
`use_failures: false` to ablate.

### Gates are not scores

```python
Gate:   (Design, Structure) -> GateResult(passed, reason, positions)
Scorer: (Design, Structure) -> dict[str, float]
```

The temptation is to fold the epitope check into the composite with a large
weight. Don't. A weighted sum will eventually trade a confident complex at
the wrong site against a tentative one at the right site, and the loop will
enrich for designs that bind somewhere plausible and useless.

### Known limitation: epistasis

A PSSM is a factorised distribution. It cannot represent "E at 14 is good
*only if* K at 22", and binding interfaces are full of such couplings. The
`Archive` is the mitigation — whole elite sequences are re-seeded into each
batch (`archive_fraction`) so good combinations survive even where the
marginals cannot express them. It is a mitigation, not a fix, and it belongs
in the limitations section of any write-up.

---

## Configuration

Everything is data. See [`configs/example.yaml`](configs/example.yaml), which
runs as-is on the mock backend.

```yaml
target:
  sequence: "NHYVFMWVRQ..."     # or pdb + chain
binder:
  sequence: "LGVFVCEALA..."     # or pdb + chain
  fixed: [6, 28]                # PDB residue numbers, never designed

cascade:
  - name: sequence              # free, before folding
    gates: [{type: no_new_cysteine}, {type: no_glycosylation_sequon}]
  - name: fold_cheap
    fold: true
    n_seeds: 2
    keep_fraction: 0.4
  - name: fold_deep
    fold: true
    n_seeds: 24
    gates: [{type: epitope_contact, epitope: [12, 14, 16], min_fraction: 0.5}]
```

Positions in the config are **PDB residue numbers**, resolved through
`ResidueMap`. Nothing else in the codebase does index arithmetic.

### Gates available

| type | catches |
|---|---|
| `length_unchanged`, `fixed_positions_unchanged` | index-mapping bugs |
| `no_new_cysteine` | extra Cys scrambling an existing disulfide pattern |
| `no_glycosylation_sequon` | N-X-S/T, which yeast will glycosylate |
| `no_protease_site` | KR / RR, cleaved in the yeast secretory pathway |
| `monomer_fold` | the design stopped being the scaffold |
| `disulfide_connectivity` | right cysteines, **wrong partners** |
| `epitope_contact` | bound somewhere other than the intended site |
| `metric_threshold` | any numeric cutoff, from YAML |

---

## Choosing the tools

Defaults and the reasoning, so you can disagree deliberately:

**Designer — ProteinMPNN, `v_48_002`.** The low-noise checkpoint, for
close-to-native redesign. The default `v_48_020` is tuned for de novo
backbones and costs sequence recovery on a natural scaffold.

**Folder — ESMFold2-Fast.** A genuine all-atom co-folder that takes a single
sequence, so there is no MSA step in the loop — which suits designed binders
that have no meaningful alignment anyway. All-atom means disulfides are
modelled. Buy accuracy back with **seeds**, not by switching model:
`n_seeds` is the tier dial, and seed dispersion is itself a discriminator
(`seed_spread`).

**Interface metric — ipSAE, not ipTM.** ipTM is diluted across the whole
complex, so a short binder against a large target gets a score dominated by
the target. [DunbrackLab/IPSAE](https://github.com/DunbrackLab/IPSAE) reads
AF2, AF3 and Boltz output and emits ipSAE, pDockQ, pDockQ2 and LIS in one
pass.

**Energy — PRODIGY first, Rosetta late.** PRODIGY is fast, free and carries
no licence entanglement. ΔΔG on an unrelaxed predicted structure is noise,
and PyRosetta is not free for commercial use — keep it optional.

**Dropped deliberately:** rigid-body docking (co-folding dominates it now),
Foldseek interface clustering inside the loop (cluster by sequence instead),
and MD (final candidates only, never per iteration).

> Two things to check before a real campaign. **Truncate your target** to the
> binding site — it matters more than any model choice for whether the thing
> runs at all. And verify licences and training-data cutoffs for whatever
> weights you use, then record both in your methods.

---

## Running a real campaign

```bash
inssilico check --config configs/mine.yaml    # validate installs FIRST
inssilico run   --config configs/mine.yaml --out runs/campaign-01
inssilico resume --config configs/mine.yaml --run runs/campaign-01
```

`check` is not optional politeness. The single most common silent failure is
a `--pssm_jsonl` or `--fixed_positions_jsonl` file keyed by chain instead of
PDB stem: ProteinMPNN then matches no structure, ignores the file, and the
run looks identical to one where the PSSM simply had no effect. The adapter
raises on this rather than letting it through.

State is four things — `pssm`, `archive`, `iteration`, `rng` — checkpointed
every iteration to `runs/<id>/iter_NNNN/`. Resume is exact and tested.

---

## Calibrating your filters

**Do this before you trust any threshold.** Published cutoffs (interaction
PAE < 7, complex pLDDT > 0.90, binder-aligned RMSD < 1.5 Å) were fitted to de
novo minibinders — a different modality from a short, constrained, natural
scaffold. They are a prior, not a calibration.

If you have measured binding data for sequences you have already designed,
re-fold a sample through your configured cascade, compute every metric, and
plot each against the measured outcome. You get a precision-recall curve per
metric and a direct answer to which filter predicts binding *for your
system*. It is the cheapest high-value experiment available, and it is a
publishable figure in its own right.

---

## Benchmarking

Three arms, one shared config, same total compute:

```bash
for arm in oneshot fixed_pssm adaptive; do
  inssilico run --config configs/arms/$arm.yaml --out runs/$arm
done
```

The adaptive method spends more per design, so **equal-compute is the only
fair comparison** and the first thing a reviewer will ask for. Add an
external reference such as BoltzGen as a fourth `Designer` adapter.

---

## Testing

```bash
pytest -q                    # 60 tests, no GPU, ~1 second
pytest tests/test_loop.py    # end-to-end on the mock
```

The mock folder scores by identity to a hidden sequence, which makes
convergence a verifiable property rather than a vibe: `test_loop.py` asserts
the matrix moves toward it, that entropy falls, that `coef` anneals from
zero, that fixed positions never change, and that resume is exact.

**The real adapters are not covered by CI** — they shell out to ProteinMPNN
and need a GPU. Use `inssilico check` against your own install.

---

## Citing the tools

Dauparas et al. 2022 (ProteinMPNN) · Candido et al. 2026 (ESMFold2) ·
Dunbrack 2025 (ipSAE) · Xue et al. 2016 (PRODIGY). Check each project's own
licence; they are not all the same, and some restrict commercial or
drug-development use.

## Licence

MIT. Note that PyRosetta, if you enable it, is not free for commercial use.
