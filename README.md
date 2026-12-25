# InsSilico

InsSilico is an adaptive framework for optimizing protein binders. It combines
sequence design, structural prediction, and interface scoring in an iterative
loop. After each round, the scores of the designs guide an update to a
position-specific scoring matrix (PSSM), biasing the next round toward
promising regions of sequence space.

The framework is designed to work with different protein targets and binder
scaffolds: provide a target to bind and a binder to redesign.

```
ProteinMPNN(PSSM) → sequence filters → co-fold → monomer gate
      ↑                                              ↓
 PSSM update ← rank fusion ← interface scores ← epitope gate
```

> **Status: under development and not yet benchmarked.** The central question
> is whether feedback-guided sampling improves binder design over one-shot
> ProteinMPNN sampling and a fixed sequence prior. Configuration files for all
> three approaches are included in `configs/arms/` to support a comparison
> under an equal-compute budget. No improvement is claimed at this stage.

---

## Quick start

```bash
git clone https://github.com/RzaMsv/InsSilico.git
cd InsSilico
pip install -e ".[dev]"

inssilico demo          # Full loop on synthetic data; no GPU; ~5 seconds
pytest -q               # 60 tests; ~1 second
```

The demo creates a hidden target sequence and a weak starting binder, then runs
the optimizer using a mock folding model that scores sequences by their
similarity to the hidden target. Because the desired answer is known, the demo
provides a simple way to check that the feedback loop moves in the right
direction:

```
hidden target : LMSYADTWFHVKGTGKPMCAVSTM
starting point: LGMRGYTWGHVDGTGKPKMRWKHE   identity 42%

  iter   1  generated   96  survived    1  entropy  3.587  best  0.272  ...
  iter  25  generated   74  survived   37  entropy  0.493  best  0.969  ...

consensus     : LMSYADTWFHVKGTGKPMCAVSTM   identity 100%
mean coef     : 0.464  (started at 0.000)
```

Reproduce it with `inssilico demo --length 24 --batch 120 --iterations 25 --seed 1`.

This example demonstrates the optimization loop with a synthetic objective. It
does not establish performance on a biological design task.

---

## How it works

InsSilico runs a cycle rather than a fixed sequence of independent steps. This
is why the loop is plain Python rather than a workflow manager: Snakemake and
Nextflow are built around directed *acyclic* graphs and express "repeat until
converged" awkwardly at best. A Python loop maintains the optimization state,
updates the sequence prior, and decides when to stop. Computationally expensive
work inside an iteration can be distributed using job arrays, cluster
submissions, or another execution system.

The method is an estimation-of-distribution algorithm: it maintains a
factorized categorical distribution over sequences and updates that
distribution using information from scored designs. It is related to the
cross-entropy method.

## Architecture

```
src/inssilico/
├── core/          Pure Python + NumPy; no GPU, subprocesses, or file formats
│   ├── residue_map.py   Source of truth for residue position indices
│   ├── pssm.py          Bias (L, 21), coefficients (L), and update rule
│   ├── gates.py         Hard constraints with pass/fail reasons
│   ├── scoring.py       Rank fusion and weights for matrix updates
│   ├── cascade.py       Evaluation tiers and filter outcomes
│   ├── archive.py       Elite sequences re-seeded into later batches
│   ├── convergence.py   Entropy and best-score plateau detection
│   └── loop.py          Optimizer and mutable state
├── adapters/      Interfaces to external tools
└── io/            Configuration, checkpoints, and content-addressed cache
```

The optimization core does not import from adapters. This separation allows the
core to be tested without a GPU, a ProteinMPNN installation, or network access.
External tools are accessed through three protocols:

```python
Designer.design(pssm, n)          -> list[Design]
Folder.fold(designs, n_seeds)     -> list[Structure]
Scorer.score(designs, structures) -> list[dict[str, float]]
```

This design allows components to be exchanged through configuration — for
example, using a different folding backend.

---

## The method

### The sequence prior

InsSilico maintains two arrays:

| Array | Shape | Meaning |
|---|---|---|
| `bias` | `(L, 21)` | Per-position amino acid probabilities |
| `coef` | `(L,)` | Per-position influence of the matrix: 0 leaves the choice to ProteinMPNN's structural prior; 1 gives full weight to the matrix |

ProteinMPNN supports PSSM inputs through `--pssm_jsonl`, `--pssm_multi`, and
`--pssm_bias_flag`, so the model itself does not need to be modified.

The coefficient starts at zero at every position and increases as the loop
accumulates evidence. This allows the influence of the learned sequence prior
to vary by position.

### Updating the matrix

After each batch, surviving designs are ranked and used to update the PSSM:

```
1. cascade → composite rank per surviving design, within the batch
2. w_k = softmax(-rank_k / τ)
3. counts[i][seq_k[i]] += w_k          for each mutable position i
4. F = normalise(counts)
5. bias ← (1-η)·bias + η·F
6. coef[i] ← coef_max · (1 - 2^(-evidence_i / half_life))
```

The update makes several deliberate choices:

- **Rank metrics before combining them.** Metrics such as ipSAE, pLDDT, RMSD,
  and predicted binding energy have different units and scales. Summing their
  raw values would silently encode an arbitrary exchange rate between them, so
  each is ranked within the batch and the ranks are fused.
- **Use relative performance to update the PSSM.** Designs are compared only
  with others in the same batch. An absolute reward would drift upward as the
  population improves, and the matrix would end up chasing its own moving
  baseline rather than tracking real differences between designs.
- **Retain information from failures.** A design that fails a gate contributes
  negative evidence at the positions responsible, rather than being discarded
  silently. Set `use_failures: false` to test the effect of removing this
  behavior.

Because the best design in every batch receives a composite value of 1.0, that
value cannot be used to track improvement across iterations. Archive ordering
and convergence detection therefore use `primary`, the raw value of the leading
metric. Both values are retained for each design.

### Gates and scores

Gates define requirements that a design must satisfy; scores rank the designs
that pass.

```python
Gate:   (Design, Structure) -> GateResult(passed, reason, positions)
Scorer: (Design, Structure) -> dict[str, float]
```

For example, if binding to a particular epitope is essential, an epitope gate
can exclude designs predicted to bind elsewhere. Treating epitope recognition
only as a weighted score could allow a strong score on another metric to
compensate for binding at the wrong site.

### Limitation: residue interactions

A PSSM represents each position independently. It cannot directly capture a
dependency such as "glutamate at position 14 is favorable only when lysine is
present at position 22." Such interactions can be important at protein
interfaces.

The `Archive` partially addresses this limitation by re-seeding complete elite
sequences into later batches through `archive_fraction`. This helps preserve
favorable combinations, but it does not make the PSSM itself capable of
modeling residue dependencies.

---

## Configuration

Campaigns are defined through configuration files. See
[`configs/example.yaml`](configs/example.yaml) for an example that runs with the
mock backend.

```yaml
target:
  sequence: "NHYVFMWVRQ..."     # or pdb + chain
binder:
  sequence: "LGVFVCEALA..."     # or pdb + chain
  fixed: [6, 28]                # PDB residue numbers; never redesigned

cascade:
  - name: sequence              # Filters applied before folding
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

Positions in the configuration use PDB residue numbers and are resolved through
`ResidueMap`. No other module performs index arithmetic on residues.

### Available gates

| Gate | Purpose |
|---|---|
| `length_unchanged` | Check that the sequence length has not changed |
| `fixed_positions_unchanged` | Check that fixed residues have not been redesigned |
| `no_new_cysteine` | Exclude new cysteines that could interfere with an existing disulfide pattern |
| `no_glycosylation_sequon` | Exclude N-X-S/T sequons that may be glycosylated in yeast |
| `no_protease_site` | Exclude KR/RR sites that may be cleaved in the yeast secretory pathway |
| `monomer_fold` | Check whether the predicted binder retains its scaffold |
| `disulfide_connectivity` | Check predicted disulfide partners, not merely that cysteines are present |
| `epitope_contact` | Check whether the predicted binder contacts the intended target site |
| `metric_threshold` | Apply a configurable numerical cutoff |

---

## Choosing the tools

The default components reflect the intended use case: iterative redesign and
screening of an existing binder scaffold. They can be changed as the project
develops or as a particular campaign requires.

**Sequence design — ProteinMPNN, `v_48_002`.** This low-noise checkpoint is
intended for redesign close to an existing structure. The default `v_48_020` is
tuned for de novo backbones. The choice of checkpoint affects sequence recovery
and should be evaluated for the scaffold being designed.

**Structure prediction — ESMFold2-Fast.** The proposed folding backend supports
all-atom complex prediction without requiring an MSA step in the loop, which
suits designed sequences that have no meaningful alignment. All-atom prediction
also means disulfides are modelled explicitly. Multiple seeds can be used at
different cascade tiers through `n_seeds`; variation across seeds is recorded as
`seed_spread` and is itself a useful discriminator.

**Interface confidence — ipSAE.** ipTM is computed across the whole complex, so
for a short binder against a large target it is dominated by the target and
discriminates poorly. ipSAE restricts the calculation to the interface and is
the better default here.
[DunbrackLab/IPSAE](https://github.com/DunbrackLab/IPSAE) supports several
structure-prediction output formats and reports ipSAE, pDockQ, pDockQ2, and LIS
in a single pass.

**Interface energy — PRODIGY first, Rosetta later.** PRODIGY provides a
relatively fast initial estimate and carries no licensing complications. Rosetta
can be used for more detailed analysis of selected candidates, with attention to
structure preparation and licensing. Energy estimates from unrelaxed predicted
structures should be interpreted cautiously.

Rigid-body docking, interface clustering with Foldseek, and molecular dynamics
are not part of the default iterative loop. They may still be useful for
particular systems or for follow-up analysis of selected candidates.

> **Before a real campaign.** Truncate the target to a construct containing the
> binding site and enough structural context to represent it. Co-folding cost
> grows steeply with total sequence length, so for a large receptor this
> decision affects whether a campaign is feasible at all — often more than the
> choice of folding model. Also verify and record the licenses and
> training-data cutoffs for the tools and model weights used.

---

## Running a real campaign

```bash
inssilico check  --config configs/mine.yaml
inssilico run    --config configs/mine.yaml --out runs/campaign-01
inssilico resume --config configs/mine.yaml --run runs/campaign-01
```

Run `check` before launching a campaign to validate the configuration and
external installations.

One important ProteinMPNN integration detail is the key used in `--pssm_jsonl`
and `--fixed_positions_jsonl` files. These are keyed by PDB stem, then chain. If
they are keyed by chain alone, ProteinMPNN matches no structure and ignores the
file — which is indistinguishable from the PSSM simply having no effect. The
adapter checks for this condition and raises an error.

The optimizer checkpoints four state components — `pssm`, `archive`,
`iteration`, and `rng` — at each iteration under `runs/<id>/iter_NNNN/`. Resume
behavior is tested with the mock backend.

---

## Calibrating filters

Thresholds should be calibrated for the system being designed. Published cutoffs
for metrics such as interaction PAE, complex pLDDT, or binder-aligned RMSD were
developed for different targets and binder modalities and should not
automatically be treated as universal.

If experimental binding data are available for previously designed sequences,
one approach is to:

1. Process a representative set through the configured prediction and scoring
   cascade.
2. Compare each metric with the measured binding outcome.
3. Evaluate the trade-off between retaining experimentally validated binders and
   excluding non-binders.
4. Choose thresholds appropriate for the campaign's experimental capacity and
   objectives.

These analyses can help identify which metrics are informative for a particular
target and scaffold. Their reliability will depend on the size and composition
of the experimental dataset.

---

## Benchmarking

The repository includes configurations for three approaches:

1. **One-shot** — ProteinMPNN sampling without iterative PSSM updates.
2. **Fixed PSSM** — sampling with a sequence prior that remains unchanged.
3. **Adaptive** — sampling with the feedback-guided PSSM update.

```bash
for arm in oneshot fixed_pssm adaptive; do
  inssilico run --config configs/arms/$arm.yaml --out runs/$arm
done
```

The intended comparison uses a shared configuration and equal total compute.
This matters because an iterative approach can spend more computation per design
than a one-shot approach. The benchmark can also be extended with an external
reference, such as a BoltzGen-based design adapter.

These comparisons have not yet been completed. The adaptive method's value
remains an open question until it is evaluated against the baselines.

---

## Testing

```bash
pytest -q                    # Core tests; no GPU; ~1 second
pytest tests/test_loop.py    # End-to-end test with the mock backend
```

The mock folder scores designs against a hidden sequence, allowing the
optimization loop to be tested against a known objective. The end-to-end tests
check that the matrix moves toward that sequence, entropy decreases, `coef`
increases from zero, fixed positions remain unchanged, and a checkpointed run
resumes exactly.

The real adapters are not covered by CI. They depend on external tools and may
require a GPU. Use `inssilico check` to validate your own installation before
running a campaign.

---

## Citing the tools

InsSilico builds on methods and software developed by other groups. Please cite
the relevant original publications and software for the components used in your
campaign, including:

- Dauparas et al. (2022), ProteinMPNN
- Candido et al. (2026), ESMFold2
- Dunbrack (2025), ipSAE
- Xue et al. (2016), PRODIGY

Check the license for each tool and set of model weights separately,
particularly for commercial or drug-development use.

## License

MIT. External tools and model weights have their own licenses. PyRosetta, if
enabled, requires separate consideration for commercial use.
