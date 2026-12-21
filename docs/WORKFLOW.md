# Execution map

Start with [the 32-pair replay](REPLAY.md) for the main results. The table below also lists optional and historical stages.

Use `python -m nova run STAGE -- --help` for exact flags. The default dataset is
Anomaly-ShapeNet original 40 for both training and evaluation. For Real3D-AD use
`python -m nova run --dataset real3d STAGE -- --help`. The aliases below
check input category scope before executing the preserved mathematical code.
They are not a promise that missing prepared assets are automatically supplied.

| Stage | Alias | Required input / output |
|---|---|---|
| ASN raw pose and normalization | align-asn | raw original 40 training/test point clouds → aligned NPZ/PLY and normal-only class metadata |
| Original preprocessing replay | preprocess (top-level command) | raw XYZ, recorded transform, original FPS, GT and hashes → row-audited processed data |
| Prepared normal pool | prepare | aligned training objects and frozen FPS → references/scans |
| Normal residual bank | residual-bank | normal pool → local residual events |
| Residual chart | fit-chart | context-aware residual bank → generic fixed-residual-shape chart checkpoint |
| Synthesis | synthesize | normal pool, residual bank, chart/boundary checkpoint → paired panel |
| Normal geometry | fit-normal | normal pool, architecture/scale contract → normal checkpoint |
| Real3D normal refinement | refine-normal-real | historical normal/cache assets → refined checkpoint |
| ASN frozen features | cache-asn | fixed normal checkpoint, pool, panel → memmaps |
| Real3D frozen features | cache-real | fixed normal checkpoint, pool, panel → explicit-LOO memmaps |
| ASN head | fit-head-asn | memmaps → paired anomaly-scoring head |
| Real3D head | fit-head-real | memmaps → paired anomaly-scoring head |
| Saved-checkpoint testing | evaluate-asn / evaluate-real | checkpoints, references, authoritative test FPS |
| Portable prepared-query testing | evaluate (top-level command) | replay output, pool, checkpoints → four metrics with object=max(point) |
| Current metric extraction | summarize | recorded per-category metrics → max-map macro |

`residual-bank` now uses the recovered same-center bank with `context_id` and
signed normal correspondence, for either selected category list. `fit-chart`
selects the generic, fixed-residual-shape, pointwise-only contract required by
the synthesis loader. This repairs a broken bank-to-synthesis interface; it does
not establish that all historical chart training settings have been recovered.
`fit-normal` can initialize fresh weights from the packaged architecture JSON
without loading learned parameters from an old checkpoint. The fixed baseline
scale is recorded there, not re-estimated during packaging. Real3D-AD's historical
two-stage normal training remains a distinct path with external asset requirements.

See [PREPROCESSING.md](PREPROCESSING.md) for row-preserving replay. Use the new
top-level `evaluate` for current scoring; archived evaluation aliases retain
historical defaults/ablation dependencies. The JSONs under `configs/` document
the protocol, but do not yet drive every archived trainer's budget automatically.
Pass and audit training budgets explicitly rather than assuming a generic default
is the main configuration for every dataset.

Current `score`, `evaluate`, and `summarize` commands default to the scoring-head
output alone. `normal` and `fusion` are opt-in ablations. The Real3D `fit-head-real`
wrapper now supplies count 32, soft_broad and the three main seeds unless explicitly
overridden; the ASN wrapper selects its count 32 recipe and first seed 20260915.
Run the ASN head stage separately with `--seed 20260915`, `20260916`, and `20260917`
and distinct output paths to obtain the three-seed comparison. The archived evaluation
aliases export multiple arms: summarize their saved results rather than using
the historical top-level macro as the main result.

[ASN_ALIGNMENT.md](ASN_ALIGNMENT.md) documents the recovered ASN registration
source and its native dependency. `align-asn` estimates poses; `preprocess`
applies existing recorded poses. Keep these distinct when checking reproducibility.

The synthesis entry emits several historical arms for controlled analysis;
`soft_broad` is the manuscript's selected normal-surface consensus arm. Other
arms are not additional contributions. The Real3D head uses explicit leave-one-
reference-out features with fixed displacement statistics removed (233 features);
ASN uses the rich feature contract (236 features). Do not swap those contracts.

Suggested inspection order:

1. `src/core/geometry/normal_residual_chart.py` and
   `src/core/synthesis/consensus.py`:
   signed residuals, detrending, ranks, consensus and severity.
2. `src/core/detection/leave_center_out_covariance.py`:
   normal geometry and conditional covariance.
3. `src/core/detection/anomaly_evidence_branch.py`:
   frozen features, small MLP and paired loss.
4. `src/core/detection/tail_calibration.py` and `src/nova/scoring.py`:
   normal calibration and the current shared point/object scoring rule.

### Real3D-AD evaluation paths

For prepared point clouds use the top-level `nova evaluate` command described in
[preprocessing](PREPROCESSING.md). The historical `evaluate-real` stage additionally
loads the original scorer and data adapters from `--upstream-code-root`.
Those external modules include `core.generative.point_scorer`,
`core.minimal.observables` and `entries.train_eval_real3d_synthesis_quality`.
They are not included in this repository. The CLI help check does not load these assets.

### Reference neighborhoods and scan seeds

Run `prepare` before `fit-normal`. Each class now includes
`references/cross.npy` with axes (query reference, target reference, point,
neighbor). The four nearest neighbors include within-reference entries.
The model masks the query reference during leave-one-out training.

A full ASN40 preparation with `asn_aligned_v2_frozen` preserves the category
random streams assigned before filtering the original pool. Only the 40 selected
classes supply data. Each class manifest records the scan seed and stream index.
This index affects synthetic scan generation and does not change training order.

To generate only the main arm from a prepared ASN40 pool and residual bank:

```bash
python -m nova run synthesize -- --main-only --pool-root artifacts/pool \
  --bank-root artifacts/bank --output-root artifacts/main_panel --device cuda
```

The main arm uses the fixed four-dimensional residual decomposition with ridge
0.001. Amplitude calibration uses the training contexts of the spatially
disjoint split. The learned chart is only needed to generate the interpolation
ablation. Select either `--main-only` or `--chart-checkpoint FILE`. ASN retains the 64-row schedule for nested count experiments. Real3D-AD uses the historical 32-row subset order. The main training recipe uses 32 pairs per class. See [recorded replay](REPLAY.md).
