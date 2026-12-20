# Running NOVA

## Default benchmark protocol

Anomaly-ShapeNet uses the original **40 categories for both training and
evaluation**. The `run` entry point defaults to this protocol, supplies the
category list, and rejects incompatible prepared pools, caches and checkpoints.
Both datasets use **32 pseudo-anomalies per category** in the main setting.


```bash
python -m nova run fit-normal -- --help
python -m nova run cache-asn -- --help
python -m nova run fit-head-asn -- --help
python -m nova run evaluate-asn -- --help
```

Use `--dataset real3d` before the stage name for Real3D-AD.

## Check saved result aggregation

```bash
python -m nova summarize --input results/real3d_seed_count_metrics.json \
  --classes configs/splits/real3d.json --output outputs/real3d.json
python -m nova summarize --input results/asn_seed_count_metrics.json \
  --classes configs/splits/asn_original40.json --output outputs/asn.json
```

Summaries default to scoring-only endpoints (`__evidence_only`) and always use
`point_k16_max`. Use `--score-output all` to inspect every recorded ablation.
The three seeds vary scoring-head initialization/order, not normal-model fitting
or synthesis pools. Main means (O-AUROC/O-AP/P-AUROC/P-AP) are
0.9128/0.8959/0.9599/0.5218 for Real3D-AD and
0.9637/0.9800/0.9716/0.7682 for Anomaly-ShapeNet.

## Align raw Anomaly-ShapeNet data

```bash
python -m nova run align-asn -- \
  --root data/asn/pcd --out artifacts/asn_alignment
```

Install the native TEASER++ dependency first; it is not part of the `data` extra.
See [ASN_ALIGNMENT.md](ASN_ALIGNMENT.md). This estimates poses from normal
references, whereas the following command replays already-recorded transforms.
Neither command is a claim that all paper artifacts are already bundled.

## Replay original preprocessing

```bash
python -m nova preprocess --dataset asn \
  --manifest artifacts/replay_manifest.json --data-root data \
  --output artifacts/processed
```

This requires original numerical transforms, authoritative FPS indices and
coordinate/order checksums. It never silently registers, resamples or filters
points to make inputs fit. See [PREPROCESSING.md](PREPROCESSING.md) for the
manifest schema, original-transform export and remaining asset requirements.

## Score a new calibrated response file

```bash
python -m nova score --input artifacts/calibrated_responses.npz \
  --output outputs/scores.npz
```

Input: nonnegative `evidence_tail` `[N]` (or batched), plus `local_index` `[N,K]`
(or batched) with `K>=16` in the same point order, including the center point.
`normal_z` is optional and ignored by the default scoring-only output.
Output: `point` map and `object=max(point)`. Inputs are **already calibrated**
using normal training data; raw model logits are not interchangeable with them.
Explicit `--score-output normal` or `--score-output fusion` requires `normal_z`
and is for ablations. No binary prediction or FPR is inferred automatically:
each output needs its own normal-data threshold. See [the protocol](PROTOCOL.md)
for the zero-tail floor and degenerate-quantile checks.

## Organization

```text
configs/                 explicit protocols and category lists
src/nova/                public CLI, current scoring and aggregation
src/core/geometry/          geometry / normal-surface residual implementation
src/core/detection/       normal model, paired head, calibration, scoring
src/entries/             preserved experiment entry points and dependencies
tests/                   small deterministic correctness tests
results/                 sanitized category metrics, no raw samples
docs/                    workflow, data contracts and known limitations
scripts/                 release integrity checks
```

Internal historical names are retained for import and checkpoint compatibility;
they do not define new method variants. The `joint` name in a cached-head trainer
does **not** mean that the normal model is jointly updated.

## Workflow navigation

```bash
python -m nova run fit-normal -- --help
python -m nova run synthesize -- --help
python -m nova run fit-head-asn -- --help
python -m nova run --dataset real3d evaluate-real -- --help
```

See [WORKFLOW.md](WORKFLOW.md) for stage inputs, original entry-point mapping,
and the distinction between current public scoring and archived pooling ablations.
Do not run inherited defaults as though they were every dataset's main settings.
