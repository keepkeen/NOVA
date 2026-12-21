# Original-transform replay

## Scope

This command restores **application of the recorded transforms**, rather than
re-estimating poses. The recovered ASN estimator is now available separately via
[align-asn](ASN_ALIGNMENT.md). Replay deliberately does not substitute a new ICP,
normalization or FPS implementation. A replay is accepted only if the resulting
float32 coordinates (including row order) match the expected checksum.

The archived Anomaly-ShapeNet transform order is: subtract the saved initial
center, apply the saved rigid transform, subtract the saved normalization center,
then divide by the saved scale. These operations retain the original float32
rounding order. No points are dropped or reordered.

Real3D-AD test records additionally retain the old normalization center/scale.
The old float32 intermediate is reconstructed, then remapped in float64 to the
final training normalization and clipped at the recorded bound, before casting
back to float32. Omitting this intermediate is not numerically identical.
Real3D-AD training transforms are recovered from the original per-sample records.

## Export numerical transforms without private metadata

```bash
python scripts/export_saved_transform.py \
  --input data/original/sample.npz --output data/transforms/sample.json

python scripts/export_saved_transform.py \
  --input data/original/train_stats.jsonl --class-name airplane \
  --sample 128_template.pcd --output data/transforms/train_sample.json
```

The second form selects exactly one successful recorded training transform.
Recorded test JSON is also accepted. Only numerical transform fields are exported;
paths, user names, free-form metadata and the original environment are not copied.
Exporting a transform alone does not verify it against the point cloud.

## Input manifest

The top-level JSON has a `samples` list. Each record contains:

| Field | Meaning |
|---|---|
| `class_name`, `split`, `stem` | Unique identity; split is `train` or `test` |
| `object_label` | Explicit binary label; training objects must be normal |
| `source` | Raw PCD, PLY or Nx3 NPY, relative to `--data-root` |
| `transform` | Saved numerical transform JSON or original transform NPZ |
| `fps_indices` | Original 16,384-element integer NPY, in original order |
| `source_xyz_sha256` | `nova.preprocess.xyz_digest(raw_xyz)` |
| `processed_xyz_sha256` | Same digest of the independently retained processed XYZ |
| `fps_sha256` | `nova.preprocess.index_digest(original_indices)` |
| `point_mask` | Dense binary NPY in raw row order; recommended for test GT |
| `gt_xyz_labels` | Alternative raw XYZ+label text; not already transformed GT |
| `gt_delimiter` | Optional text delimiter; comma by default, null for whitespace |
| `defect_type` | Optional output grouping name, not used as a model input |

All asset paths are relative to the data root; absolute paths and parent escapes
are rejected. The manifest must cover the selected category list. For an anomalous
test object, missing point GT is an error. Normal objects may omit an all-zero mask.
Dense masks are preferable to coordinate matching, particularly where clipping
creates coincident points. Conflicting GT assignments are rejected.

**Do not derive the expected processed checksum from the newly replayed output:**
that would make the check circular. Hash the independently archived processed
coordinates and original FPS first. Likewise, a checksum does not establish that
a file has the correct scientific provenance; retain the original asset record.

## Execute and connect the stages

```bash
python -m nova preprocess --dataset asn \
  --manifest artifacts/replay_manifest.json --data-root data \
  --output artifacts/processed

python -m nova run prepare -- \
  --aligned-root artifacts/processed/aligned \
  --fps-root artifacts/processed/fps --output-root artifacts/pool
```

The replay writes aligned PLY without changing point rows, copies the validated
FPS ordering, and exports test masks/metadata plus a completion manifest. The
manifest stores only numerical transforms, sample identities and hashes, not
absolute source paths. On failure, no `COMPLETE` manifest is written; inspect the
failure and choose a new output directory. Existing outputs are never overwritten.

Use `--dataset real3d` for both commands when preparing Real3D-AD. The exported
directory layout intentionally follows the portable reader's conventions for both
datasets; an internal `fps/asn` directory name does not change the dataset scope.
The prepared-normal-pool command does not automatically recreate every historical
Real3D scan-generation or normal-model refinement asset.

After obtaining compatible checkpoints and a normal pool:

```bash
python -m nova evaluate --dataset asn \
  --processed-root artifacts/processed --pool-root artifacts/pool \
  --base-checkpoint artifacts/normal.pt --head-checkpoint artifacts/head.pt \
  --recipe soft_broad__rich__count32__scan --output outputs/metrics.json
```

This uses the original dataset-specific feature/scoring kernels but takes the
object maximum of the same point map. It does not require the old stage-9 feature
caches. Before evaluation it verifies point/FPS/mask hashes and checkpoint class
scope. The result is **not automatically paper-eligible**: complete official splits,
checkpoint/pool lineage and the full protocol still need a separate audit.

## Verification and remaining coverage

Three real-file probes reproduce archived coordinates exactly in the tested CPU
environment: an Anomaly-ShapeNet training object (44,766 points), a Real3D-AD
training object (383,913 points), and a Real3D-AD test object (182,495 points).
Each has maximum absolute coordinate difference zero. These are representative
checks, **not a full-dataset assertion**. The numerical Real3D-AD training records
cover 48 objects in 12 categories, but the entire collection has not yet been
replayed and verified by this release.

Complete redistributable per-sample transform/FPS/checksum manifests are not yet
bundled. The ASN pose-estimation source has been recovered and included, but a
fresh full-dataset registration has not been compared against every original
transform. Consequently, the package does not claim to align new scans exactly
as the historical run did, nor to reproduce all paper results from a fresh raw
download.

The original Real3D-AD training records specify symmetric clipping after
normalization. Export with `clean_transform` to preserve this bound. In an audit
of 48 training clouds, seven required clipping to recover the archived rows.
ASN training uses no clipping. Always check the output coordinate hash.

For Real3D-AD test rows with original text labels, set `gt_mapping` to
`real3d_raw`, `gt_delimiter` to JSON null, and supply `point_mask_sha256` for
the complete dense mask. Set `gt_subset` for the recorded subset projections.
This mode first matches raw coordinates at 1e-5 resolution, retaining duplicate
rows in file order. For subsets or incomplete matches it projects onto the first
matching row and uses a bounded nearest neighbor for unmatched coordinates.
Check the dense mask digest before subsampling. Clipped coordinates can coincide.
