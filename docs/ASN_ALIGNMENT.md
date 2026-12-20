# Anomaly-ShapeNet raw alignment

## Recovered source, not a substitute algorithm

The nonempty archived ASN runner is now included at
`src/entries/run_align_norm_only_train_test_v2_20260707.py`. Its bytes are unchanged
from the retained source bundle:

```text
SHA256: 20759292f229bbb3998938f1f725c3d3d5f213148479a4139d688e51e3081dbf
```

The saved run configuration agrees with this copy's preprocessing defaults. This
is source recovery, not a claim that a fresh registration reproduces every saved
pose bit for bit. The old execution environment and the entire historical run
have not been independently reproduced by this release. For exact existing
coordinates use [recorded-transform replay](PREPROCESSING.md).
In one real-object probe, recomputing the robust center in the current local
environment differs from the saved center by at most 2.98e-8. The cause has not
been isolated; this is not a full pose comparison. Applying the saved transform
still reproduces that object's archived coordinates exactly. Do not conflate
these two validation claims or silently replace the saved experiment assets.

The recovered code fits a normal-reference pose and class normalization using
training normals; test objects are registered against saved training anchors and
use the training normalization. It preserves full-resolution points and records
out-of-bounds statistics without hard or soft clipping. Test labels do not enter
the registration or normalization fit.

## Dependencies

```bash
python -m pip install -e '.[data,dev]'
```

Also install working **TEASER++ Python bindings** (`teaserpp_python`) from the
[official upstream project](https://github.com/MIT-SPARK/TEASER-plusplus), following
its Python build instructions for your platform. This native dependency is not
bundled and is not installed by the `data` extra. Record the installed build and
Open3D version when producing new alignment assets. Do not treat a newly installed
version as the verified historical environment.

The `nova run align-asn` wrapper requires the TEASER bindings to import and expose
the expected solver. The original code would otherwise continue without that
backend; the wrapper rejects this accidental environment change. Original
geometric fallback behavior for insufficient correspondences remains unchanged.
Run preprocessing as a separate process from model training, particularly on
macOS where the tested Open3D/PyTorch import combination was unstable.

## Run

Arrange the official original `pcd` tree as:

```text
data/asn/pcd/<class>/train/*.pcd
data/asn/pcd/<class>/test/*.pcd
data/asn/pcd/<class>/GT/*.txt
```

```bash
python -m nova run align-asn -- \
  --root data/asn/pcd --out artifacts/asn_alignment
```

The wrapper supplies the original40 category list, `--mode all`, and `--save-ply`.
It rejects missing class splits, incompatible class lists, missing TEASER bindings,
overlapping raw/output directories and existing output directories. It does not
launch the historical extra-category (`new_pcd`) command. Normal detection
training/evaluation also continue to default to these same40 categories.

Use `--mode train` to prepare training references first. A later `--mode test`
may reuse that output only if training metadata exists and test output does not.
No automatic resume or overwrite is claimed; keep failed-run outputs for diagnosis
and choose a fresh destination. `--help` displays original arguments, including
research options that the guarded wrapper may reject.

Main recorded defaults (do not substitute the Real3D-AD defaults):

| Setting | Value |
|---|---|
| Instance center | robust AABB, q=0.005 |
| Class bounds / padding | q=0.001 / 0.08 |
| Coarse backend | TEASER++ |
| Voxel / noise ratios | 0.02 / 0.02 |
| PCA / random initializations | enabled / 8, seed0 |
| ICP multiplier / point-to-point / point-to-plane iterations | 1.5 / 20 / 50 |
| Training borderline repair | enabled, original acceptance checks |
| Training anchors for test | 3 |
| Clipping | none |

The guarded command retains the original numerical defaults. If a numerical
option is explicitly overridden, that run is a changed configuration and must
not be reported as the original protocol without a separate justification.

## Outputs and connection to detection

Outputs include per-category `class_meta_train.json`, full-resolution aligned
NPZ/PLY, and per-sample quality/transform records. Raw point indices are retained.
**Alignment is not FPS and does not export detector GT masks.** Continue through
the [preprocessing replay/export interface](PREPROCESSING.md), supplying point GT
and authoritative FPS indices. For existing experiments these assets must be
matched to the exact archived point order; do not attach old FPS indiscriminately
to independently recomputed alignment outputs.

Full original transform/FPS asset bundles are still separate from this source
release. The recovered code removes the missing-source obstacle; it does not by
itself establish complete raw-data-to-paper reproduction.

## Anonymity

The submitted source and launch instructions contain no original account names,
machine addresses or absolute home-directory paths. The old server-specific shell
launcher is deliberately not shipped. Like the original implementation, locally
generated NPZ/JSON logs can contain the running user's filesystem paths. Do not
upload those raw logs or NPZ metadata to a public repository. Use
`scripts/export_saved_transform.py` to export only numerical transform fields,
and audit any separately released artifacts before publication.
