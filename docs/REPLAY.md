# Replaying the 32-pair benchmark

Start with the [GPU environment and data layout](../README.md#reproducing-the-experiments).
Run commands from the repository root, with the GPU environment active and
`PYTHONPATH="$PWD/src"`. Below, set `REAL` and `ASN` to your raw dataset roots.

## Download and verify the inputs

The [replay-v1 release](https://github.com/keepkeen/NOVA/releases/tag/replay-v1)
contains three ZIP files and SHA256SUMS. The runner fetches only the files for
the chosen dataset. To prefetch them on a connected machine, run:

```bash
python -m nova.reproduce --dataset real3d --download-only
python -m nova.reproduce --dataset asn --download-only
```

Transfer `artifacts/replay-v1/` to the same location in the destination clone.
Alternatively download the archives from the release page and use
`--bundles /path/to/directory` throughout. Leave the ZIPs compressed. Existing
files with the expected SHA-256 digests are used offline. The runner refuses
to overwrite a file whose checksum fails.

| Archive | Contents |
|---|---|
| `asn-replay-v1.zip` | 160 train and 1,312 test transform records and sampling orders |
| `real3d-replay-v1.zip` | 48 train and 1,206 test transform records and sampling orders |
| `real3d-normal-sampling-v1.zip` | Sampling indices, jitter states and training order for 1,536 normal queries |

These are NOVA preprocessing records derived from [Real3D-AD](https://github.com/M-3LAB/Real3D-AD)
(Jiaqi Liu et al., NeurIPS 2023) and [Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet)
(Wenqiao Li et al., CVPR 2024). Both upstream datasets are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite their authors.
The archives omit raw point clouds, ground-truth arrays and learned weights.

## Inspect the workflow

```bash
export REAL=/data/Real3D-AD-PCD
export ASN=/data/Anomaly-ShapeNet-v2/dataset/pcd

python -m nova.reproduce --dataset asn --data-root "$ASN" --output outputs/asn --dry-run
python -m nova.reproduce --dataset real3d --data-root "$REAL" --output outputs/real3d \
  --calibration recorded --dry-run
```

Remove `--dry-run` to execute. Each stage runs in a separate process.
`run.json` records the commands. The workflow uses the original 40
Anomaly-ShapeNet categories and all 12 Real3D-AD categories. It runs the
normal model, residual bank, main synthesis, feature cache, paired heads
and scoring-only evaluation. Each object score is the maximum of its point
map. The workflow does not train a residual chart or require TEASER++.

## Run Real3D-AD across two environments

For the closest replay, we trained Stage A on an A100, repeated Stage B
on the original RTX 4090 stack and verified the resulting model parameters
against the paper checkpoint. Scoring heads and tests were run on an A100.
To reproduce this split, use shared storage mounted at identical absolute
paths and the same source revision. Use the same dataset, output and bundle
paths throughout. Set `CUDA_VISIBLE_DEVICES` to the intended GPU on each host.

1. **A100** · Use the README environment for the first 768 normal updates.

```bash
python -m nova.reproduce --dataset real3d --data-root "$REAL" --output outputs/real3d \
  --calibration recorded --stop-after initial
```

2. **RTX 4090** · Run 1,536 refinement updates. Use the following separate
environment on Linux x86-64. No point cloud reader or PyG extension is needed
during refinement.

```bash
python3.12 -m venv .venv-refine
source .venv-refine/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==2.3.2 scipy==1.16.0 scikit-learn==1.8.0 plyfile==1.1.2
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m nova.reproduce --dataset real3d --data-root "$REAL" --output outputs/real3d \
  --calibration recorded --resume --stop-after normal
```

3. **A100** · Return to the original environment and finish the three heads and tests.

```bash
python -m nova.reproduce --dataset real3d --data-root "$REAL" --output outputs/real3d \
  --calibration recorded --resume
```

For a single GPU use the [one-command runs](../README.md#3-run-one-or-both-datasets).
GPU model, CUDA libraries and numerical kernels can affect training even with fixed seeds.

## Which Real3D calibration should I use?

* **Recorded** checks the Stage A model digest, then uses the saved
  [90th and 99th percentiles](../src/nova/resources/real3d_normal_quantiles.json).
  The original calibration used 32 normal records per class and every eighth
  point. The complete raw calibration subset survives for only one class.
* **Regenerated** computes both percentiles from eight uniformly sampled
  subsets per training reference. This changes point spacing and reference
  overlap. Use this mode to estimate your own calibration, including when
  Stage A does not match. Report it separately from recorded calibration.

```bash
python -m nova.reproduce --dataset real3d --data-root "$REAL" \
  --calibration regenerated --output outputs/real3d-regenerated
```

## Diagnostics

* **Check inputs first.** Use `--stop-after inputs` to validate file identities,
  coordinate order, sampling indices and mask hashes before training. Preserve
  all files, including clouds with the same coordinates and distinct GT.
* **Resume only at stage boundaries.** Keep the same arguments and add
  `--resume`. The runner skips completed stages. A remaining `.started`
  marker indicates a running or interrupted stage. Check its process and logs
  before starting a separate run in a new directory. No partial optimizer
  checkpoint is resumed automatically.
* **Compare results.** Read `summary.json` and each `metrics_<seed>.json`.
  The summary checks category membership, object counts, scoring mode, the
  shared normal checkpoint and per-class means. See [measured differences](REPRODUCIBILITY.md).
