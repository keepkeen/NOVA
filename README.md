# NOVA · ICLR 2027

## From Variation to Violation: Learning 3D Anomaly Shapes from Normal Surfaces

[Liming Liu](https://github.com/keepkeen), Lianbo Ma (corresponding author), Kaifang Long, Guoyang Xie

Northeastern University · CATL

[Paper on OpenReview](https://openreview.net/forum?id=z4bzVxEI0L) · [Quick start](#quick-start) · [Reproduce the results](#reproducing-the-experiments) · [Data preparation](docs/PREPROCESSING.md) · [Training stages](docs/WORKFLOW.md) · [Results](results/) · [Citation](#citation)

NOVA learns **what a defect can look like from normal 3D surfaces**. It extracts local differences between aligned normal objects, amplifies them beyond typical variation, and trains a small scoring head to rank the same points before and after deformation. At test time the maximum of the point map gives the object score.

![NOVA pipeline showing normal-surface differences, pseudo-anomaly synthesis and paired scoring](assets/overview.png)

## Main results

Mean scores in percent over three scoring-head seeds, with 32 synthetic pairs per category. Each category has equal weight. The normal model and synthetic pairs are fixed across seeds.

| Dataset | Categories | Object AUROC | Object AP | Point AUROC | Point AP |
|:--|--:|--:|--:|--:|--:|
| [Real3D-AD](results/per_category_real3d.csv) | 12 | 91.28 | 89.59 | 95.99 | 52.18 |
| [Anomaly-ShapeNet](results/per_category_asn.csv) | 40 | 96.37 | 98.00 | 97.16 | 76.82 |

## Quick start

Clone the repository once. The third command **rebuilds tables from saved
metrics** with the Python standard library. For training on the original
data, continue to [Reproducing the experiments](#reproducing-the-experiments).

```bash
git clone https://github.com/keepkeen/NOVA.git
cd NOVA
python results/reaggregate.py
```

This checks the saved category and seed records and writes ten CSVs, including [main scores with standard deviations](results/main_results.csv), [sample counts](results/quantity_results.csv), [training budgets](results/training_budget_results.csv) and [registration sensitivity](results/alignment_results.csv).

**Run CPU checks** in an isolated environment with Python 3.10 or 3.11. For full training, go to [GPU setup](#1-set-up-a-linux-gpu-environment).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'numpy==1.26.4'
python -m nova stages
python -m pytest -q
```

The CPU example pins NumPy 1.26.4 to avoid macOS matrix multiplication warnings.
For a small CPU example of paired training, calibration and evaluation, run `python -m pytest -q tests/test_scratch_integration.py`. The test uses a diagnostic fixture. For PCD input, install `python -m pip install -e '.[data]'`. On macOS, run Open3D preprocessing separately from PyTorch. Raw Anomaly-ShapeNet registration also requires [TEASER++](docs/ASN_ALIGNMENT.md).

## Reproducing the experiments

The commands below train the normal model, synthesize the training pairs, fit
three scoring heads, and evaluate the official test split. They download the
[replay bundles](https://github.com/keepkeen/NOVA/releases/tag/replay-v1)
and check their SHA-256 digests. These archives contain registration
parameters, point indices, hashes, and sampling metadata. You supply the
original point clouds and annotations. No pretrained weights are required.

### 1. Set up a Linux GPU environment

Run from the repository root. The reference A100 run used **Python 3.12,
PyTorch 2.6.0 and CUDA 11.8**. Use a separate environment from the CPU quick
start. Here we run the source tree directly to match the GPU environment.
The last two packages enable CUDA farthest-point sampling for Anomaly-ShapeNet.

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==2.4.0 scipy==1.16.3 scikit-learn==1.8.0 plyfile==1.1.2 open3d==0.19.0
python -m pip install torch-geometric==2.8.0.post1
python -m pip install --only-binary=:all: torch-cluster==1.6.3+pt26cu118 -f https://data.pyg.org/whl/torch-2.6.0+cu118.html
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -c 'import torch, torch_cluster; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

For later sessions, activate the environment and repeat the two `export`
commands. Use a new output directory with enough disk for caches. Allow
at least 116 GiB free before caching Anomaly-ShapeNet features.

### 2. Download the official data

| Dataset | Download | Directory passed to NOVA |
|---|---|---|
| Real3D-AD | [Real3D-AD PCD archive](https://github.com/M-3LAB/Real3D-AD) | Parent of the 12 categories, including `airplane/{train,test,gt}` |
| Anomaly-ShapeNet | [Anomaly-ShapeNet-v2.zip](https://github.com/Chopper-233/Anomaly-ShapeNet) | `dataset/pcd`, containing `ashtray0/{train,test,GT}` and the other [39 original classes](configs/splits/asn_original40.json) |

Keep the original filenames, point order, and annotations. Use raw PCD files,
including all four normal training scans per class. The recorded transforms
replace the registration step, so these commands do not require TEASER++.

### 3. Run one or both datasets

Replace the example paths with your dataset roots. Each command runs all
three seeds (20260915, 20260916, 20260917) with 32 pairs per category.

```bash
python -m nova.reproduce --dataset asn \
  --data-root /data/Anomaly-ShapeNet-v2/dataset/pcd --output outputs/asn

python -m nova.reproduce --dataset real3d --calibration recorded \
  --data-root /data/Real3D-AD-PCD --output outputs/real3d
```

**Real3D-AD calibration matters.** The recorded mode verifies the newly trained
Stage A weights against their original digest, then uses two normal-data
quantiles saved before Stage B. Most original calibration clouds are unavailable.
To recompute these statistics from new samples of the training normals, choose
`--calibration regenerated` and a separate output directory. This changes the
refinement loss. We report both settings below.

Add `--dry-run` to inspect every command without running it. For offline
downloads, stage boundaries, and the original 4090 refinement environment,
see [the replay guide](docs/REPLAY.md).

### 4. Check your results

Read `summary.json` in the output directory. It reports fractions on a 0–1
scale, averaged across categories within each seed and then across seeds.
Each `metrics_<seed>.json` includes all per-category metrics. Compare with
the following measured runs, shown in percent.

| Run | Object AUROC | Object AP | Point AUROC | Point AP |
|:--|--:|--:|--:|--:|
| Anomaly-ShapeNet, A100 | 96.37 | 98.00 | 97.16 | 76.82 |
| Real3D-AD, recorded calibration, A100 | 91.36 | 89.74 | 95.84 | 52.03 |
| Real3D-AD, regenerated calibration, A100 | 90.81 | 89.41 | 95.87 | 50.76 |
| Real3D-AD, original normal weights, retrained heads | 91.27 | 89.59 | 95.99 | 52.18 |

The last row used the archived normal model on an A100. An independent
Stage B run on an RTX 4090 with recorded quantiles reproduced its weights
exactly. The three newly trained heads reached 52.1771% point AP versus
52.1802% in the paper. See the [controlled comparisons](docs/REPRODUCIBILITY.md)
for the remaining numerical differences.

## Code map

Start with [the 13 CLI stages](src/nova/cli.py). Each stage has one [entry point](src/entries/). The implementation is grouped by task:

| Package | Responsibility |
|:--|:--|
| [geometry](src/core/geometry/) | Surface charts, reference graphs and nearest neighbors |
| [synthesis](src/core/synthesis/) | Consensus profiles, severity, displacements and scan perturbations |
| [detection](src/core/detection/) | Covariance prediction, anomaly scoring, calibration and pooling |
| [training](src/core/training/) | Feature caches, training recipes, refinement and checkpoints |
| [real3d](src/core/real3d/) | Reference frames, dataset adapters and evaluation for Real3D-AD |

See the [module migration guide](docs/MIGRATION.md) for the mapping from earlier filenames.

## Citation

```bibtex
@inproceedings{liu2027nova,
  title     = {From Variation to Violation: Learning {3D} Anomaly Shapes from Normal Surfaces},
  author    = {Liu, Liming and Ma, Lianbo and Long, Kaifang and Xie, Guoyang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=z4bzVxEI0L}
}
```

## Acknowledgments

This work is supported by the National Natural Science Foundation of China under Grant 62472079.

For implementation questions, please [open an issue](https://github.com/keepkeen/NOVA/issues). See [usage rights](NOTICE.md) and [third-party dependencies](THIRD_PARTY.md).
