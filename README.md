# NOVA · ICLR 2027

## From Variation to Violation: Learning 3D Anomaly Shapes from Normal Surfaces

[Liming Liu](https://github.com/keepkeen), Lianbo Ma (corresponding author), Kaifang Long, Guoyang Xie

Northeastern University · CATL

[Paper on OpenReview](https://openreview.net/forum?id=z4bzVxEI0L) · [Quick start](#quick-start) · [Data preparation](docs/PREPROCESSING.md) · [Training and evaluation](docs/WORKFLOW.md) · [Results](results/) · [Citation](#citation)

NOVA learns **what a defect can look like from normal 3D surfaces**. It extracts local differences between aligned normal objects, amplifies them beyond typical variation, and trains a small scoring head to rank the same points before and after deformation. At test time the maximum of the point map gives the object score.

![NOVA pipeline showing normal-surface differences, pseudo-anomaly synthesis and paired scoring](assets/overview.png)

## Main results

Mean scores in percent over three scoring-head seeds, with 32 synthetic pairs per category. Each category has equal weight. The normal model and synthetic pairs are fixed across seeds.

| Dataset | Categories | Object AUROC | Object AP | Point AUROC | Point AP |
|:--|--:|--:|--:|--:|--:|
| [Real3D-AD](results/per_category_real3d.csv) | 12 | 91.28 | 89.59 | 95.99 | 52.18 |
| [Anomaly-ShapeNet](results/per_category_asn.csv) | 40 | 96.37 | 98.00 | 97.16 | 76.82 |

## Quick start

**Rebuild the result tables** with Python 3.10 or 3.11 and the standard library. No GPU, dataset or weights are needed for this step.

```bash
git clone https://github.com/keepkeen/NOVA.git
cd NOVA
python results/reaggregate.py
```

This checks the saved category and seed records and writes ten CSVs, including [main scores with standard deviations](results/main_results.csv), [sample counts](results/quantity_results.csv), [training budgets](results/training_budget_results.csv) and [registration sensitivity](results/alignment_results.csv).

**Run the implementation** in an isolated environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m nova stages
python -m pytest -q
```

For a small CPU example of paired training, calibration and evaluation, run `python -m pytest -q tests/test_scratch_integration.py`. The test uses a diagnostic fixture. For PCD input, install `python -m pip install -e '.[data]'`. On macOS, run Open3D preprocessing separately from PyTorch. Raw Anomaly-ShapeNet registration also requires [TEASER++](docs/ASN_ALIGNMENT.md).

## Code map

Start with [the 13 CLI stages](src/nova/cli.py). Each stage has one [entry point](src/entries/). The implementation is grouped by task:

| Package | Responsibility |
|:--|:--|
| [geometry](src/core/geometry/) | Surface charts, reference graphs and nearest neighbors |
| [synthesis](src/core/synthesis/) | Consensus profiles, severity, displacements and scan perturbations |
| [detection](src/core/detection/) | Covariance prediction, anomaly scoring, calibration and pooling |
| [training](src/core/training/) | Feature caches, training recipes, refinement and checkpoints |
| [real3d](src/core/real3d/) | Reference frames, dataset adapters and evaluation for Real3D-AD |

## Reproducing the experiments

| Step | Guide | Implementation |
|:--|:--|:--|
| Prepare point clouds and preserve label correspondence | [Preprocessing](docs/PREPROCESSING.md) | [Data interface](src/nova/preprocess.py) |
| Fit normal geometry and synthesize deformations | [Workflow](docs/WORKFLOW.md) | [Surface residuals](src/core/geometry/) |
| Train the paired scoring head and evaluate | [Commands](docs/USAGE.md) | [Detector](src/core/detection/) · [Scoring](src/nova/scoring.py) |
| Compare runs across datasets and seeds | [Protocol](docs/PROTOCOL.md) | [Configurations](configs/) · [Saved metrics](results/) |

For commands from raw point clouds through evaluation, see [Recorded-input replay](docs/REPLAY.md).
The source checkout includes the training and evaluation code, tests and paper metrics.
The official datasets and separate pose and sampling bundles are required for exact input replay.
The bundles are pending release.

A three-seed run with fresh weights matched the Anomaly-ShapeNet 40-category
results using recorded poses and sampling. On Real3D-AD, the run with regenerated
calibration variants reached 50.76% point AP versus 52.18% in the paper.
See [validation results and limitations](docs/REPRODUCIBILITY.md).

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
