# Release validation

See [benchmark replay results](REPRODUCIBILITY.md) for full training and evaluation.

## Component checks

The original implementation was installed into a fresh Python 3.10 environment. The following
checks are component checks, not new full-dataset training or inference.

The CPU suite includes scope guards for the default Anomaly-ShapeNet original 40
training/evaluation protocol. Run `python -m pytest` for the current test count.

- Thirteen stage aliases plus the preprocessing/evaluation commands are checked
  for import and command-line help availability.
- CPU tests cover positive-definite covariance and finite backward gradients,
  head-only updates, paired-loss gradient direction, null-displacement rejection,
  calibration thresholds, current-vs-archived max-map scoring parity, invalid
  inputs, explicit category aggregation and refusal to use old pooling defaults.
- Saved Real3D-AD and 40-class Anomaly-ShapeNet three-seed aggregation agrees with
  all four reported main metrics at count 32.
- Default scoring matches the native evidence-only spatial map and object maximum;
  altering the independent normal response cannot change it. Explicit fusion
  retains the original summed-score math. Missing scoring-only results cannot
  silently fall back to fusion, and the CLI accepts inputs without `normal_z`.
- Protocol tests check the original 40-category default and rejection of extra
  training categories or incompatible checkpoint metadata.
- A 16,384-point fixture passes through context-aware residual-bank construction,
  one diagnostic chart epoch, and the actual consensus synthesis routine.
- A separate 32-point CPU fixture covers transform/FPS replay, one normal-only
  gradient update, frozen geometry, one paired-head update, normal calibration
  and four-metric evaluation. It is explicitly marked diagnostic, not a result.
- Transform operation order, duplicate input representations, FPS prefix parity,
  Real3D cache manifest naming, label validation and packaged contracts are tested.
- The ASN alignment source is byte-checked against the retained copy;
  its help command imports successfully. Guard tests cover original 40 scope,
  required training metadata, absent-backend failure, and overwrite rejection.
  These do not establish a complete fresh TEASER alignment experiment.
  A fresh robust-center calculation on one real object differs from its saved
  center by up to 2.98e-8; exact replay therefore still uses recorded parameters.
- See [preprocessing](PREPROCESSING.md) for the dataset-wide coordinate and mask audit.
- Source hashes, category partitions, syntax, forbidden artifacts, machine paths
  and common secret patterns are checked by `scripts/check_release.py`.

The local CPU test environment used PyTorch2.6.0, NumPy1.26.4, SciPy1.14.1,
scikit-learn1.7.2 and pytest8.4.2. The local macOS SciPy1.15.3 sparse extension
failed to load; the macOS dependency is pinned to the tested1.14.1 build. This
packaging constraint does not modify the archived Linux experiment environment.
PLY input/output uses plyfile1.1.2 and preserves row order. Open3D0.18 is isolated
to PCD preprocessing because importing it after PyTorch crashed in the local
macOS test environment; this limitation is not masked as a passing integration.

Neither `--help` success nor CPU tests establish full CUDA throughput, complete
dataset preparation, exact historical checkpoint replay, or the availability of
external assets. See REPRODUCIBILITY.md for remaining requirements.
