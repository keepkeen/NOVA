# Reproducibility status and remaining assets

## Benchmark checks

We trained the normal model and scoring heads from scratch on an A100 using
recorded transforms and point indices. Each row averages the same 32-pair setting
over three head seeds. We first average over categories within each seed.

| Dataset | Run | Object AUROC | Object AP | Point AUROC | Point AP |
|---|---|---:|---:|---:|---:|
| Anomaly-ShapeNet (40) | Paper | 0.9637 | 0.9800 | 0.9716 | 0.7682 |
| Anomaly-ShapeNet (40) | Replay | 0.9637 | 0.9800 | 0.9716 | 0.7682 |
| Real3D-AD (12) | Paper | 0.9128 | 0.8959 | 0.9599 | 0.5218 |
| Real3D-AD (12) | Replay | 0.9081 | 0.8941 | 0.9587 | 0.5076 |

On Anomaly-ShapeNet all 480 category, seed and metric comparisons agreed within
floating-point precision. Real3D-AD used regenerated calibration variants because
the original calibration inputs were incomplete. Its synthetic displacements
also showed small numerical differences. The contribution of each change to the
1.42 percentage point gap in point AP remains under investigation.

These checks used the original training software environment. We separately
verified coordinate and label replay in the locked Python 3.11 environment.
See [the workflow](REPLAY.md) for commands and required assets.

## Availability

| Item | Status |
|---|---|
| NOVA implementation and CLI stages | included |
| Public score-map and object-max implementation | included; parity tests |
| Evidence losses and normal covariance implementation | included |
| Category lists and seed/count contracts | included |
| Real3D-AD category metric records | included |
| Anomaly-ShapeNet original 40 training/evaluation results | included as saved per-category records |
| Official datasets | obtain separately under original terms |
| Aligned coordinates, frozen FPS sidecars, reference banks | required, not bundled |
| Application of saved pose/normalization | verified on all 208 training and 2,518 test clouds with recorded transforms |
| Full transform/FPS/checksum replay manifests | verified locally, separate bundles pending release |
| ASN registration estimator | archived source recovered and included; guarded 40-class entry |
| Historical registration environment / full pose equality | not yet independently verified |
| Normal and head checkpoints | not bundled |
| Context-aware bank and compatible chart trainer | recovered; bank→chart→synthesis CPU smoke passes |
| Residual chart / boundary pretrained assets | not bundled |
| Fresh normal-model initialization | architecture JSON included, no old learned weights required |
| Current prepared-query evaluator | included; shared point map/object maximum |
| Historical Real3D scan-generation ancestry | 1,536 training rows reconstructed with frozen indices and jitter states; fresh calibration variants |
| ASN alignment invocation | portable equivalent included; original server paths removed |
| GPU replay with recorded inputs | ASN40 matched on the original software stack; full clean-install verification pending |
| Complete external-detector reproductions | outside this snapshot |

### Why the source names remain recognizable

The dependency-closed source was taken from the archived implementation associated
with the seed/count study. Most files are unchanged. Relocation edits are recorded
in `SOURCE_MANIFEST.json`; mathematical kernels are not rewritten to make the
repository look cleaner. Public aliases provide navigation without silently
changing checkpoint formats or scientific defaults.

### Prepared-data contracts

- A normal pool contains a collection manifest, ordered category names, reference
  coordinates and neighbor indices, and normal scan variants. Exclude a clean
  query's own reference in training/calibration as required by the source.
- The synthesis panel retains exact point-index correspondence between clean and
  deformed inputs. Do not resample one independently of the other.
- Evidence memmaps carry explicit class/carrier/sample indices, feature sums and
  squares, pointwise displacement weights and a completed manifest. Feature
  normalization uses clean/scan roles, not official test points.
- Test evaluation requires aligned data plus the authoritative frozen FPS mapping
  to official point labels. A freshly sampled or reordered point set is not an
  interchangeable input to an old checkpoint's recorded metrics.

Do not fill absent artifacts with dummy checkpoints or random model weights and
claim the resulting run reproduces the manuscript. Publish assets only after
checking their licenses, metadata, checksums and public download access.
See [PREPROCESSING.md](PREPROCESSING.md) for exact saved-transform replay instead
of replacing missing registration with a new algorithm.
For fresh ASN registration see [ASN_ALIGNMENT.md](ASN_ALIGNMENT.md). Original
saved transform/FPS assets remain required for strict archived-coordinate replay.
Real3D training replay preserves the symmetric clipping bound in the original
per-sample records. Use the recorded coordinate hashes to verify row order.

### Reporting limits

The included results reproduce category aggregation from saved metrics, not a
fresh replay of raw per-point AP. The default Anomaly-ShapeNet protocol uses the
same original 40 categories throughout training and evaluation. Included results
are reaggregated saved evaluations, not a fresh run of the release. Evidence seeds do not estimate normal-training or
synthesis-pool uncertainty. Full-framework comparisons are not isolated tests of
one loss, freezing, synthesis quality, or feature access.
