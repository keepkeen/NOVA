# Reproducibility status and remaining assets

## Benchmark checks

We used recorded transforms and point indices. Each row uses 32 synthetic
pairs per category. We average over categories within each head seed, then
over the three seeds. The first replay for each dataset trains both the normal
model and scoring heads from scratch on an A100.

| Dataset | Run | Object AUROC | Object AP | Point AUROC | Point AP |
|---|---|---:|---:|---:|---:|
| Anomaly-ShapeNet (40) | Paper | 0.9637 | 0.9800 | 0.9716 | 0.7682 |
| Anomaly-ShapeNet (40) | Replay | 0.9637 | 0.9800 | 0.9716 | 0.7682 |
| Real3D-AD (12) | Paper | 0.9128 | 0.8959 | 0.9599 | 0.5218 |
| Real3D-AD (12) | Regenerated calibration | 0.9081 | 0.8941 | 0.9587 | 0.5076 |
| Real3D-AD (12) | Regenerated calibration, archived synthetic pairs | 0.9081 | 0.8941 | 0.9587 | 0.5076 |
| Real3D-AD (12) | Recorded calibration, A100 refinement | 0.9136 | 0.8974 | 0.9584 | 0.5203 |
| Real3D-AD (12) | Original normal weights, retrained heads | 0.9127 | 0.8959 | 0.9599 | 0.5218 |

On Anomaly-ShapeNet all 480 category, seed and metric comparisons agreed within
floating-point precision.

### Real3D-AD calibration and numerical differences

The Stage A model matched the original weights exactly. The original calibration
point sets were available for only one category, so the first replay sampled
normal clouds uniformly. This changed the 90th and 99th percentiles of normal
tail energy from (0.8591, 3.3698) to (3.3598, 9.9038). Both percentiles enter
the refinement loss before the first Stage B update.

* Restoring only these two recorded quantiles on the A100 increased point AP
  from 50.7587% to 52.0270%. Point AUROC fell from 95.8738% to 95.8408%.
* In a separate control, replacing only the generated pairs with the archived
  pairs changed point AP by +0.0016 percentage points.
* Repeating Stage B on an RTX 4090 (PyTorch 2.6.0, CUDA 12.6) with the same
  recorded quantiles reproduced all eight original epoch losses and the exact
  model-state digest. The A100 run (PyTorch 2.6.0, CUDA 11.8) differed by up to
  0.000297 per parameter. Hardware and software changed together.

The last row uses the archived normal checkpoint, verified identical in model
parameters to the 4090 retraining. We rebuilt synthetic pairs and features,
trained three new heads, and evaluated all 1,206 test objects on the A100.
Point AP reached 52.1771% versus 52.1802% in the paper. The head weights and
individual category results still differ slightly. Replaying recorded statistics
does not reconstruct the missing normal calibration inputs.

We separately verified coordinate and label replay in the locked Python 3.11 environment.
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
| Aligned coordinates, frozen FPS sidecars, reference banks | rebuilt from official data by the replay workflow |
| Application of saved pose/normalization | verified on all 208 training and 2,518 test clouds with recorded transforms |
| Full transform/FPS/checksum replay manifests | [replay-v1](https://github.com/keepkeen/NOVA/releases/tag/replay-v1) |
| ASN registration estimator | archived source recovered and included; guarded 40-class entry |
| Historical registration environment / full pose equality | not yet independently verified |
| Normal and head checkpoints | not bundled |
| Context-aware bank and compatible chart trainer | recovered; bank→chart→synthesis CPU smoke passes |
| Residual chart / boundary pretrained assets | unnecessary for the 32-pair workflow |
| Fresh normal-model initialization | architecture JSON included, no old learned weights required |
| Current prepared-query evaluator | included; shared point map/object maximum |
| Historical Real3D scan-generation ancestry | 1,536 training rows reconstructed with frozen indices and jitter states; regenerated variants or recorded quantiles |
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
