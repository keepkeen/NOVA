# Protocols, not interchangeable defaults

| Setting | Real3D-AD | Anomaly-ShapeNet |
|---|---|---|
| Shared normal/head training categories | 12 | original 40 |
| Main evaluation categories | same 12 | same original 40 |
| Main pseudo-anomalies per category | 32 | 32 |
| Point resolution | 16,384 | 16,384 |
| Evidence head | two hidden layers, width64, SiLU | same |
| Evidence optimization | AdamW, lr3e-4, wd1e-4, clip1, 8 epochs | same |
| Evidence seeds | 20260915, 20260916, 20260917 | same |
| Normal checkpoint / synthesis pool across seeds | fixed | fixed |
| Point map | two rounds of K16 mean on the calibrated scoring response, then softplus | same |
| Object score | maximum of that point map | same |

Saved strict40 Anomaly-ShapeNet results are included. They are distinct from a
fresh end-to-end rerun of this packaged source, which has not been performed.

The Real3D-AD normal checkpoint includes normal-only refinement after initial
normal likelihood fitting. The archived main endpoint has768 initial updates and
1536 additional normal-only updates. Anomaly-ShapeNet normal fitting uses8×192
updates. These are different stage contracts, not one universal8-epoch pipeline.
Architecture scale uses recorded `baseline_sigma=0.0062600793316960335`.
The original upstream estimation population for that scale is not fully recovered.

## Learning and scoring

Normal fitting uses no synthetic anomalies. All normal-model parameters remain
frozen when the evidence head is trained on cached features. The paired objective
in `paired_anomaly_evidence_loss` uses anomaly/clean/scan role order, positive
displacement weights, softplus of the negative score difference, and squared
clean/scan anchors. A zero-displacement event is rejected, not silently trained.

The frozen normal model continues to supply geometric features and matching
statistics; it is not removed when the direct score sum is removed. The evidence tail is
`relu((a-q99)/max(q99-q95,eps))`, using normal-only category calibration. This is
not an anomaly probability. Calibration never uses official anomalous test labels.

`nova.scoring.score_responses` is the current scoring contract. Historical
`entries` evaluators preserve alternative object-pooling results including
`spatial_v2`; their top-level `macro` can refer to that old rule. The supported
summary command defaults to `__evidence_only`, **explicitly reads `point_k16_max`**
and will fail if absent. Normal-only and old summed-score outputs remain explicit
ablations through `--score-output normal` / `fusion`; `all` is available for summaries.
Do not relabel an old `spatial_v2` macro as the current result.

An all-zero evidence-tail field contributes a constant `log(2)` after softplus.
This is the recorded main rule, not the optional zero-anchored scoring variant.
Object AP/AUROC depend on ranking; visual per-object min–max colors cannot measure
false-positive rate. A threshold must come from an explicit normal-data protocol.

### Thresholds and qualitative displays

Changing the score output requires recalculating its threshold from the declared
normal calibration population; an old fusion threshold cannot be reused for
scoring-only. Keep training clean/scan score calibration distinct from a later
display/FPR threshold. Own-reference exclusion must follow the relevant feature
contract. Never choose a threshold using test labels.

If normal-data q50 and q99 both equal the softplus floor, min-max display scaling
is degenerate, and thresholding at q99 counts any positive spatial tail support.
Do not hide this by dividing by an arbitrary epsilon or claim that q99 guarantees
1% test FPR. Check normal-data coverage and report the calibration protocol;
per-object relative colors remain localization illustrations, not binary masks.
The score API returns continuous maps and does not choose or repair thresholds.

## Category and seed aggregation

All category metrics are averaged equally, not weighted by objects or points.
Compute each seed's category macro first, then mean and sample SD (`ddof=1`)
across the three evidence seeds. Restrict every Anomaly-ShapeNet training stage
to the supplied original40-category list, including normal fitting, synthesis,
feature normalization and calibration; do not merely change the evaluation list.
Model checkpoints and official test data are never selected by
which seed, pooling rule, or visualization favors NOVA.
