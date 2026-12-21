# Recorded-input replay

This procedure uses the official PCD and GT trees and separate numerical
replay bundles. The bundles contain transforms, array hashes and sampling
indices. The Real3D training bundle also records query order and generator states
for replaying scan jitter. Obtain the datasets separately. The bundles are
currently under release review and are not included in a source checkout.

Use a new directory for each run. Start in the repository root after installing
the project and its data dependencies. The original GPU scan builder uses
PyTorch Geometric and a compatible CUDA FPS backend. A different implementation
can produce a different tie order. The native training run used PyTorch 2.6.0
with CUDA 11.8, torch-cluster 1.6.3, NumPy 2.4.0 and Open3D 0.19.0. The locked
Python 3.11 environment was tested separately for pose replay. The archived
transforms bypass registration estimation and do not require TEASER++.

## Anomaly-ShapeNet

Set `ASN` to the original 40-category `pcd` directory. Each category contains
`train`, `test` and `GT`. The commands below use a common normal model and
synthesis panel across seeds. Allow at least 116 GiB free before feature caching.

```bash
set -eu
python -m nova.replay --dataset asn --data-root "$ASN" --bundle asn-replay-v1.zip --output data_asn
python -m nova run prepare -- --aligned-root data_asn/aligned --fps-root data_asn/fps --output-root pool_asn --query-workers 4
python -m nova run fit-normal -- --pool-root pool_asn --model-config src/nova/resources/normal_model.json --output-root normal_asn --epochs 8 --updates-per-epoch 192 --seed 20260820
python -m nova run residual-bank -- --pool-root pool_asn --output-root bank_asn
python -m nova run synthesize -- --main-only --pool-root pool_asn --bank-root bank_asn --output-root panel_asn
python -m nova run cache-asn -- --pool-root pool_asn --panel-root panel_asn --base-checkpoint normal_asn/final.pt --output-root cache_asn
for s in 20260915 20260916 20260917; do
  python -m nova run fit-head-asn -- --cache-root cache_asn --seed "$s" --output "head_$s.pt"
  python -m nova evaluate --dataset asn --processed-root data_asn --pool-root pool_asn --base-checkpoint normal_asn/final.pt --head-checkpoint "head_$s.pt" --recipe soft_broad__rich__count32__scan --output "asn_$s.json"
done
```

The original 40-category run with these inputs obtained mean object AUROC/AP
of 0.9637/0.9800 and point AUROC/AP of 0.9716/0.7682. Recompute macro means
across categories for each seed, then average across seeds. The public workflow
is being verified against this result.

## Real3D-AD

Set `REAL` to the directory with the 12 categories, each with `train`, `test`
and `gt`. The following workflow regenerates 32 held-out normal variants per
category, eight per dense training reference, using a fixed seed. Their source
objects are shared with training. Original historical calibration row identities
are incomplete. Treat this as a new calibration run when comparing to the paper.

```bash
set -eu
python -m nova.replay --dataset real3d --data-root "$REAL" --bundle real3d-replay-v1.zip --output data_real
python -m nova.real_normal prepare --processed data_real --bundle real3d-normal-sampling-v1.zip --output pool_real
python -m nova.real_normal fit --pool pool_real --output initial_real
python -m nova.real_refine variants --processed data_real --pool pool_real --output variants_real
python -m nova.real_refine refine --pool pool_real --initial initial_real/epoch4.pt --calibration variants_real --output normal_real
python -m nova run --dataset real3d residual-bank -- --pool-root pool_real --output-root bank_real
python -m nova run --dataset real3d synthesize -- --main-only --pool-root pool_real --bank-root bank_real --output-root panel_real
python -m nova run --dataset real3d cache-real -- --explicit-loo --arms soft_broad --pool-root pool_real --panel-root panel_real --base-checkpoint normal_real/final.pt --output-root cache_real
python -m nova run --dataset real3d fit-head-real -- --cache-root cache_real --output heads_real.pt
for s in 20260915 20260916 20260917; do
  python -m nova evaluate --dataset real3d --processed-root data_real --pool-root pool_real --base-checkpoint normal_real/final.pt --head-checkpoint heads_real.pt --recipe "soft_broad__rich_explicit_loo_nodisp__count32__scan__seed$s" --output "real_$s.json"
done
```
