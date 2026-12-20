# Numerical records

All NOVA results use the calibrated scoring-head response, two rounds of K16
averaging followed by softplus, and the maximum point score for object detection.
Real3D-AD has 12 categories; Anomaly-ShapeNet uses the same original 40 categories
for training and evaluation. Seeds are 20260915,20260916,20260917 and vary the
scoring head, with the normal model and synthesis pool fixed.

| Paper result | Summary CSV | Detailed records |
|---|---|---|
| Main setting, 32 pairs | main_results.csv | category_metrics.json |
| Quantity study, 8/16/32/64/96 pairs | quantity_results.csv | per_seed_results.csv; category_metrics.json |
| Tables 9/10, training duration and MLP width | training_budget_results.csv | training_budget_per_seed.csv; training_budget_category_metrics.json |
| Table 11, test-time alignment sensitivity | alignment_results.csv | alignment_per_seed.csv; alignment_per_category.csv; alignment_category_metrics.json |
| Table 12, Real3D-AD categories | per_category_real3d.csv | category_metrics.json; results/real3d_seed_count_metrics.json |
| Table 13, Anomaly-ShapeNet categories | per_category_asn.csv | category_metrics.json; results/asn_seed_count_metrics.json |



## Aggregation

AUROC and AP use the 0–1 scale. Average categories equally within each seed;
then calculate the mean and sample standard deviation (`ddof=1`) across seeds.
Table 12/13 exports contain each category's three-seed NOVA mean and the fixed
Normal-only result. Their `Macro` rows match the main-setting averages.

The duration/width study contains 44 configurations and 132 seed-specific
evaluations: 32/64/96 pairs, hidden widths 64/128, and epochs 8/16/32, plus epoch 24
for 32 pairs and epoch 12 for 64 pairs. The equal-update settings each use 768
updates per category. Category records retain all 3432 category/endpoint rows.
The fixed-width eight-epoch quantity records and the duration study are retained
as separate evaluations and are checked for numerical agreement.

Alignment records use the current 32-pair main models and cover 1206/1312 test
objects. The conditions are `unperturbed`, `self`, `cross_instance` and
`repeatability`. Each perturbed condition has three residual replicates. Average
categories and residual replicates within each head seed before summarizing
across seeds. `*_delta_mean` and `*_delta_sd` describe paired absolute changes
from the unperturbed condition. Table 11 uses absolute means in the unperturbed
rows and these changes in the other rows. All 1560 category/condition/seed rows
are included. The experiment perturbs test inputs with synthesis and models fixed.

## Recreate the tables

From the repository root:

```bash
python results/reaggregate.py
```

The standard-library script reads saved category metrics, checks identities and
overlapping main results, and writes ten CSVs. Source-record hashes accompany
the duration and alignment JSONs. Training and inference inputs are described in
`docs/REPRODUCIBILITY.md`.
