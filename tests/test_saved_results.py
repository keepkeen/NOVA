import json
from pathlib import Path

import pytest

from nova.reporting import summarize

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "dataset,split,count,expected",
    [
        (
            "real3d",
            "real3d",
            32,
            (0.9127692940804052, 0.8959348355568956, 0.9598867408346168, 0.5218015890939971),
        ),
        ("asn", "asn_original40", 32, (0.9637, 0.9800, 0.9716, 0.7682)),
    ],
)
def test_current_main_category_aggregation(dataset, split, count, expected):
    r = json.loads((ROOT / f"results/{dataset}_seed_count_metrics.json").read_text())
    classes = json.loads((ROOT / f"configs/splits/{split}.json").read_text())
    out = summarize(r, classes)
    seeds = [
        v
        for k, v in out["macro"].items()
        if f"__count{count}__" in k and k.endswith("__evidence_only")
    ]
    assert len(seeds) == 3
    for metric, value in zip(("object_auroc", "object_ap", "point_auroc", "point_ap"), expected):
        assert sum(v[metric] for v in seeds) / 3 == pytest.approx(
            value, abs=5e-5 if dataset == "asn" else 1e-12
        )


def test_anomaly_shapenet_default_uses_same40_for_training_and_evaluation():
    config = json.loads((ROOT / "configs/asn.json").read_text())
    assert config["training_categories_file"] == config["evaluation_categories_file"]
    classes = json.loads((ROOT / config["training_categories_file"]).read_text())
    assert len(classes) == len(set(classes)) == 40
    result = json.loads((ROOT / "results/asn_seed_count_metrics.json").read_text())
    assert set(result["classes"]) == set(result["training_classes"]) == set(classes)
    assert config["pairs_per_category"] == 32 and config["score_output"] == "scoring"


def test_real_main_budget_matches_asn():
    config = json.loads((ROOT / "configs/real3d.json").read_text())
    assert config["pairs_per_category"] == 32 and config["score_output"] == "scoring"
