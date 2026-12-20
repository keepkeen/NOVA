"""Recreate scoring-only tables from the included category metric records."""

import csv
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("object_auroc", "object_ap", "point_auroc", "point_ap")


def write_csv(name, rows):
    with (ROOT / "results" / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_per_category(full):
    """Tables 12/13: fixed Normal-only and three-seed NOVA means."""
    for dataset in ("real3d", "asn"):
        data = json.loads((ROOT / f"results/{dataset}_seed_count_metrics.json").read_text())
        records = full["datasets"][dataset]["32"]
        assert set(records) == {"20260915", "20260916", "20260917"}
        rows = []
        for category in sorted(data["classes"]):
            item = data["per_class"][category]
            point = item["arms"]["normal"]["point"]
            obj = item["object_pooling_arms"]["normal"]["point_k16_max"]
            normal = dict(zip(METRICS, (obj["auroc"], obj["ap"], point["auroc"], point["ap"])))
            row = {"category": category}
            for metric in METRICS:
                row["normal_" + metric] = normal[metric]
                row["nova_" + metric] = statistics.mean(
                    records[s][category][metric] for s in records
                )
            rows.append(row)
        macro = {"category": "Macro"}
        for key in rows[0]:
            if key != "category":
                macro[key] = statistics.mean(r[key] for r in rows)
        rows.append(macro)
        write_csv(f"per_category_{dataset}.csv", rows)


def check_record_metrics(row):
    # Preserve stored values; allow floating-point roundoff at the unit boundary.
    assert all(
        isinstance(row[k], (int, float)) and math.isfinite(row[k]) and -1e-12 <= row[k] <= 1 + 1e-12
        for k in METRICS
    )


def export_training_budget(full):
    data = json.loads((ROOT / "results/training_budget_category_metrics.json").read_text())
    assert data["score_output"] == "scoring" and data["object_rule"] == "point_k16_max"
    grouped = defaultdict(dict)
    for r in data["records"]:
        check_record_metrics(r)
        key = (r["dataset"], r["pairs_per_category"], r["width"], r["epochs"], r["head_seed"])
        assert r["category"] not in grouped[key]
        grouped[key][r["category"]] = r
    expected = {
        (ds, count, width, epoch, seed)
        for ds in ("real3d", "asn")
        for width in (64, 128)
        for count, epochs in ((32, (8, 16, 24, 32)), (64, (8, 12, 16, 32)), (96, (8, 16, 32)))
        for epoch in epochs
        for seed in (20260915, 20260916, 20260917)
    }
    assert set(grouped) == expected and len(grouped) == 132
    per_seed = []
    for key, rows in sorted(grouped.items()):
        ds, count, width, epoch, seed = key
        assert set(rows) == set(data["classes"][ds])
        values = {k: statistics.mean(r[k] for r in rows.values()) for k in METRICS}
        per_seed.append(
            dict(
                dataset=ds,
                pairs_per_category=count,
                width=width,
                epochs=epoch,
                updates_per_category=count * epoch,
                head_seed=seed,
                **values,
            )
        )
        if width == 64 and epoch == 8:
            original = full["datasets"][ds][str(count)][str(seed)]
            for c, r in rows.items():
                for k in METRICS:
                    # Separate evaluation records agree numerically; main32 is exact.
                    tolerance = 1e-12 if count == 32 or k.startswith("object") else 1e-7
                    assert abs(r[k] - original[c][k]) < tolerance
    configs = defaultdict(list)
    for r in per_seed:
        configs[(r["dataset"], r["pairs_per_category"], r["width"], r["epochs"])].append(r)
    rows = []
    for (ds, count, width, epoch), seeds in sorted(configs.items()):
        assert len(seeds) == 3
        r = dict(
            dataset=ds,
            pairs_per_category=count,
            width=width,
            epochs=epoch,
            updates_per_category=count * epoch,
            equal_update_comparison=int(count * epoch == 768),
        )
        for k in METRICS:
            r[k + "_mean"] = statistics.mean(s[k] for s in seeds)
            r[k + "_sd"] = statistics.stdev(s[k] for s in seeds)
        rows.append(r)
    assert len(rows) == 44
    write_csv("training_budget_results.csv", rows)
    write_csv("training_budget_per_seed.csv", per_seed)


def export_alignment(full):
    data = json.loads((ROOT / "results/alignment_category_metrics.json").read_text())
    assert data["score_output"] == "scoring" and data["object_rule"] == "point_k16_max"
    assert data["pairs_per_category"] == 32
    grouped = defaultdict(dict)
    for r in data["records"]:
        check_record_metrics(r)
        key = (r["dataset"], r["condition"], r["residual_replicate"], r["head_seed"])
        assert r["category"] not in grouped[key]
        grouped[key][r["category"]] = r
    expected = {
        (ds, cond, rep, seed)
        for ds in ("real3d", "asn")
        for cond in ("unperturbed", "self", "cross_instance", "repeatability")
        for rep in ((0,) if cond == "unperturbed" else (1, 2, 3))
        for seed in (20260915, 20260916, 20260917)
    }
    assert set(grouped) == expected and len(data["records"]) == 1560
    per_seed = []
    macro = {}
    for (ds, cond, rep, seed), categories in sorted(grouped.items()):
        assert set(categories) == set(data["classes"][ds])
        values = {k: statistics.mean(r[k] for r in categories.values()) for k in METRICS}
        macro[(ds, cond, rep, seed)] = values
        per_seed.append(
            dict(dataset=ds, condition=cond, residual_replicate=rep, head_seed=seed, **values)
        )
        if cond == "unperturbed":
            original = full["datasets"][ds]["32"][str(seed)]
            for c, r in categories.items():
                for k in METRICS:
                    assert abs(r[k] - original[c][k]) < 1e-12
    rows = []
    for ds in ("real3d", "asn"):
        for cond in ("unperturbed", "self", "cross_instance", "repeatability"):
            reps = (0,) if cond == "unperturbed" else (1, 2, 3)
            row = dict(
                dataset=ds, condition=cond, pairs_per_category=32, residual_replicates=len(reps)
            )
            for k in METRICS:
                values = [
                    statistics.mean(macro[(ds, cond, rep, seed)][k] for rep in reps)
                    for seed in (20260915, 20260916, 20260917)
                ]
                baseline = [
                    macro[(ds, "unperturbed", 0, seed)][k]
                    for seed in (20260915, 20260916, 20260917)
                ]
                delta = [a - b for a, b in zip(values, baseline)]
                row[k + "_mean"] = statistics.mean(values)
                row[k + "_sd"] = statistics.stdev(values)
                row[k + "_delta_mean"] = statistics.mean(delta)
                row[k + "_delta_sd"] = statistics.stdev(delta)
            rows.append(row)
    write_csv("alignment_results.csv", rows)
    write_csv("alignment_per_seed.csv", per_seed)
    write_csv("alignment_per_category.csv", data["records"])


def main():
    spec = importlib.util.spec_from_file_location("nova_reporting", ROOT / "src/nova/reporting.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    per_seed, quantities = [], []
    full = json.loads((ROOT / "results/category_metrics.json").read_text())
    assert full["score_output"] == "scoring" and full["object_rule"] == "point_k16_max"
    expected = {"real3d": (0.9128, 0.8959, 0.9599, 0.5218), "asn": (0.9637, 0.9800, 0.9716, 0.7682)}
    for dataset, split, category_count in (("real3d", "real3d", 12), ("asn", "asn_original40", 40)):
        data = json.loads((ROOT / f"results/{dataset}_seed_count_metrics.json").read_text())
        classes = json.loads((ROOT / f"configs/splits/{split}.json").read_text())
        assert len(classes) == len(set(classes)) == category_count
        assert set(data["classes"]) == set(classes)
        if dataset == "asn":
            assert set(data["training_classes"]) == set(classes)
        summary = module.summarize(data, classes, score_output="scoring")
        groups = {}
        counts = full["datasets"][dataset]
        assert set(counts) == {"8", "16", "32", "64", "96"}
        for count_text, seeds in counts.items():
            count = int(count_text)
            for seed_text, category_rows in seeds.items():
                seed = int(seed_text)
                assert set(category_rows) == set(classes)
                values = {
                    metric: statistics.mean(category_rows[c][metric] for c in classes)
                    for metric in METRICS
                }
                row = {
                    "dataset": dataset,
                    "categories": category_count,
                    "pairs_per_category": count,
                    "head_seed": seed,
                    **values,
                }
                per_seed.append(row)
                groups.setdefault(count, []).append(row)
        # Independently check all overlapping records in the frozen code package.
        for arm, values in summary["macro"].items():
            match = re.search(r"__count(\d+)__.*__seed(\d+)__evidence_only$", arm)
            assert match is not None, arm
            count, seed = map(int, match.groups())
            existing = next(r for r in groups[count] if r["head_seed"] == seed)
            for metric in METRICS:
                assert abs(existing[metric] - values[metric]) < 1e-12
        for count, rows in sorted(groups.items()):
            assert {r["head_seed"] for r in rows} == {20260915, 20260916, 20260917}
            assert len(rows) == 3
            row = {
                "dataset": dataset,
                "categories": category_count,
                "pairs_per_category": count,
                "head_seeds": len(rows),
            }
            for metric in METRICS:
                values = [r[metric] for r in rows]
                assert all(math.isfinite(v) for v in values)
                row[metric + "_mean"] = statistics.mean(values)
                row[metric + "_sd"] = statistics.stdev(values)
            if count == 32:
                for metric, value in zip(METRICS, expected[dataset]):
                    assert abs(row[metric + "_mean"] - value) < 0.00005
            quantities.append(row)
    main_rows = [r for r in quantities if r["pairs_per_category"] == 32]
    assert len(main_rows) == 2
    write_csv("main_results.csv", main_rows)
    write_csv("quantity_results.csv", quantities)
    write_csv(
        "per_seed_results.csv",
        sorted(per_seed, key=lambda r: (r["dataset"], r["pairs_per_category"], r["head_seed"])),
    )
    export_per_category(full)
    export_training_budget(full)
    export_alignment(full)
    print(
        f"PASS: {len(main_rows)} main rows, {len(quantities)} count rows, "
        f"{len(per_seed)} seed rows; 52 category means; "
        "132 duration/width endpoints; 1560 alignment category rows."
    )


if __name__ == "__main__":
    main()
