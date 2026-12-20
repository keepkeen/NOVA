"""Explicit category-subset reporting for the current object-max protocol."""

import math


def summarize(result, classes, *, score_output="scoring"):
    if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
        raise ValueError("provide a nonempty JSON list of unique evaluation categories")
    rows = result["per_class"]
    missing = set(classes) - rows.keys()
    if missing:
        raise ValueError("missing evaluation categories: " + ", ".join(sorted(missing)))
    # Archived evaluations store all object pooling rules. Never use their old
    # top-level macro, whose default object score is the historical spatial_v2.
    arms = set(rows[classes[0]]["object_pooling_arms"])
    if score_output not in ("scoring", "normal", "fusion", "all"):
        raise ValueError("unknown score output")
    if score_output != "all":
        suffix = "__evidence_only" if score_output == "scoring" else "__fusion"
        arms = {
            a
            for a in arms
            if (
                a == "normal" if score_output == "normal" else a.endswith(suffix) or a == suffix[2:]
            )
        }
    if not arms:
        raise ValueError("requested output is absent; no fallback to a different scoring rule")
    scores = {}
    for arm in sorted(arms):
        metrics = {m: [] for m in ("object_auroc", "object_ap", "point_auroc", "point_ap")}
        for name in classes:
            row = rows[name]
            obj = row["object_pooling_arms"][arm]["point_k16_max"]
            point = row["arms"][arm]["point"]
            for level, values in (("object", obj), ("point", point)):
                for metric in ("auroc", "ap"):
                    value = float(values[metric])
                    if not math.isfinite(value):
                        raise ValueError(f"nonfinite {name}/{arm}/{metric}")
                    metrics[level + "_" + metric].append(value)
        scores[arm] = {k: sum(v) / len(v) for k, v in metrics.items()}
    return {
        "evaluation_classes": classes,
        "recorded_classes": result.get("classes"),
        "training_scope_note": "Evaluation subset does not imply subset-only training.",
        "score_output": score_output,
        "object_rule": "point_k16_max",
        "aggregation": "equal-weight category macro",
        "macro": scores,
    }
