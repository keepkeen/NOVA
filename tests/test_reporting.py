import pytest

from nova.reporting import summarize


def sample():
    def row(value):
        return {
            "arms": {"fusion": {"point": {"auroc": value, "ap": value}}},
            "object_pooling_arms": {
                "fusion": {
                    "point_k16_max": {"auroc": value, "ap": value},
                    "spatial_v2": {"auroc": 0.0, "ap": 0.0},
                }
            },
        }

    return {"per_class": {"a": row(0.6), "b": row(0.8)}, "classes": ["a", "b", "c"]}


def test_category_macro_not_legacy_default():
    result = summarize(sample(), ["a", "b"], score_output="fusion")
    assert result["macro"]["fusion"]["object_auroc"] == pytest.approx(0.7)
    assert result["recorded_classes"] == ["a", "b", "c"]
    assert result["evaluation_classes"] == ["a", "b"]


@pytest.mark.parametrize("classes", [[], ["a", "a"], ["unknown"]])
def test_scope_fails_closed(classes):
    with pytest.raises(ValueError):
        summarize(sample(), classes)


def test_missing_current_rule_never_falls_back():
    result = sample()
    del result["per_class"]["a"]["object_pooling_arms"]["fusion"]["point_k16_max"]
    with pytest.raises(KeyError):
        summarize(result, ["a"], score_output="fusion")


def test_default_cannot_silently_select_fusion():
    with pytest.raises(ValueError):
        summarize(sample(), ["a", "b"])


def test_default_filters_archived_arms():
    data = sample()
    for row in data["per_class"].values():
        row["arms"]["head__evidence_only"] = row["arms"]["fusion"]
        row["object_pooling_arms"]["head__evidence_only"] = row["object_pooling_arms"]["fusion"]
    result = summarize(data, ["a", "b"])
    assert set(result["macro"]) == {"head__evidence_only"}
