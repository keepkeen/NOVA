import json

import pytest
import torch

from nova.protocol import check_checkpoint, classes_for, prepare_stage, require_classes


def test_default_classes_inserted_before_training():
    out = prepare_stage("fit-normal", [], "asn")
    assert out == ["--classes", *classes_for("asn")]
    assert len(classes_for("asn")) == 40


@pytest.mark.parametrize("actual", [[], ["unknown"], ["a", "a"]])
def test_wrong_class_scope_rejected(actual):
    with pytest.raises(ValueError):
        require_classes(actual, classes_for("asn"), "test")


def test_extra_training_category_rejected():
    with pytest.raises(ValueError):
        prepare_stage("fit-normal", ["--classes", *classes_for("asn"), "extra"], "asn")


def test_old_checkpoint_cannot_be_relabelled(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"classes": classes_for("asn") + ["extra"]}, path)
    with pytest.raises(ValueError):
        check_checkpoint(path, classes_for("asn"))


def test_training_cache_scope_checked(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"classes": classes_for("asn") + ["extra"]}))
    with pytest.raises(ValueError):
        prepare_stage("fit-head-asn", ["--cache-root", str(tmp_path)], "asn")


def test_valid_checkpoint_scope(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"classes": classes_for("asn")}, path)
    check_checkpoint(path, classes_for("asn"))


def test_real_head_default_budget_and_seeds():
    out = prepare_stage("fit-head-real", [], "real3d")
    assert out == [
        "--arms",
        "soft_broad",
        "--counts",
        "32",
        "--seeds",
        "20260915",
        "20260916",
        "20260917",
    ]
    out = prepare_stage("fit-head-real", ["--counts", "16", "--seeds", "1"], "real3d")
    assert out.count("--counts") == 1 and out.count("--seeds") == 1
