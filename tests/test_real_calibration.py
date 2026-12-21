import sys

import pytest
import torch

from nova import real_refine


def test_quantiles_reject_other_model():
    with pytest.raises(ValueError, match="Stage A differs"):
        real_refine.recorded_quantiles({"weights": torch.zeros(2)})


def test_quantiles_require_verified_record(monkeypatch):
    monkeypatch.setattr(real_refine, "QUANTILES_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        real_refine.recorded_quantiles({})


def test_calibration_exclusive(monkeypatch):
    args = ["real_refine", "refine", "--pool", "p", "--initial", "i", "--output", "o"]
    for extra in ([], ["--calibration", "c", "--replay-quantiles"]):
        monkeypatch.setattr(sys, "argv", args + extra)
        with pytest.raises(SystemExit) as exc:
            real_refine.main()
        assert exc.value.code == 2


def test_refine_provenance(monkeypatch):
    kwargs = {}
    monkeypatch.setattr(real_refine, "refine", lambda **options: kwargs.update(options))
    args = ["real_refine", "refine", "--pool", "p", "--initial", "i", "--output", "o"]
    monkeypatch.setattr(sys, "argv", args + ["--calibration", "variants"])
    real_refine.main()
    assert str(kwargs["calibration"]) == "variants" and not kwargs["replay_quantiles"]
    monkeypatch.setattr(sys, "argv", args + ["--replay-quantiles"])
    real_refine.main()
    assert kwargs["calibration"] is None and kwargs["replay_quantiles"]
