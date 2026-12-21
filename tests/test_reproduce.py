import hashlib
import io
import json
import sys

import pytest

from nova import reproduce as runner


def test_offline_and_download_hash(tmp_path, monkeypatch):
    body = b"test"
    digest = hashlib.sha256(body).hexdigest()
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(body)

    monkeypatch.setattr(runner.urllib.request, "urlopen", fetch)
    runner.download(tmp_path, "file.zip", digest)
    runner.download(tmp_path, "file.zip", digest)
    assert calls == [runner.RELEASE + "/file.zip"]
    with pytest.raises(ValueError, match="checksum"):
        runner.download(tmp_path, "file.zip", "bad")
    with pytest.raises(ValueError, match="checksum"):
        runner.download(tmp_path, "other.zip", "bad")
    assert not (tmp_path / "other.zip").exists()
    assert (tmp_path / "file.zip").read_bytes() == body


@pytest.mark.parametrize(
    "dataset,mode", [("asn", None), ("real3d", "recorded"), ("real3d", "regenerated")]
)
def test_workflow(dataset, mode, tmp_path):
    plan = dict(runner.commands(dataset, tmp_path, tmp_path, tmp_path, mode))
    assert ("variants" in plan) == (mode == "regenerated")
    assert ("--replay-quantiles" in plan["normal"]) == (mode == "recorded")
    assert "--main-only" in plan["panel"]
    assert ("--explicit-loo" in plan["cache"]) == (dataset == "real3d")
    for seed in runner.SEEDS:
        cmd = plan[f"test_{seed}"]
        assert cmd[cmd.index("--recipe") + 1] == runner.recipe(dataset, seed)
        assert cmd[cmd.index("--score-output") + 1] == "scoring"
        if dataset == "asn":
            assert str(seed) in plan[f"head_{seed}"]


def test_pause_resume_and_protocol_guard(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(runner, "fetch", lambda *_: None)
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, check: calls.append(cmd))
    args = [
        "nova.reproduce",
        "--dataset",
        "real3d",
        "--data-root",
        str(tmp_path),
        "--output",
        str(tmp_path / "run"),
        "--calibration",
        "recorded",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--dry-run"])
    runner.main()
    assert not (tmp_path / "run").exists()
    monkeypatch.setattr(sys, "argv", args + ["--stop-after", "initial"])
    runner.main()
    assert len(calls) == 3
    monkeypatch.setattr(sys, "argv", args + ["--stop-after", "normal", "--resume"])
    runner.main()
    assert len(calls) == 4 and "--replay-quantiles" in calls[-1]
    monkeypatch.setattr(sys, "argv", args[:-1] + ["regenerated", "--resume"])
    with pytest.raises(SystemExit):
        runner.main()
    (tmp_path / "run" / "bank.started").write_text("1")
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    with pytest.raises(SystemExit):
        runner.main()
    assert len(calls) == 4


def test_summary_recomputes_macro(tmp_path):
    classes = runner.classes_for("asn")
    for seed in runner.SEEDS:
        per_class = {
            c: dict(
                point=dict(auroc=0.8, ap=0.5),
                object=dict(auroc=1, ap=1.0000000000000002),
                objects=32 + i % 2 + int(i < 12),
            )
            for i, c in enumerate(classes)
        }
        per_class[classes[0]]["point"]["ap"] = 0.9
        result = dict(
            status="COMPLETE",
            dataset="asn",
            recipe=runner.recipe("asn", seed),
            num_points=16384,
            score_output="scoring",
            object_rule="point_k16_max",
            point_rule="k16_twohop_mean_z",
            per_class=per_class,
            checkpoint_sha256={"normal": "shared"},
            macro=dict(point_auroc=0.8, point_ap=0.51, object_auroc=1, object_ap=1),
        )
        path = tmp_path / f"metrics_{seed}.json"
        path.write_text(json.dumps(result))
    assert runner.summarize("asn", tmp_path)["macro"]["point_ap"] == pytest.approx(0.51)
    result["macro"]["point_ap"] = 0.8
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Inconsistent"):
        runner.summarize("asn", tmp_path)
