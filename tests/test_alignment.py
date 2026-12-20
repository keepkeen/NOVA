import ast
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from nova import alignment
from nova.protocol import classes_for, prepare_stage


def raw_root(tmp_path, classes):
    root = tmp_path / "raw"
    for cls in classes:
        for split in ("train", "test"):
            folder = root / cls / split
            folder.mkdir(parents=True)
            (folder / "sample.pcd").touch()
    return root


def test_archived_alignment_is_byte_preserved():
    path = Path(__file__).parents[1] / "src/entries/run_align_norm_only_train_test_v2_20260707.py"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "20759292f229bbb3998938f1f725c3d3d5f213148479a4139d688e51e3081dbf"
    )
    ast.parse(path.read_text())


def test_alignment_defaults_to_original40_all_and_ply(tmp_path, monkeypatch):
    root = raw_root(tmp_path, classes_for("asn"))
    monkeypatch.setattr(alignment, "check_backend", lambda: None)
    argv = prepare_stage(
        "align-asn", ["--root", str(root), "--out", str(tmp_path / "aligned")], "asn"
    )
    start = argv.index("--classes") + 1
    assert argv[start : start + 40] == classes_for("asn")
    assert argv[-3:] == ["--mode", "all", "--save-ply"]


@pytest.mark.parametrize(
    "args",
    [
        ["--classes", "wrong"],
        ["--classes", "a", "--classes", "b"],
        ["--align-backend", "ransac"],
        ["--overwrite-val"],
    ],
)
def test_alignment_protocol_change_or_overwrite_rejected(tmp_path, args):
    with pytest.raises(ValueError):
        prepare_stage(
            "align-asn",
            ["--root", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), *args],
            "asn",
        )


def test_alignment_missing_class_is_not_silently_skipped(tmp_path):
    root = raw_root(tmp_path, ["ashtray0"])
    with pytest.raises(FileNotFoundError):
        prepare_stage("align-asn", ["--root", str(root), "--out", str(tmp_path / "out")], "asn")


def test_missing_teaser_fails_closed(monkeypatch):
    monkeypatch.setitem(sys.modules, "teaserpp_python", None)
    with pytest.raises(RuntimeError, match="silently"):
        alignment.check_backend()


def test_alignment_existing_output_rejected(tmp_path):
    root = raw_root(tmp_path, ["ashtray0"])
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        alignment.prepare_alignment(["--root", str(root), "--out", str(out)], ["ashtray0"])


def test_test_mode_requires_training_metadata(tmp_path):
    root = raw_root(tmp_path, ["ashtray0"])
    with pytest.raises(FileNotFoundError, match="metadata"):
        alignment.prepare_alignment(
            ["--root", str(root), "--out", str(tmp_path / "out"), "--mode", "test"], ["ashtray0"]
        )
