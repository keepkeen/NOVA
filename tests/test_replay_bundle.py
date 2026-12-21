import hashlib
import json
import zipfile

import numpy as np
import pytest

from nova import replay
from nova.preprocess import index_digest, xyz_digest, mask_digest


def test_replay_keeps_data_and_assets_separate(tmp_path, monkeypatch):
    bundle = tmp_path / "demo.zip"
    data = tmp_path / "raw"
    index = np.arange(16384, dtype="<u4")[::-1].copy()
    xyz = np.random.default_rng(8).normal(size=(16384, 3)).astype(np.float32)
    rows = []
    pose = dict(center0=[0] * 3, align_T=np.eye(4).tolist(), norm_center=[0] * 3, norm_scale=1)
    for i in range(5):
        split = "train" if i < 4 else "test"
        folder = data / "a" / split
        folder.mkdir(exist_ok=True, parents=True)
        (folder / f"{i}.pcd").touch()
        rows.append(
            dict(
                stem=str(i),
                class_name="a",
                split=split,
                pose=pose,
                source_xyz_sha256=xyz_digest(xyz),
                processed_xyz_sha256=xyz_digest(xyz),
                point_mask_sha256=mask_digest(np.zeros(len(index))),
                fps_sha256=index_digest(index),
                gt_subset=False,
            )
        )
    with zipfile.ZipFile(bundle, "w") as z:
        z.writestr("records.json", json.dumps(dict(version=1, dataset="asn", samples=rows)))
        for i in range(5):
            z.writestr(f"fps/{i}.bin", index.tobytes())
    monkeypatch.setattr(replay, "classes_for", lambda ds: ["a"])
    monkeypatch.setitem(replay.BUNDLES, "asn", (hashlib.sha256(bundle.read_bytes()).hexdigest(), 1))
    monkeypatch.setattr("nova.preprocess.load_xyz", lambda _: xyz)
    replay.replay("asn", data, bundle, tmp_path / "out")
    np.testing.assert_array_equal(
        np.load(tmp_path / "out/fps/a/train/0_aligned.fps_16384.npy"), index
    )
    assert len(list(data.rglob("*.*"))) == 5
    (data / "a/test/4.pcd").unlink()
    with pytest.raises(ValueError, match="file list"):
        replay.replay("asn", data, bundle, tmp_path / "bad")
    with pytest.raises(ValueError, match="bundle"):
        replay.replay("real3d", data, bundle, tmp_path / "bad")
