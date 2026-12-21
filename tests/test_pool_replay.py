import numpy as np
import pytest

from entries.prepare_residual_pool import _reference_cross
from nova.protocol import class_streams, classes_for


def test_reference_cross_has_query_reference_point_neighbor_axes():
    xyz = np.random.default_rng(2).normal(size=(4, 23, 3)).astype(np.float32)
    result = _reference_cross(xyz, 1)
    assert result.dtype == np.uint16
    distances = np.linalg.norm(xyz[:, None, :, None] - xyz[None, :, None, :], axis=-1)
    np.testing.assert_array_equal(result, distances.argsort(axis=-1)[..., :4])


def test_preserve_asn_scan_streams_by_name():
    classes = classes_for("asn")[::-1]
    ids = class_streams(classes, 0, "asn_aligned_v2_frozen")
    assert len(set(ids)) == len(classes) == 40
    assert ids[classes.index("cap0")] == 14
    assert ids[classes.index("cup0")] == 21
    assert ids[classes.index("vase9")] == 51
    with pytest.raises(ValueError):
        class_streams(classes, 1, "asn_aligned_v2_frozen")
    assert class_streams(["cap0"], 14, "asn_aligned_v2_frozen") == [14]
    assert class_streams(classes, 0, "computed_diagnostic") == list(range(40))


def test_real_frame_replays_reference_order_and_rejects_drift(tmp_path):
    import json
    from core.detection.flow_canonical_offset_repair import build_reference_patch_frame
    from nova.evaluation import _real_frame
    from nova.preprocess import index_digest, run, xyz_digest

    ids, rows, raw = [], [], []
    rng = np.random.default_rng(3)
    pose = dict(center0=[0] * 3, align_T=np.eye(4).tolist(), norm_center=[0] * 3, norm_scale=1)
    (tmp_path / "pose.json").write_text(json.dumps(pose))
    idx = np.arange(20)[::-1].copy()
    np.save(tmp_path / "index.npy", idx)
    for stem in ["128", "287", "446", "60"]:
        x = rng.normal(size=(20, 3)).astype(np.float32)
        raw.append(x[idx])
        np.save(tmp_path / f"{stem}.npy", x)
        ids.append(stem + "_aligned")
        rows.append(
            dict(
                class_name="a",
                stem=stem,
                split="train",
                object_label=0,
                source=stem + ".npy",
                transform="pose.json",
                fps_indices="index.npy",
                source_xyz_sha256=xyz_digest(x),
                processed_xyz_sha256=xyz_digest(x),
                fps_sha256=index_digest(idx),
            )
        )
    src = tmp_path / "manifest.json"
    src.write_text(json.dumps(dict(reference_ids=ids, samples=rows[::-1])))
    out = tmp_path / "processed"
    run(src, tmp_path, out, ["a"], num_points=20)
    center = np.mean(np.stack([x.mean(0) for x in raw]), axis=0)
    frame = build_reference_patch_frame(center, np.stack(raw), reference_object_center=center)
    refs = np.stack([frame.transform_points(x) for x in raw])
    restored = _real_frame(out, tmp_path, "a", rows[::-1], refs)
    np.testing.assert_array_equal(restored.transform_points(raw[0]), refs[0])
    with pytest.raises(ValueError, match="frame differs"):
        _real_frame(out, tmp_path, "a", rows, refs[::-1])
