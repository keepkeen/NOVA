import json

import numpy as np
import pytest

from nova.preprocess import (
    check_indices,
    clean_transform,
    index_digest,
    point_mask,
    replay_transform,
    run,
    xyz_digest,
)


def transform():
    return {
        "center0": [1, 2, 3],
        "align_T": [[0, -1, 0, 0.1], [1, 0, 0, 0.2], [0, 0, 1, 0.3], [0, 0, 0, 1]],
        "norm_center": [0.1, 0.2, 0.3],
        "norm_scale": [2],
    }


def test_saved_pose_and_scale_preserve_rows():
    x = np.array([[1, 2, 3], [3, 2, 3], [1, 4, 3]], dtype=np.float32)
    result = replay_transform(x, transform())
    assert np.allclose(result, [[0, 0, 0], [0, 1, 0], [-1, 0, 0]])
    assert len(result) == len(x)


def test_recorded_real_rebase_preserves_intermediate_and_clip():
    x = np.array([[1.0, 2.0, 3.0], [8.0, 2.0, 3.0]], dtype=np.float32)
    t = transform()
    t.update(input_norm_center=[0, 0, 0], input_norm_scale=3.0, clip_stats={"clip_bound": 0.999999})
    previous = replay_transform(x, {**transform(), "norm_center": [0, 0, 0], "norm_scale": [3.0]})
    expected = np.clip(
        (3.0 * previous.astype(np.float64) - np.asarray(t["norm_center"])) / 2.0,
        -0.999999,
        0.999999,
    ).astype(np.float32)
    assert np.array_equal(replay_transform(x, t), expected)


def test_gt_reordering_maps_to_same_points():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    idx = np.array([2, 0, 1])
    labels = np.array([1, 0, 1])
    assert np.array_equal(point_mask(x, x[idx], labels), [0, 1, 1])


def test_unmatched_gt_rejected():
    with pytest.raises(ValueError):
        point_mask(np.zeros((3, 3)), np.ones((1, 3)), [1])


@pytest.mark.parametrize("idx", [[0.0, 1.0], [0, 0], [-1, 1], [0, 3]])
def test_bad_fps(idx):
    with pytest.raises(ValueError):
        check_indices(idx, 3, 2)


def test_row_order_is_part_of_digest():
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    assert xyz_digest(x) != xyz_digest(x[::-1])


def test_transform_export_drops_untrusted_metadata():
    record = {
        **transform(),
        "source_path": "private-location",
        "meta_json": "not for redistribution",
    }
    result = clean_transform(record)
    assert set(result) == {"center0", "align_T", "norm_center", "norm_scale"}
    assert np.array_equal(
        replay_transform(np.zeros((2, 3)), result), replay_transform(np.zeros((2, 3)), record)
    )


def test_fps_order_is_part_of_digest():
    assert index_digest([0, 1, 2]) != index_digest([2, 1, 0])


def test_replay_export_and_evaluator_consume_same_rows(tmp_path):
    raw = np.random.default_rng(4).normal(size=(40, 3)).astype(np.float32)
    np.save(tmp_path / "raw.npy", raw)
    np.save(tmp_path / "fps.npy", np.arange(32, dtype=np.int64))
    (tmp_path / "transform.json").write_text(json.dumps(transform()))
    mask = np.zeros(40, dtype=np.uint8)
    mask[[1, 5, 20]] = 1
    np.save(tmp_path / "mask.npy", mask)
    common = {
        "class_name": "ashtray0",
        "source": "raw.npy",
        "transform": "transform.json",
        "fps_indices": "fps.npy",
        "fps_sha256": index_digest(np.arange(32)),
        "source_xyz_sha256": xyz_digest(raw),
        "processed_xyz_sha256": xyz_digest(replay_transform(raw, transform())),
    }
    rows = [
        dict(common, split="train", stem="normal0", object_label=0),
        dict(common, split="test", stem="defect0", object_label=1, point_mask="mask.npy"),
    ]
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({"samples": rows}))
    output = tmp_path / "processed"
    run(manifest, tmp_path, output, ["ashtray0"], num_points=32)
    from entries.evaluate_asn import _asn_records

    records = _asn_records(output / "aligned", output / "metadata", output / "fps", "ashtray0", 32)
    assert len(records) == 1 and records[0].object_label == 1
    assert np.array_equal(np.load(records[0].mask_path)[np.load(records[0].fps_path)], mask[:32])
    serialized = (output / "manifest.json").read_text()
    assert str(tmp_path) not in serialized


def test_mixed_normal_paths_are_deduplicated(tmp_path):
    from entries.prepare_residual_pool import _normal_paths

    train = tmp_path / "ashtray0" / "train"
    train.mkdir(parents=True)
    for name in ["a_aligned.ply", "a_aligned_norm.ply", "b_aligned.ply", "b_aligned_norm.ply"]:
        (train / name).touch()
    assert [p.name for p in _normal_paths(tmp_path, "ashtray0")] == [
        "a_aligned_norm.ply",
        "b_aligned_norm.ply",
    ]


def test_real_training_clip_is_applied_after_normalization():
    t = transform()
    record = {
        "step1_center_only": {"center0": t["center0"]},
        "step2_alignment": {"align_T": t["align_T"]},
        "step3_class_normalization": {"norm_center": t["norm_center"], "norm_scale": [2]},
        "clip_stats": {"bounds": {"lower": -0.999999, "upper": 0.999999}},
    }
    clean = clean_transform(record)
    assert clean_transform(clean) == clean
    x = np.array([[5, 4, 4], [1, 2, 3]], dtype=np.float32)
    y = replay_transform(x, t)
    assert abs(y).max() > 1
    np.testing.assert_array_equal(replay_transform(x, clean), np.clip(y, -0.999999, 0.999999))
    record["clip_stats"]["bounds"]["lower"] = -0.9
    with pytest.raises(ValueError):
        clean_transform(record)


def test_real_dense_duplicate_rows_and_reordered_labels():
    from nova.preprocess import real3d_point_mask

    x = np.array([[1, 2, 3], [0, 0, 0], [1, 2, 3]], dtype=np.float32)
    gt = x[[1, 0, 2]]
    np.testing.assert_array_equal(real3d_point_mask(x, gt, [0, 1, 1]), [1, 0, 1])
    np.testing.assert_array_equal(real3d_point_mask(x, gt, [1, 0, 1]), [0, 1, 1])
    np.testing.assert_array_equal(real3d_point_mask(x, gt, [1, 0, 1], subset=True), [1, 1, 0])


def test_real_sparse_nearest_fallback_is_bounded():
    from nova.preprocess import real3d_point_mask

    x = [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    gt = [[0.000007, 0, 0], [1.001, 1, 1]]
    np.testing.assert_array_equal(real3d_point_mask(x, gt, [1, 1]), [1, 0, 0])


def test_real_extra_column_keeps_column_four_and_mask_checksum(tmp_path):
    from nova.preprocess import mask_digest

    raw = np.random.default_rng(5).normal(size=(16, 3)).astype(np.float32)
    ids = np.arange(16)
    labels = ids % 2
    np.save(tmp_path / "raw.npy", raw)
    np.save(tmp_path / "fps.npy", ids)
    np.savetxt(tmp_path / "gt.txt", np.column_stack((raw, labels, 1 - labels)))
    (tmp_path / "transform.json").write_text(json.dumps(transform()))
    row = dict(
        class_name="diamond",
        split="test",
        stem="390_bulge_cut",
        source="raw.npy",
        transform="transform.json",
        fps_indices="fps.npy",
        gt_xyz_labels="gt.txt",
        gt_delimiter=None,
        object_label=1,
        gt_mapping="real3d_raw",
        source_xyz_sha256=xyz_digest(raw),
        fps_sha256=index_digest(ids),
        processed_xyz_sha256=xyz_digest(replay_transform(raw, transform())),
        point_mask_sha256=mask_digest(labels),
    )
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({"samples": [row]}))
    run(manifest, tmp_path, tmp_path / "ok", ["diamond"], num_points=16)
    row["point_mask_sha256"] = mask_digest(1 - labels)
    manifest.write_text(json.dumps({"samples": [row]}))
    with pytest.raises(ValueError, match="mask checksum"):
        run(manifest, tmp_path, tmp_path / "bad", ["diamond"], num_points=16)
