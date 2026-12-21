import argparse
import json
import sys
from unittest.mock import patch

import numpy as np

from nova.protocol import classes_for, prepare_stage


def test_real_cache_schema_is_accepted(tmp_path):
    (tmp_path / "loo_manifest.json").write_text(
        json.dumps({"classes": classes_for("real3d"), "status": "COMPLETE"})
    )
    result = prepare_stage("fit-head-real", ["--cache-root", str(tmp_path)], "real3d")
    assert result[:2] == ["--cache-root", str(tmp_path)]


def test_asn_bank_stage_is_now_supported():
    out = prepare_stage("residual-bank", [], "asn")
    assert out == ["--classes", *classes_for("asn")]


def test_chart_stage_selects_compatible_contract():
    out = prepare_stage("fit-chart", [], "asn")
    assert out == [
        "--model-type",
        "generic",
        "--target-mode",
        "fixed_residual_shape",
        "--pointwise-only",
    ]


def test_fps_cpu_prefix_matches_original_full_sequence():
    from core.detection.dataset import deterministic_fps_indices

    points = np.random.default_rng(9).normal(size=(40, 3)).astype(np.float32)
    # Force the documented NumPy fallback, independent of optional backends.
    with patch.dict(sys.modules, {"torch_geometric": None, "torch_geometric.nn": None}):
        small = deterministic_fps_indices(points, num_points=12)
        full = deterministic_fps_indices(points, num_points=40)
    assert np.array_equal(small, full[:12])


def test_recovered_bank_output_can_feed_consensus(tmp_path, monkeypatch):
    from core.synthesis.consensus import _context_rows
    from entries.build_context_bank import _class_bank
    from entries.synthesize_pairs import _selected_contexts

    rng = np.random.default_rng(23)
    xyz = rng.normal(size=(16384, 3)).astype(np.float32)
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    carriers = np.stack([xyz * (1 + i * 0.002) for i in range(4)])
    root = tmp_path / "pool" / "ashtray0" / "references"
    root.mkdir(parents=True)
    np.save(root / "xyz.npy", carriers)
    (root / "manifest.json").write_text(json.dumps({"reference_ids": ["a", "b", "c", "d"]}))
    args = argparse.Namespace(
        pool_root=tmp_path / "pool",
        output_root=tmp_path / "bank",
        normal_neighbours=24,
        graph_neighbours=16,
        support_points=32,
        centers_per_source=8,
        targets_per_source=3,
        heldout_carrier_index=3,
        split_mode="center",
        validation_centers_per_source=1,
        minimum_normal_cosine=0.5,
        minimum_valid_weight_fraction=0.2,
        seed=17,
    )
    _class_bank(args, "ashtray0", 0)
    with np.load(tmp_path / "bank" / "ashtray0" / "events.npz", allow_pickle=False) as z:
        events = {k: z[k] for k in z.files}
    contexts = _selected_contexts(events, 0, 17)
    assert len(contexts) == 64
    for c in contexts:
        ids = _context_rows(events, c, -1)
        assert len(ids) == 3
        assert np.all(events["support_indices"][ids] == events["support_indices"][ids[0]])
    # Fit a one-epoch diagnostic chart using real serialized bank schemas.
    import torch

    from core.synthesis.chart_loading import _load_residual_chart
    from entries import synthesize_pairs as synth
    from entries import train_residual_chart as trainer

    bank = tmp_path / "bank"
    (bank / "manifest.json").write_text(json.dumps({"classes": ["ashtray0"]}))
    chart_path = tmp_path / "chart.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fit-chart",
            "--bank-root",
            str(bank),
            "--output",
            str(chart_path),
            "--model-type",
            "generic",
            "--target-mode",
            "fixed_residual_shape",
            "--pointwise-only",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--validation-contexts-per-source",
            "3",
            "--device",
            "cpu",
        ],
    )
    torch.set_num_threads(2)
    trainer.main()
    chart, payload = _load_residual_chart(chart_path, torch.device("cpu"))
    args.bank_root = bank
    args.output_root = tmp_path / "panel"
    synth._materialize_class(args, "ashtray0", 0, chart, payload, torch.device("cpu"))
    with np.load(tmp_path / "panel" / "ashtray0" / "samples.npz", allow_pickle=False) as z:
        assert z["clean_xyz"].shape == (64, 16384, 3)
        assert np.isfinite(z["soft_broad_displacement"]).all()
        assert (np.linalg.norm(z["soft_broad_displacement"], axis=-1).sum(-1) > 0).all()
    args.output_root = tmp_path / "main_only"
    synth._materialize_class(args, "ashtray0", 0, None, {}, torch.device("cpu"))
    with (
        np.load(tmp_path / "panel" / "ashtray0" / "samples.npz") as original,
        np.load(args.output_root / "ashtray0" / "samples.npz") as main,
    ):
        assert set(main.files) == {
            "clean_xyz",
            "support_indices",
            "soft_broad_target",
            "soft_broad_displacement",
        }
        for key in main.files:
            np.testing.assert_array_equal(main[key], original[key])
