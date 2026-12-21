import torch
import numpy as np

from entries.cache_real3d_features import _expand_masks
from entries.synthesize_pairs import _real_main_schedule
from nova.real_normal import order
from nova.real_refine import schedule


def test_real_updates():
    expected = {(i, j) for i in range(12) for j in range(128)}
    for fn, epochs in [(order, 4), (schedule, 8)]:
        for epoch in range(1, epochs + 1):
            steps = fn(epoch)
            assert len(steps) == 192 * 8
            assert set(steps) == expected


def test_nested_real32():
    events = dict(
        source_index=np.repeat(np.arange(4), 32),
        center_rank=np.tile(np.arange(32), 4),
        context_id=np.arange(128),
    )
    ids, levels, permutation = _real_main_schedule(events, "airplane", 20260820)
    assert ids[:8] == [0, 33, 66, 97, 1, 37, 67, 104]
    assert len(set(ids)) == 32
    assert sorted(permutation) == list(range(32))
    assert [levels.count(k) for k in ("subtle", "medium", "strong")] == [10, 16, 6]


def test_explicit_leave_out():
    batch = dict(
        reference_valid=torch.ones((1, 1, 4), dtype=torch.bool),
        query_roles=torch.rand(1, 1, 12, 3),
        query_local_index=torch.zeros(1, 1, 12, 4),
        cross_reference_index=torch.zeros(1, 1, 4, 12, 4),
    )
    out = _expand_masks(batch)
    assert out["query_roles"].shape == (1, 4, 12, 3)
    assert torch.equal(out["reference_valid"][0], ~torch.eye(4, dtype=torch.bool))
    assert batch["reference_valid"].all()
