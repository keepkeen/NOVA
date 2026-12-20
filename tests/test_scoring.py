import math
import pytest
import torch
from nova.scoring import score_responses, arm_name
from core.phase5_ad.e3_lco_spatial_conditional_tail import spatial_point_map
from core.phase5_ad.object_pooling_ablation import object_pooling_panel
from core.phase5_ad.anomaly_evidence_branch import (
    paired_anomaly_evidence_loss,
    normal_tail_exceedance,
)


def inputs():
    g = torch.Generator().manual_seed(31)
    n = torch.randn(2, 32, generator=g)
    e = torch.rand(2, 32, generator=g)
    idx = torch.randint(32, (2, 32, 16), generator=g)
    return n, e, idx


def test_current_object_is_point_max_and_archived_parity():
    n, e, idx = inputs()
    out = score_responses(n, e, idx)
    assert torch.equal(out["object"], out["point"].amax(-1))
    assert torch.equal(out["point"], spatial_point_map(e, idx, "k16_twohop_mean_z"))
    assert torch.equal(out["object"], object_pooling_panel(e, local_index=idx)["point_k16_max"])
    assert torch.equal(out["point"], score_responses(n * 100, e, idx)["point"])
    assert torch.equal(out["point"], score_responses(None, e, idx)["point"])


def test_zero_scores_use_recorded_softplus_constant():
    n, e, idx = inputs()
    out = score_responses(n * 0, e * 0, idx)
    assert torch.allclose(out["point"], torch.full_like(n, math.log(2)))


@pytest.mark.parametrize("bad", ["negative", "nan", "graph"])
def test_invalid_inputs_rejected(bad):
    n, e, idx = inputs()
    if bad == "negative":
        e[0, 0] = -1
    if bad == "nan":
        e[0, 0] = float("nan")
    if bad == "graph":
        idx[0, 0, 0] = 32
    with pytest.raises(ValueError):
        score_responses(n, e, idx)


def test_fusion_is_explicit_and_retains_original_math():
    n, e, idx = inputs()
    out = score_responses(n, e, idx, output="fusion")
    assert torch.equal(out["object"], object_pooling_panel(n, e, local_index=idx)["point_k16_max"])
    with pytest.raises(ValueError):
        score_responses(None, e, idx, output="fusion")
    with pytest.raises(ValueError):
        score_responses(n, e[:1], idx[:1], output="fusion")


def test_normal_ablation_and_native_names():
    n, e, idx = inputs()
    out = score_responses(n, None, idx, output="normal")
    assert torch.equal(out["point"], spatial_point_map(n, idx, "k16_twohop_mean_z"))
    assert arm_name("head") == "head__evidence_only"
    assert arm_name("head", "fusion") == "head__fusion"
    assert arm_name("head", "normal") == "normal"
    with pytest.raises(ValueError):
        arm_name("head", "unknown")


def test_pair_gradient_rewards_deformed_point_and_anchors_normals():
    x = torch.zeros(1, 3, 4, requires_grad=True)
    loss, _ = paired_anomaly_evidence_loss(x, torch.tensor([[1.0, 0, 0, 0]]))
    loss.backward()
    assert x.grad[0, 0, 0] < 0 and x.grad[0, 1, 0] > 0
    assert x.grad[0, 0, 1:].count_nonzero() == 0


def test_no_displacement_is_not_a_training_pair():
    with pytest.raises(ValueError):
        paired_anomaly_evidence_loss(torch.zeros(1, 3, 4), torch.zeros(1, 4))


def test_tail_threshold():
    out = normal_tail_exceedance(torch.tensor([1.0, 2.0, 3.0, 4.0]), q95=1.0, q99=3.0)
    assert torch.equal(out, torch.tensor([0.0, 0.0, 0.0, 0.5]))
