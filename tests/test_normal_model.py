import torch
from core.phase5_ad.e3_leave_center_out_covariance_field import (
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from core.phase5_ad.anomaly_evidence_branch import FrozenFeatureEvidenceHead, AnomalyEvidenceConfig


def test_small_normal_model_spd_and_gradient():
    torch.manual_seed(23)
    model = LeaveCenterOutEquivariantCovarianceField(
        LeaveCenterOutCovarianceConfig(), baseline_sigma=0.0062600793316960335
    )
    q = torch.randn(1, 1, 20, 3) * 0.01
    r = torch.randn(1, 3, 20, 3) * 0.01
    qi = torch.cdist(q, q).argsort(-1)[..., :16]
    ri = torch.cdist(r, r).argsort(-1)[..., :16]
    cross = torch.cdist(q[:, :, None], r[:, None]).argsort(-1)[..., :4]
    out = model(
        q,
        r,
        reference_valid=torch.ones(1, 1, 3, dtype=torch.bool),
        query_local_index=qi,
        reference_local_index=ri,
        cross_reference_index=cross,
    )
    assert (out["covariance_eigenvalues"] > 0).all()
    assert torch.isfinite(out["conditional_nll"]).all()
    out["conditional_nll"].mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_head_optimizer_does_not_update_normal_model():
    torch.manual_seed(24)
    normal = LeaveCenterOutEquivariantCovarianceField(
        LeaveCenterOutCovarianceConfig(), baseline_sigma=0.0062600793316960335
    )
    normal.requires_grad_(False)
    before = {k: v.clone() for k, v in normal.state_dict().items()}
    head = FrozenFeatureEvidenceHead(236, AnomalyEvidenceConfig())
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    head(torch.randn(3, 20, 236)).sum().backward()
    opt.step()
    assert all(torch.equal(v, normal.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in normal.parameters())
