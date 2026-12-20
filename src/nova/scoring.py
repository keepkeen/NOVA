"""Current manuscript scoring; no independent object-response map."""

import torch
from core.phase5_ad.e3_lco_spatial_conditional_tail import spatial_point_map


OUTPUTS = ("scoring", "normal", "fusion")


def score_responses(normal_z, evidence_tail, local_index, *, output="scoring"):
    """Score already normal-calibrated responses [..., N] on a fixed KNN graph.

    The default is A(E), using two K16 means followed by softplus. normal_z may
    be None and does not affect this output. The frozen normal model is still
    required upstream to construct the scoring head's geometric features.
    'normal' and 'fusion' are explicit ablation outputs, not the main method.
    This function neither calibrates raw logits nor sets a detection threshold.
    """
    if output not in OUTPUTS:
        raise ValueError("unknown score output")
    if output != "normal":
        if evidence_tail is None or not torch.isfinite(evidence_tail).all():
            raise ValueError("finite calibrated scoring response required")
        if (evidence_tail < 0).any():
            raise ValueError("evidence must be a nonnegative calibrated tail excess")
        point = spatial_point_map(evidence_tail, local_index, "k16_twohop_mean_z")
    if output != "scoring":
        if normal_z is None or not torch.isfinite(normal_z).all():
            raise ValueError("finite normal response required for this ablation")
        normal = spatial_point_map(normal_z, local_index, "k16_twohop_mean_z")
        if output == "fusion":
            if normal_z.shape != evidence_tail.shape:
                raise ValueError("branch response shapes must match")
            point = normal + point
        else:
            point = normal
    return {"point": point, "object": point.amax(dim=-1)}


def arm_name(recipe, output="scoring"):
    if output not in OUTPUTS:
        raise ValueError("unknown score output")
    return (
        "normal"
        if output == "normal"
        else recipe + ("__evidence_only" if output == "scoring" else "__fusion")
    )
