"""Selection schema for Real3D-AD evaluation."""

from __future__ import annotations

FORMAT = "real3d12_ecrmf_lco_spatial_tail_v2_score_selection_v1"
EXPECTED_CLUSTER_RESULT_SHA256 = "faaf455e84a3e62f3aa45b1f328c35c58baffe842513176092b71b5e0ba3ba7f"
EXPECTED_SCORE_AMENDMENT_SHA256 = "d60314d0ab59601a1972cb92ebf1f611fa76bf63f7884db8d6fc1d43741257f8"
EXPECTED_POINT_CANDIDATE = "k16_twohop_mean_z"
EXPECTED_OBJECT_CANDIDATE = "k8_q0p75_z"
EXPECTED_OBJECT_POOLING = "top0p1pct_median"
POINT_SELECTION_RULE = "raw_global_point_max_macro_auroc_then_ap_then_lexical_candidate"
OBJECT_SELECTION_RULE = "raw_global_object_max_macro_auroc_then_ap_then_lexical_candidate_pooling"
SELECTION_RULE = f"{POINT_SELECTION_RULE};{OBJECT_SELECTION_RULE}"
