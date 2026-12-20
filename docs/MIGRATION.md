# Module migration

The [pre-cleanup snapshot](https://github.com/keepkeen/NOVA/tree/ce82f39f8be4f3261caa58c028e7bf4dbd57ad72) retains the retired experimental commands. The public CLI and stage names are unchanged. For direct imports, use the paths below. For full Python objects serialized with old module paths, use the [original revision](https://github.com/keepkeen/NOVA/tree/840e40495c5d3c785c47d366ca01ffe887e4a18f).

| Previous path | Current path |
|---|---|
| src/core/phase1/__init__.py | [src/core/geometry/__init__.py](../src/core/geometry/__init__.py) |
| src/core/phase1/normal_residual_chart.py | [src/core/geometry/normal_residual_chart.py](../src/core/geometry/normal_residual_chart.py) |
| src/core/phase1/normal_residual_chart_v2.py | [src/core/geometry/masked_residual_chart.py](../src/core/geometry/masked_residual_chart.py) |
| src/core/phase1/normal_residual_chart_v3.py | [src/core/geometry/support_residual_chart.py](../src/core/geometry/support_residual_chart.py) |
| src/core/phase5_ad/__init__.py | [src/core/detection/__init__.py](../src/core/detection/__init__.py) |
| src/core/phase5_ad/anomaly_evidence_branch.py | [src/core/detection/anomaly_evidence_branch.py](../src/core/detection/anomaly_evidence_branch.py) |
| src/core/phase5_ad/dataset.py | [src/core/detection/dataset.py](../src/core/detection/dataset.py) |
| src/core/phase5_ad/e3_lco_conditional_tail.py | [src/core/detection/tail_calibration.py](../src/core/detection/tail_calibration.py) |
| src/core/phase5_ad/e3_lco_spatial_conditional_tail.py | [src/core/detection/spatial_scoring.py](../src/core/detection/spatial_scoring.py) |
| src/core/phase5_ad/e3_leave_center_out_covariance_field.py | [src/core/detection/leave_center_out_covariance.py](../src/core/detection/leave_center_out_covariance.py) |
| src/core/phase5_ad/e3_reference_mixture_normality_field.py | [src/core/detection/reference_mixture.py](../src/core/detection/reference_mixture.py) |
| src/core/phase5_ad/flow_canonical_offset_repair.py | [src/core/detection/flow_canonical_offset_repair.py](../src/core/detection/flow_canonical_offset_repair.py) |
| src/core/phase5_ad/frozen_fps_contract.py | [src/core/detection/frozen_fps_contract.py](../src/core/detection/frozen_fps_contract.py) |
| src/core/phase5_ad/io.py | [src/core/detection/io.py](../src/core/detection/io.py) |
| src/core/phase5_ad/metrics.py | [src/core/detection/metrics.py](../src/core/detection/metrics.py) |
| src/core/phase5_ad/object_pooling_ablation.py | [src/core/detection/object_pooling_ablation.py](../src/core/detection/object_pooling_ablation.py) |
| src/entries/analyze_real3d12_residual_support_identifiability.py | [src/core/synthesis/ranking.py](../src/core/synthesis/ranking.py) |
| src/entries/analyze_stage9a_counterfactual_patch_verifier.py | [src/core/real3d/sample_records.py](../src/core/real3d/sample_records.py) |
| src/entries/analyze_stage9f_archive_count_scaling.py | [src/core/real3d/official_samples.py](../src/core/real3d/official_samples.py) |
| src/entries/build_current_normal_residual_pool.py | [src/entries/prepare_residual_pool.py](../src/entries/prepare_residual_pool.py) |
| src/entries/build_real3d12_flow_anomaly_count_pool.py | [src/core/training/pool_schema.py](../src/core/training/pool_schema.py) |
| src/entries/build_real3d12_flow_archive_ecrmf_cache.py | [src/core/geometry/neighbors.py](../src/core/geometry/neighbors.py) |
| src/entries/build_real3d12_normal_residual_bank.py | [src/core/synthesis/carriers.py](../src/core/synthesis/carriers.py) |
| src/entries/build_real3d12_normal_residual_lco_pool.py | [src/core/training/memmap.py](../src/core/training/memmap.py) |
| src/entries/build_real3d12_rank_honest_normal_residual_bank.py | [src/entries/build_context_bank.py](../src/entries/build_context_bank.py) |
| src/entries/cache_core_all_normal_evidence_features.py | [src/core/training/features.py](../src/core/training/features.py) |
| src/entries/cache_core_all_normal_evidence_features_memmap.py | [src/entries/cache_asn_features.py](../src/entries/cache_asn_features.py) |
| src/entries/cache_core_joint_residual_loo_features_memmap.py | [src/entries/cache_real3d_features.py](../src/entries/cache_real3d_features.py) |
| src/entries/cache_ncrf_flow_canonical_offset_repair.py | [src/core/real3d/reference_frame.py](../src/core/real3d/reference_frame.py) |
| src/entries/cache_ncrf_paired_counterfactual_data_description_q500.py | [src/core/real3d/reference_features.py](../src/core/real3d/reference_features.py) |
| src/entries/cache_stage8_existing_synthetic_features.py | [src/core/real3d/upstream_data.py](../src/core/real3d/upstream_data.py) |
| src/entries/cache_stage8i_support_frequency_rows.py | [src/core/real3d/coordinates.py](../src/core/real3d/coordinates.py) |
| src/entries/evaluate_core_all_normal_cross_dataset.py | [src/entries/evaluate_asn.py](../src/entries/evaluate_asn.py) |
| src/entries/evaluate_core_all_normal_real3d12.py | [src/entries/evaluate_real3d.py](../src/entries/evaluate_real3d.py) |
| src/entries/evaluate_ncrf_flow_canonical_offset_repair.py | [src/core/real3d/metrics.py](../src/core/real3d/metrics.py) |
| src/entries/evaluate_real3d12_ecrmf_lco_covariance.py | [src/core/geometry/reference_graph.py](../src/core/geometry/reference_graph.py) |
| src/entries/evaluate_real3d12_ecrmf_lco_spatial_conditional_tail_v2_upper_bound.py | [src/core/real3d/load_selection.py](../src/core/real3d/load_selection.py) |
| src/entries/evaluate_real3d12_flow_archive_ecrmf.py | [src/core/real3d/references.py](../src/core/real3d/references.py) |
| src/entries/generate_phase5_scan_hard_negatives.py | [src/core/synthesis/scan_negatives.py](../src/core/synthesis/scan_negatives.py) |
| src/entries/materialize_core_normal_residual_ablation_panel.py | [src/entries/synthesize_pairs.py](../src/entries/synthesize_pairs.py) |
| src/entries/materialize_real3d12_consensus_upper_bound_panel.py | [src/core/synthesis/consensus.py](../src/core/synthesis/consensus.py) |
| src/entries/materialize_real3d12_no_flow_normal_residual_panel.py | [src/core/synthesis/displacement.py](../src/core/synthesis/displacement.py) |
| src/entries/materialize_real3d12_residual_shape_tail_panel.py | [src/core/synthesis/severity.py](../src/core/synthesis/severity.py) |
| src/entries/materialize_real3d12_residual_tail_panel.py | [src/core/synthesis/profiles.py](../src/core/synthesis/profiles.py) |
| src/entries/materialize_real3d12_tail_contrast_panel.py | [src/core/synthesis/chart_loading.py](../src/core/synthesis/chart_loading.py) |
| src/entries/prepare_real3d12_flow_archive_e3rmf.py | [src/core/geometry/graph_config.py](../src/core/geometry/graph_config.py) |
| src/entries/run_align_norm_only_train_test_v2_20260707.py | [src/entries/align_asn.py](../src/entries/align_asn.py) |
| src/entries/run_real3d12_ecrmf_lco_conditional_tail_flow_repair.py | [src/core/training/refinement.py](../src/core/training/refinement.py) |
| src/entries/run_real3d12_ecrmf_lco_covariance_synthesis_source_comparison.py | [src/core/training/optimizer.py](../src/core/training/optimizer.py) |
| src/entries/run_real3d12_ecrmf_leave_center_out_covariance_feasibility.py | [src/core/training/gradients.py](../src/core/training/gradients.py) |
| src/entries/run_real3d12_ecrmf_synthesis_source_comparison.py | [src/core/training/digests.py](../src/core/training/digests.py) |
| src/entries/run_real3d12_flow_archive_ecrmf.py | [src/core/training/training_units.py](../src/core/training/training_units.py) |
| src/entries/run_real3d12_flow_synthesis_matched_update_normal_control.py | [src/entries/refine_real3d_geometry.py](../src/entries/refine_real3d_geometry.py) |
| src/entries/run_real3d12_protected_repair_detector.py | [src/core/training/normal_checkpoint.py](../src/core/training/normal_checkpoint.py) |
| src/entries/select_real3d12_ecrmf_lco_spatial_tail_v2_score.py | [src/core/real3d/selection_schema.py](../src/core/real3d/selection_schema.py) |
| src/entries/train_core_all_normal_evidence_ablation.py | [src/core/training/recipes.py](../src/core/training/recipes.py) |
| src/entries/train_core_all_normal_evidence_ablation_memmap.py | [src/entries/train_asn_head.py](../src/entries/train_asn_head.py) |
| src/entries/train_core_all_normal_lco_base.py | [src/entries/train_normal_model.py](../src/entries/train_normal_model.py) |
| src/entries/train_core_joint_residual_count_ablation.py | [src/entries/train_real3d_head.py](../src/entries/train_real3d_head.py) |
| src/entries/train_phase1_support_separated_normal_residual_chart.py | [src/entries/train_residual_chart.py](../src/entries/train_residual_chart.py) |
