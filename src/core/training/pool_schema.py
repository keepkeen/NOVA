"""Pool schema for training."""

from __future__ import annotations

from core.geometry import graph_config as planner

FORMAT = "real3d12_flow_anomaly_count_pool_v1"
PLAN_FORMAT = "real3d12_flow_anomaly_count_pool_plan_v1"
MAX_COUNT = 192
SCAN_HARD_PER_CLASS = 64
SEED = planner.SEED
CLASSES = planner.CLASSES
