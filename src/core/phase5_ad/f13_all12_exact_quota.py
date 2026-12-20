"""Deterministic exact-quota assignment for the F13 all-12 curriculum."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from core.phase5_ad.f3_task_utility import (
    DIFFICULTY_BANDS,
    SPLIT_DIFFICULTY_QUOTAS,
    SPLIT_SUPPORT_QUOTAS,
    SUPPORT_BANDS,
)

ALL12_CLASSES = (
    "airplane",
    "candybar",
    "car",
    "chicken",
    "diamond",
    "duck",
    "fish",
    "gemstone",
    "seahorse",
    "shell",
    "starfish",
    "toffees",
)
SUBTYPES = ("bulge", "dent")
SPLITS = ("train", "validation")
SOURCE_COUNT = 4
ROWS_PER_CLASS_SUBTYPE = 96
TRAIN_PER_CLASS_SUBTYPE = 64
VALIDATION_PER_CLASS_SUBTYPE = 32
EXPECTED_SELECTED = len(ALL12_CLASSES) * len(SUBTYPES) * ROWS_PER_CLASS_SUBTYPE
EXPECTED_TRAIN = len(ALL12_CLASSES) * len(SUBTYPES) * TRAIN_PER_CLASS_SUBTYPE
EXPECTED_VALIDATION = len(ALL12_CLASSES) * len(SUBTYPES) * VALIDATION_PER_CLASS_SUBTYPE


@dataclass(frozen=True)
class ExactQuotaAssignment:
    """One deterministic feasible row/split assignment."""

    rows: tuple[dict[str, Any], ...]
    report: dict[str, Any]
    solver_status: int
    solver_message: str
    objective: float


def _source_target(split: str, difficulty: str) -> int:
    total = int(SPLIT_DIFFICULTY_QUOTAS[split][difficulty])
    if total % SOURCE_COUNT:
        raise RuntimeError("difficulty quota is not divisible by source count")
    return total // SOURCE_COUNT


def validate_group_assignment(
    rows: Sequence[Mapping[str, Any]],
    *,
    class_name: str,
    op_type: str,
) -> dict[str, Any]:
    """Validate one class/subtype against the inherited exact margins."""

    if len(rows) != ROWS_PER_CLASS_SUBTYPE:
        raise RuntimeError(
            f"{class_name}/{op_type}: selected {len(rows)} != {ROWS_PER_CLASS_SUBTYPE}"
        )
    row_ids = [str(row["row_id"]) for row in rows]
    if len(set(row_ids)) != len(row_ids):
        raise RuntimeError(f"{class_name}/{op_type}: duplicate selected row ids")
    if any(str(row["class_name"]) != class_name for row in rows):
        raise RuntimeError(f"{class_name}/{op_type}: class assignment drift")
    if any(str(row["op_type"]) != op_type for row in rows):
        raise RuntimeError(f"{class_name}/{op_type}: subtype assignment drift")

    report: dict[str, Any] = {
        "complete": True,
        "selected": len(rows),
        "split_counts": dict(Counter(str(row["selected_split"]) for row in rows)),
        "difficulty_counts": {},
        "source_counts": {},
        "support_counts": {},
    }
    expected_splits = {
        "train": TRAIN_PER_CLASS_SUBTYPE,
        "validation": VALIDATION_PER_CLASS_SUBTYPE,
    }
    if report["split_counts"] != expected_splits:
        raise RuntimeError(f"{class_name}/{op_type}: split counts {report['split_counts']}")

    for split, difficulty_targets in SPLIT_DIFFICULTY_QUOTAS.items():
        for difficulty, target in difficulty_targets.items():
            subset = [
                row
                for row in rows
                if str(row["selected_split"]) == split and str(row["difficulty_band"]) == difficulty
            ]
            key = f"{split}:{difficulty}"
            report["difficulty_counts"][key] = len(subset)
            if len(subset) != int(target):
                raise RuntimeError(f"{class_name}/{op_type}/{key}: {len(subset)} != {target}")
            for source_index in range(SOURCE_COUNT):
                actual = sum(int(row["source_index"]) == source_index for row in subset)
                source_key = f"{split}:{difficulty}:source{source_index}"
                report["source_counts"][source_key] = actual
                expected = _source_target(split, difficulty)
                if actual != expected:
                    raise RuntimeError(
                        f"{class_name}/{op_type}/{source_key}: {actual} != {expected}"
                    )
            for support, expected in SPLIT_SUPPORT_QUOTAS[split][difficulty].items():
                actual = sum(str(row["observed_support_band"]) == support for row in subset)
                support_key = f"{split}:{difficulty}:{support}"
                report["support_counts"][support_key] = actual
                if actual != int(expected):
                    raise RuntimeError(
                        f"{class_name}/{op_type}/{support_key}: {actual} != {expected}"
                    )
    return report


def solve_group_assignment(
    rows: Sequence[Mapping[str, Any]],
    *,
    class_name: str,
    op_type: str,
) -> ExactQuotaAssignment:
    """Solve one class/subtype using only canonical rank as objective."""

    eligible = [
        dict(row)
        for row in rows
        if bool(row.get("utility_accepted"))
        and str(row.get("difficulty_band")) in DIFFICULTY_BANDS
        and str(row.get("observed_support_band")) in SUPPORT_BANDS
        and str(row.get("class_name")) == class_name
        and str(row.get("op_type")) == op_type
    ]
    eligible.sort(key=lambda row: (int(row["candidate_rank"]), str(row["row_id"])))
    if len({str(row["row_id"]) for row in eligible}) != len(eligible):
        raise RuntimeError(f"{class_name}/{op_type}: duplicate eligible row ids")
    if len(eligible) < ROWS_PER_CLASS_SUBTYPE:
        raise RuntimeError(
            f"{class_name}/{op_type}: only {len(eligible)} utility rows for "
            f"{ROWS_PER_CLASS_SUBTYPE} quotas"
        )

    n = len(eligible)
    variable_count = n * len(SPLITS)

    def variable(row_index: int, split_index: int) -> int:
        return row_index * len(SPLITS) + split_index

    # Objective uses only canonical rank plus a fixed split tie-break.  No
    # utility magnitude or class-specific statistic enters the optimization.
    objective = np.zeros((variable_count,), dtype=np.float64)
    for row_index, row in enumerate(eligible):
        rank = int(row["candidate_rank"])
        row_tie = int.from_bytes(
            hashlib.sha256(str(row["row_id"]).encode("utf-8")).digest()[:8],
            "big",
        ) / float(1 << 64)
        objective[variable(row_index, 0)] = rank * 4.0 + row_tie * 1.0e-3
        objective[variable(row_index, 1)] = rank * 4.0 + 1.0 + row_tie * 1.0e-3

    matrix_rows: list[int] = []
    matrix_cols: list[int] = []
    matrix_data: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    def add_constraint(columns: Sequence[int], *, low: float, high: float) -> None:
        constraint_index = len(lower)
        for column in columns:
            matrix_rows.append(constraint_index)
            matrix_cols.append(int(column))
            matrix_data.append(1.0)
        lower.append(float(low))
        upper.append(float(high))

    # Each candidate is assigned at most once.
    for row_index in range(n):
        add_constraint(
            [variable(row_index, split_index) for split_index in range(len(SPLITS))],
            low=0.0,
            high=1.0,
        )

    for split_index, split in enumerate(SPLITS):
        for difficulty, difficulty_target in SPLIT_DIFFICULTY_QUOTAS[split].items():
            difficulty_columns = [
                variable(row_index, split_index)
                for row_index, row in enumerate(eligible)
                if str(row["difficulty_band"]) == difficulty
            ]
            add_constraint(
                difficulty_columns,
                low=float(difficulty_target),
                high=float(difficulty_target),
            )
            for source_index in range(SOURCE_COUNT):
                source_columns = [
                    variable(row_index, split_index)
                    for row_index, row in enumerate(eligible)
                    if str(row["difficulty_band"]) == difficulty
                    and int(row["source_index"]) == source_index
                ]
                source_target = _source_target(split, difficulty)
                add_constraint(
                    source_columns,
                    low=float(source_target),
                    high=float(source_target),
                )
            for support, support_target in SPLIT_SUPPORT_QUOTAS[split][difficulty].items():
                support_columns = [
                    variable(row_index, split_index)
                    for row_index, row in enumerate(eligible)
                    if str(row["difficulty_band"]) == difficulty
                    and str(row["observed_support_band"]) == support
                ]
                add_constraint(
                    support_columns,
                    low=float(support_target),
                    high=float(support_target),
                )

    constraint_matrix = coo_matrix(
        (matrix_data, (matrix_rows, matrix_cols)),
        shape=(len(lower), variable_count),
        dtype=np.float64,
    ).tocsr()
    result = milp(
        c=objective,
        integrality=np.ones((variable_count,), dtype=np.int8),
        bounds=Bounds(
            np.zeros((variable_count,), dtype=np.float64),
            np.ones((variable_count,), dtype=np.float64),
        ),
        constraints=LinearConstraint(
            constraint_matrix,
            np.asarray(lower, dtype=np.float64),
            np.asarray(upper, dtype=np.float64),
        ),
        options={"presolve": True},
    )
    if not bool(result.success) or result.x is None:
        raise RuntimeError(
            f"{class_name}/{op_type}: exact quota assignment infeasible: "
            f"status={result.status} message={result.message}"
        )
    values = np.asarray(result.x, dtype=np.float64)
    selected: list[dict[str, Any]] = []
    for row_index, row in enumerate(eligible):
        assignments = [
            split_index
            for split_index in range(len(SPLITS))
            if values[variable(row_index, split_index)] >= 0.5
        ]
        if len(assignments) > 1:
            raise RuntimeError(f"{class_name}/{op_type}: candidate assigned twice")
        if assignments:
            selected_row = dict(row)
            selected_row["selected_split"] = SPLITS[assignments[0]]
            selected.append(selected_row)
    selected.sort(
        key=lambda row: (
            SPLITS.index(str(row["selected_split"])),
            int(row["candidate_rank"]),
            str(row["row_id"]),
        )
    )
    report = validate_group_assignment(selected, class_name=class_name, op_type=op_type)
    report.update(
        {
            "eligible": len(eligible),
            "solver_status": int(result.status),
            "solver_message": str(result.message),
            "objective": float(result.fun),
        }
    )
    return ExactQuotaAssignment(
        rows=tuple(selected),
        report=report,
        solver_status=int(result.status),
        solver_message=str(result.message),
        objective=float(result.fun),
    )


__all__ = [
    "ALL12_CLASSES",
    "EXPECTED_SELECTED",
    "EXPECTED_TRAIN",
    "EXPECTED_VALIDATION",
    "ExactQuotaAssignment",
    "ROWS_PER_CLASS_SUBTYPE",
    "SOURCE_COUNT",
    "SPLITS",
    "SUBTYPES",
    "solve_group_assignment",
    "validate_group_assignment",
]
