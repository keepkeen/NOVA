from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.geometry.eval import Phase1EvalResult
    from core.geometry.export_clean import Phase1ExportResult
    from core.geometry.trainer import Phase1TrainResult

__all__ = [
    "Phase1TrainResult",
    "Phase1EvalResult",
    "Phase1ExportResult",
    "run_phase1_train",
    "run_phase1_eval",
    "run_phase1_export_clean",
]


def __getattr__(name: str):
    if name == "Phase1TrainResult":
        from core.geometry.trainer import Phase1TrainResult

        return Phase1TrainResult
    if name == "Phase1EvalResult":
        from core.geometry.eval import Phase1EvalResult

        return Phase1EvalResult
    if name == "Phase1ExportResult":
        from core.geometry.export_clean import Phase1ExportResult

        return Phase1ExportResult
    if name == "run_phase1_train":
        from core.geometry.trainer import run_phase1_train

        return run_phase1_train
    if name == "run_phase1_eval":
        from core.geometry.eval import run_phase1_eval

        return run_phase1_eval
    if name == "run_phase1_export_clean":
        from core.geometry.export_clean import run_phase1_export_clean

        return run_phase1_export_clean
    raise AttributeError(name)
