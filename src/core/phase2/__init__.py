from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.phase2.analyze_bank import Phase2AnalysisResult
    from core.phase2.extract_bank import Phase2ExtractResult
    from core.phase2.train_original import Phase2TrainResult

__all__ = [
    "Phase2ExtractResult",
    "Phase2AnalysisResult",
    "Phase2TrainResult",
    "run_phase2_extract_bank",
    "run_phase2_analyze_bank",
    "run_phase2_train_original",
    "run_phase2_train_rectified",
    "run_phase2_train_ot",
]


def __getattr__(name: str):
    if name == "Phase2ExtractResult":
        from core.phase2.extract_bank import Phase2ExtractResult

        return Phase2ExtractResult
    if name == "Phase2AnalysisResult":
        from core.phase2.analyze_bank import Phase2AnalysisResult

        return Phase2AnalysisResult
    if name == "Phase2TrainResult":
        from core.phase2.common import Phase2TrainResult

        return Phase2TrainResult
    if name == "run_phase2_extract_bank":
        from core.phase2.extract_bank import run_phase2_extract_bank

        return run_phase2_extract_bank
    if name == "run_phase2_analyze_bank":
        from core.phase2.analyze_bank import run_phase2_analyze_bank

        return run_phase2_analyze_bank
    if name == "run_phase2_train_original":
        from core.phase2.train_original import run_phase2_train_original

        return run_phase2_train_original
    if name == "run_phase2_train_rectified":
        from core.phase2.train_rectified import run_phase2_train_rectified

        return run_phase2_train_rectified
    if name == "run_phase2_train_ot":
        from core.phase2.train_ot import run_phase2_train_ot

        return run_phase2_train_ot
    raise AttributeError(name)
