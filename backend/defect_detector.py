from __future__ import annotations

DEFAULT_DEFECT_THRESHOLD = 0.60


def skipped_defect_check(
    reason: str,
    defect_threshold: float = DEFAULT_DEFECT_THRESHOLD,
) -> dict:
    return {
        "error": None,
        "skipped": True,
        "reason": reason,
        "predictedClass": None,
        "confidence": None,
        "defectThreshold": defect_threshold,
        "isDefective": False,
        "isConfident": False,
        "topPredictions": [],
    }
