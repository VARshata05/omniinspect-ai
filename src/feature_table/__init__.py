"""Feature table package for OmniInspect-AI.

Provides row-level feature extraction across both branches and all shift conditions,
producing a parquet table suitable for downstream fusion and triage modelling.
"""

from src.feature_table.row_extractor import (
    extract_condition_features,
    extract_yolo_features,
    extract_patchcore_features,
    extract_agreement_features,
    build_row,
)

__all__ = [
    "extract_condition_features",
    "extract_yolo_features",
    "extract_patchcore_features",
    "extract_agreement_features",
    "build_row",
]

