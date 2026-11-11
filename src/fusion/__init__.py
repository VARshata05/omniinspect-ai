"""Condition-aware multimodal fusion package for OmniInspect-AI."""

from src.fusion.condition_estimator import ConditionEstimator
from src.fusion.fuser import ConditionAwareFuser
from src.fusion.methods import (
    BRANCH_FEATURES,
    CONDITION_FEATURES,
    ALL_FEATURES,
    BaseFusionMethod,
    YOLOOnlyFusion,
    PatchCoreOnlyFusion,
    ORRuleFusion,
    MaxZScoreFusion,
    AverageZScoreFusion,
    LogisticRegressionBranchFusion,
    LogisticRegressionBranchConditionFusion,
    HistGradientBoostingFusion,
    get_all_fusion_methods,
    evaluate_fusion_suite,
)

__all__ = [
    "ConditionEstimator",
    "ConditionAwareFuser",
    "BRANCH_FEATURES",
    "CONDITION_FEATURES",
    "ALL_FEATURES",
    "BaseFusionMethod",
    "YOLOOnlyFusion",
    "PatchCoreOnlyFusion",
    "ORRuleFusion",
    "MaxZScoreFusion",
    "AverageZScoreFusion",
    "LogisticRegressionBranchFusion",
    "LogisticRegressionBranchConditionFusion",
    "HistGradientBoostingFusion",
    "get_all_fusion_methods",
    "evaluate_fusion_suite",
]
