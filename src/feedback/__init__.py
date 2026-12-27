"""Reviewer feedback on heatmaps (adaptive explanations — display only)."""

from src.feedback.features import (
    FeedbackFeatureExtractor,
    build_neighborhood_features,
    heatmap_to_rgb,
    select_features_by_mutual_info,
    split_into_quadrant_boxes,
)
from src.feedback.model import FeedbackModel, load_feedback_config
from src.feedback.recolor import (
    draw_quadrant_grid_overlay,
    recolor_heatmap,
    render_heatmap_overlay,
)
from src.feedback.store import FEEDBACK_COLUMNS, FeedbackStore

__all__ = [
    "FEEDBACK_COLUMNS",
    "FeedbackFeatureExtractor",
    "FeedbackModel",
    "FeedbackStore",
    "build_neighborhood_features",
    "draw_quadrant_grid_overlay",
    "heatmap_to_rgb",
    "load_feedback_config",
    "recolor_heatmap",
    "render_heatmap_overlay",
    "select_features_by_mutual_info",
    "split_into_quadrant_boxes",
]
