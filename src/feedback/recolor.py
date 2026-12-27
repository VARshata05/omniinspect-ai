"""Display-only heatmap recoloring from quadrant feedback predictions."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.feedback.features import split_into_quadrant_boxes


def recolor_heatmap(
    anomaly_map: np.ndarray,
    quadrant_labels: Sequence[int],
    original_image: Optional[np.ndarray] = None,
    grid_size: int = 4,
    suppress_factor: float = 0.0,
    emphasize_factor: float = 1.5,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply quadrant adjustments (-1 Remove, 0 Leave, +1 Emphasize) to an anomaly map.

    Display-only invariant:
        This function returns a NEW adapted heatmap and overlay for visualization.
        It never mutates `anomaly_map` in place and must never feed back into
        image anomaly scoring, fusion, or triage decisions.

    Args:
        anomaly_map: Original 2D float anomaly map (H, W).
        quadrant_labels: Sequence of length grid_size^2 with values in {-1, 0, +1}.
        original_image: Optional RGB image (H, W, 3) to generate blended overlay.
        grid_size: Grid dimension (default 4 -> 16 quadrants).
        suppress_factor: Multiplier for Remove (-1) quadrants (default 0.0).
        emphasize_factor: Multiplier for Emphasize (+1) quadrants (default 1.5).

    Returns:
        Tuple of `(adapted_map, adapted_overlay_rgb_or_none)`.
    """
    base_map = np.asarray(anomaly_map, dtype=np.float32)
    h, w = base_map.shape[:2]
    expected_q = grid_size * grid_size
    if len(quadrant_labels) != expected_q:
        raise ValueError(f"Expected {expected_q} quadrant labels, got {len(quadrant_labels)}")

    adapted = base_map.copy()
    orig_min = float(np.min(base_map))
    orig_max = float(np.max(base_map))

    # If all labels are 0 (cold-start / leave-as-is), keep map identical
    if all(int(lbl) == 0 for lbl in quadrant_labels):
        overlay = None
        if original_image is not None:
            overlay = render_heatmap_overlay(original_image, adapted, orig_min, orig_max)
        return adapted, overlay

    boxes = split_into_quadrant_boxes(h, w, grid_size)
    for (y1, y2, x1, x2), raw_lbl in zip(boxes, quadrant_labels):
        lbl = int(raw_lbl)
        if lbl == -1:
            if suppress_factor == 0.0:
                adapted[y1:y2, x1:x2] = orig_min
            else:
                adapted[y1:y2, x1:x2] = np.clip(
                    orig_min + (adapted[y1:y2, x1:x2] - orig_min) * float(suppress_factor),
                    orig_min,
                    orig_max,
                )
        elif lbl == 1:
            boosted = orig_min + (adapted[y1:y2, x1:x2] - orig_min) * float(emphasize_factor)
            adapted[y1:y2, x1:x2] = np.clip(boosted, orig_min, orig_max)

    overlay = None
    if original_image is not None:
        overlay = render_heatmap_overlay(original_image, adapted, orig_min, orig_max)
    return adapted, overlay


def render_heatmap_overlay(
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Render an RGB uint8 JET heatmap overlay blended onto `image_rgb`."""
    lo = float(np.min(anomaly_map)) if vmin is None else float(vmin)
    hi = float(np.max(anomaly_map)) if vmax is None else float(vmax)
    norm = (anomaly_map - lo) / max(1e-6, hi - lo)
    norm = np.clip(norm, 0.0, 1.0)
    heatmap_uint8 = (norm * 255.0).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb, 0.55, heatmap_rgb, 0.45, 0)


def draw_quadrant_grid_overlay(
    overlay_rgb: np.ndarray,
    grid_size: int = 4,
) -> np.ndarray:
    """Draw numbered Q(r,c) grid lines onto a copy of an RGB image for review UI."""
    canvas = overlay_rgb.copy()
    h, w = canvas.shape[:2]
    boxes = split_into_quadrant_boxes(h, w, grid_size)

    for idx, (y1, y2, x1, x2) in enumerate(boxes):
        r, c = divmod(idx, grid_size)
        cv2.rectangle(canvas, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (255, 255, 255), 1)
        label = f"Q({r},{c})"
        cv2.putText(
            canvas,
            label,
            (x1 + 4, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 4, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas
