"""Illumination shift transformations for OmniInspect-AI.

Backward-compatibility module forwarding to src.shifts.
"""

from src.shifts import (
    apply_shift,
    apply_gamma,
    adjust_brightness_contrast,
    adjust_color_temperature,
    brightness,
    contrast,
    gamma,
    gaussian_blur,
    gaussian_noise,
    uneven_illumination,
    get_shift_config,
)

__all__ = [
    "apply_shift",
    "apply_gamma",
    "adjust_brightness_contrast",
    "adjust_color_temperature",
    "brightness",
    "contrast",
    "gamma",
    "gaussian_blur",
    "gaussian_noise",
    "uneven_illumination",
    "get_shift_config",
]
