"""Illumination shift transformations for OmniInspect-AI.

Provides deterministic simulation of illumination variations (brightness, contrast,
gamma, and color temperature) to evaluate model robustness under distribution shift.
"""

from typing import Dict, Any, Union
import numpy as np


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction to a uint8 image array.

    Args:
        image: Input image array of shape (H, W, C) in uint8 [0, 255].
        gamma: Gamma factor. gamma < 1 darkens, gamma > 1 brightens.

    Returns:
        Gamma-corrected image as uint8 array.
    """
    if gamma <= 0.0:
        raise ValueError(f"Gamma must be positive, got {gamma}")
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)
    return table[image]


def adjust_brightness_contrast(
    image: np.ndarray, brightness_factor: float = 1.0, contrast_factor: float = 1.0
) -> np.ndarray:
    """Adjust brightness and contrast of a uint8 image array.

    Args:
        image: Input image array of shape (H, W, C) in uint8 [0, 255].
        brightness_factor: Multiplier for brightness. 1.0 is neutral.
        contrast_factor: Multiplier for contrast around midpoint 128.0.

    Returns:
        Adjusted uint8 image array clipped to [0, 255].
    """
    img_float = image.astype(np.float32)
    # Adjust contrast around mid-gray (128)
    adjusted = (img_float - 128.0) * contrast_factor + 128.0
    # Adjust brightness
    adjusted = adjusted * brightness_factor
    return np.clip(adjusted, 0.0, 255.0).astype(np.uint8)


def adjust_color_temperature(image: np.ndarray, kelvin: float = 6500.0) -> np.ndarray:
    """Adjust color temperature of an RGB image based on approximate Kelvin scale.

    Standard daylight is roughly 6500K. Lower values (<5000K) yield warm (amber/red) tints,
    while higher values (>7500K) yield cool (blue) tints.

    Args:
        image: Input RGB image array of shape (H, W, C) in uint8 [0, 255].
        kelvin: Target color temperature in Kelvin.

    Returns:
        Color-temperature-adjusted uint8 image array.
    """
    img_float = image.astype(np.float32)
    # Approximate RGB channel multipliers relative to 6500K neutral daylight
    temp = kelvin / 100.0
    if temp <= 66.0:
        r_scale = 1.0
        g_scale = np.clip((99.4708025861 * np.log(max(temp, 1.0)) - 161.1195681661) / 255.0, 0.0, 1.0)
        if temp <= 19.0:
            b_scale = 0.0
        else:
            b_scale = np.clip((138.5177312231 * np.log(temp - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0)
    else:
        r_scale = np.clip((329.698727446 * ((temp - 60.0) ** -0.1332047592)) / 255.0, 0.0, 1.0)
        g_scale = np.clip((288.1221695283 * ((temp - 60.0) ** -0.0755148492)) / 255.0, 0.0, 1.0)
        b_scale = 1.0

    # Normalize against 6500K reference so 6500K is neutral (1.0, 1.0, 1.0)
    ref_r, ref_g, ref_b = 1.0, 0.99, 1.0
    scales = np.array([r_scale / ref_r, g_scale / ref_g, b_scale / ref_b], dtype=np.float32)

    adjusted = img_float * scales
    return np.clip(adjusted, 0.0, 255.0).astype(np.uint8)


def apply_shift(image: np.ndarray, shift_params: Dict[str, Any]) -> np.ndarray:
    """Apply a complete shift configuration profile to an image.

    Args:
        image: Input RGB image array of shape (H, W, C) in uint8.
        shift_params: Dictionary with keys 'brightness_factor', 'contrast_factor',
                      'gamma', and 'color_temp_kelvin'.

    Returns:
        Shifted uint8 image.
    """
    out = image.copy()
    b_factor = shift_params.get("brightness_factor", 1.0)
    c_factor = shift_params.get("contrast_factor", 1.0)
    gamma = shift_params.get("gamma", 1.0)
    kelvin = shift_params.get("color_temp_kelvin", 6500.0)

    if b_factor != 1.0 or c_factor != 1.0:
        out = adjust_brightness_contrast(out, b_factor, c_factor)
    if gamma != 1.0:
        out = apply_gamma(out, gamma)
    if kelvin != 6500.0:
        out = adjust_color_temperature(out, kelvin)

    return out

