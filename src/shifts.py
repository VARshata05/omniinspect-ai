"""Deterministic illumination and synthetic shift transformations for OmniInspect-AI.

Provides deterministic simulation of illumination variations:
- brightness(factor)
- contrast(factor)
- gamma(g)
- gaussian_blur(sigma)
- gaussian_noise(std)
- uneven_illumination(direction, strength)

Configurable via `configs/config.yaml` with discrete severity levels (Level 0 = identical image).
"""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union
import cv2
import numpy as np
import yaml

_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def get_shift_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load and cache the configuration YAML for shifts.

    Args:
        config_path: Optional explicit path to config.yaml. Defaults to configs/config.yaml.

    Returns:
        Dictionary with shift configuration.
    """
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and config_path is None:
        return _CONFIG_CACHE

    target_path = Path(config_path) if config_path else Path("configs/config.yaml")
    if not target_path.exists():
        # Fallback search from current working directory or parents
        found = list(Path(".").glob("**/configs/config.yaml"))
        if found:
            target_path = found[0]

    if target_path.exists():
        with open(target_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            if config_path is None:
                _CONFIG_CACHE = cfg
            return cfg
    return {}


def brightness(
    image: Optional[np.ndarray] = None,
    factor: float = 1.0,
) -> Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Adjust image brightness deterministically by a scaling factor.

    Supports dual invocation styles:
    - Direct: `brightness(image, factor=0.8)` -> np.ndarray
    - Functional/Curried: `brightness(factor=0.8)(image)` or `brightness(0.8)(image)` -> np.ndarray

    Args:
        image: Optional input image array (uint8). If omitted or float, returns a callable.
        factor: Multiplier for image intensities. 1.0 is identity.

    Returns:
        Transformed image or a callable transform.
    """
    if image is None:
        return lambda img: brightness(img, factor=factor)
    if isinstance(image, (int, float)):
        f = float(image)
        return lambda img: brightness(img, factor=f)

    if factor == 1.0:
        return image.copy()

    img_float = image.astype(np.float32)
    adjusted = np.clip(img_float * factor, 0.0, 255.0)
    return adjusted.astype(image.dtype)


def contrast(
    image: Optional[np.ndarray] = None,
    factor: float = 1.0,
) -> Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Adjust image contrast deterministically around midpoint 128.0.

    Supports dual invocation styles:
    - Direct: `contrast(image, factor=0.8)` -> np.ndarray
    - Functional/Curried: `contrast(factor=0.8)(image)` or `contrast(0.8)(image)` -> np.ndarray

    Args:
        image: Optional input image array (uint8). If omitted or float, returns a callable.
        factor: Multiplier for contrast around mid-gray (128). 1.0 is identity.

    Returns:
        Transformed image or a callable transform.
    """
    if image is None:
        return lambda img: contrast(img, factor=factor)
    if isinstance(image, (int, float)):
        f = float(image)
        return lambda img: contrast(img, factor=f)

    if factor == 1.0:
        return image.copy()

    img_float = image.astype(np.float32)
    adjusted = (img_float - 128.0) * factor + 128.0
    adjusted = np.clip(adjusted, 0.0, 255.0)
    return adjusted.astype(image.dtype)


def gamma(
    image: Optional[np.ndarray] = None,
    g: float = 1.0,
) -> Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Apply deterministic gamma correction to an image.

    $I_{out} = 255 \times (I_{in} / 255.0)^{1 / g}$
    $g < 1.0$ darkens, $g > 1.0$ brightens, $g = 1.0$ is identity.

    Supports dual invocation styles:
    - Direct: `gamma(image, g=0.8)` -> np.ndarray
    - Functional/Curried: `gamma(g=0.8)(image)` or `gamma(0.8)(image)` -> np.ndarray

    Args:
        image: Optional input image array (uint8). If omitted or float, returns a callable.
        g: Positive gamma parameter. 1.0 is identity.

    Returns:
        Transformed image or a callable transform.
    """
    if image is None:
        return lambda img: gamma(img, g=g)
    if isinstance(image, (int, float)):
        val = float(image)
        return lambda img: gamma(img, g=val)

    if g <= 0.0:
        raise ValueError(f"Gamma g must be strictly positive, got {g}")
    if g == 1.0:
        return image.copy()

    inv_gamma = 1.0 / g
    table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def gaussian_blur(
    image: Optional[np.ndarray] = None,
    sigma: float = 0.0,
) -> Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Apply deterministic Gaussian blur to an image.

    Supports dual invocation styles:
    - Direct: `gaussian_blur(image, sigma=1.5)` -> np.ndarray
    - Functional/Curried: `gaussian_blur(sigma=1.5)(image)` or `gaussian_blur(1.5)(image)` -> np.ndarray

    Args:
        image: Optional input image array (uint8). If omitted or float, returns a callable.
        sigma: Standard deviation for Gaussian kernel. sigma <= 0.0 is identity.

    Returns:
        Transformed image or a callable transform.
    """
    if image is None:
        return lambda img: gaussian_blur(img, sigma=sigma)
    if isinstance(image, (int, float)):
        s = float(image)
        return lambda img: gaussian_blur(img, sigma=s)

    if sigma <= 0.0:
        return image.copy()

    return cv2.GaussianBlur(image, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))


def gaussian_noise(
    image: Optional[np.ndarray] = None,
    std: float = 0.0,
    seed: Optional[int] = 42,
) -> Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Add deterministic zero-mean Gaussian noise to an image.

    Supports dual invocation styles:
    - Direct: `gaussian_noise(image, std=16.0, seed=42)` -> np.ndarray
    - Functional/Curried: `gaussian_noise(std=16.0, seed=42)(image)` -> np.ndarray

    Args:
        image: Optional input image array (uint8). If omitted or float, returns a callable.
        std: Standard deviation of noise on [0, 255] scale. std <= 0.0 is identity.
        seed: Random seed ensuring deterministic noise pattern.

    Returns:
        Transformed image or a callable transform.
    """
    if image is None:
        return lambda img: gaussian_noise(img, std=std, seed=seed)
    if isinstance(image, (int, float)):
        s = float(image)
        return lambda img: gaussian_noise(img, std=s, seed=seed)

    if std <= 0.0:
        return image.copy()

    rng = np.random.default_rng(seed if seed is not None else 42)
    noise = rng.normal(loc=0.0, scale=float(std), size=image.shape).astype(np.float32)
    adjusted = np.clip(image.astype(np.float32) + noise, 0.0, 255.0)
    return adjusted.astype(image.dtype)


def uneven_illumination(
    image: Optional[np.ndarray] = None,
    direction: str = "left_to_right",
    strength: float = 0.0,
) -> Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Apply spatial gradient illumination shift (simulates directional lighting/vignetting).

    Supports dual invocation styles:
    - Direct: `uneven_illumination(image, direction='left_to_right', strength=0.5)` -> np.ndarray
    - Functional/Curried: `uneven_illumination(direction='left_to_right', strength=0.5)(image)` -> np.ndarray

    Args:
        image: Optional input image array (uint8). If omitted or string, returns a callable.
        direction: Direction of gradient ('left_to_right', 'right_to_left',
                   'top_to_bottom', 'bottom_to_top', 'radial', 'diagonal').
        strength: Gradient magnitude factor in [0.0, 1.0]. strength <= 0.0 is identity.

    Returns:
        Transformed image or a callable transform.
    """
    if image is None:
        return lambda img: uneven_illumination(img, direction=direction, strength=strength)
    if isinstance(image, str):
        dir_val = image
        return lambda img: uneven_illumination(img, direction=dir_val, strength=strength)

    if strength <= 0.0:
        return image.copy()

    h, w = image.shape[:2]
    d = direction.lower()

    if d == "left_to_right":
        grad = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        mask = np.tile(grad, (h, 1))
    elif d == "right_to_left":
        grad = np.linspace(1.0, -1.0, w, dtype=np.float32)
        mask = np.tile(grad, (h, 1))
    elif d == "top_to_bottom":
        grad = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        mask = np.tile(grad[:, None], (1, w))
    elif d == "bottom_to_top":
        grad = np.linspace(1.0, -1.0, h, dtype=np.float32)
        mask = np.tile(grad[:, None], (1, w))
    elif d == "diagonal":
        gy = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
        gx = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
        mask = gy + gx
    elif d in ("radial", "center"):
        y, x = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        r_norm = r / (np.sqrt(cx**2 + cy**2) + 1e-6)
        mask = 1.0 - 2.0 * r_norm
    else:
        raise ValueError(
            f"Unsupported uneven illumination direction: '{direction}'. "
            "Choose from: left_to_right, right_to_left, top_to_bottom, bottom_to_top, radial, diagonal."
        )

    multiplier = np.clip(1.0 + strength * mask, 0.0, None)
    if image.ndim == 3:
        multiplier = multiplier[:, :, None]

    adjusted = np.clip(image.astype(np.float32) * multiplier, 0.0, 255.0)
    return adjusted.astype(image.dtype)


def adjust_color_temperature(image: np.ndarray, kelvin: float = 6500.0) -> np.ndarray:
    """Adjust color temperature of an RGB image based on approximate Kelvin scale.

    Standard daylight is roughly 6500K. Lower values (<5000K) yield warm tints,
    while higher values (>7500K) yield cool tints.

    Args:
        image: Input RGB image array of shape (H, W, C) in uint8 [0, 255].
        kelvin: Target color temperature in Kelvin.

    Returns:
        Color-temperature-adjusted uint8 image array.
    """
    if kelvin == 6500.0:
        return image.copy()

    img_float = image.astype(np.float32)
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

    ref_r, ref_g, ref_b = 1.0, 0.99, 1.0
    scales = np.array([r_scale / ref_r, g_scale / ref_g, b_scale / ref_b], dtype=np.float32)
    adjusted = img_float * scales
    return np.clip(adjusted, 0.0, 255.0).astype(image.dtype)


def adjust_brightness_contrast(
    image: np.ndarray, brightness_factor: float = 1.0, contrast_factor: float = 1.0
) -> np.ndarray:
    """Convenience helper combining brightness and contrast adjustments.

    Args:
        image: Input uint8 image array.
        brightness_factor: Brightness multiplier.
        contrast_factor: Contrast multiplier.

    Returns:
        Adjusted uint8 image array.
    """
    out = image.copy()
    if contrast_factor != 1.0:
        out = contrast(out, factor=contrast_factor)
    if brightness_factor != 1.0:
        out = brightness(out, factor=brightness_factor)
    return out


def apply_gamma(image: np.ndarray, g: float) -> np.ndarray:
    """Legacy alias for gamma correction."""
    return gamma(image, g=g)


def apply_shift(
    image: np.ndarray,
    name: Union[str, Dict[str, Any]],
    level: int = 0,
    seed: Optional[int] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Apply a shift to an image using config-defined severity levels or parameters.

    Guarantee:
        Level 0 always returns the identical image unchanged:
        `np.array_equal(apply_shift(image, name, 0), image) == True`

    Args:
        image: Input uint8 image array of shape (H, W, C) or (H, W).
        name: Name of the shift ('brightness', 'contrast', 'gamma', 'gaussian_blur',
              'gaussian_noise', 'uneven_illumination'), or a legacy shift profile dictionary.
        level: Integer severity level (0 = identity clean, 1..4 = increasing severity).
        seed: Deterministic random seed for stochastic shifts like gaussian_noise.
        config_path: Optional path to config.yaml.

    Returns:
        Shifted uint8 image array with the same shape and dtype as input.
    """
    # Level 0 is strictly identity across all shifts
    if level == 0 and isinstance(name, str) and name != "clean":
        return image.copy()

    # Legacy support: name passed as a shift_params dictionary directly
    if isinstance(name, dict):
        shift_params = name
        out = image.copy()
        b_factor = shift_params.get("brightness_factor", 1.0)
        c_factor = shift_params.get("contrast_factor", 1.0)
        g_val = shift_params.get("gamma", 1.0)
        kelvin = shift_params.get("color_temp_kelvin", 6500.0)

        if c_factor != 1.0:
            out = contrast(out, factor=c_factor)
        if b_factor != 1.0:
            out = brightness(out, factor=b_factor)
        if g_val != 1.0:
            out = gamma(out, g=g_val)
        if kelvin != 6500.0:
            out = adjust_color_temperature(out, kelvin=kelvin)
        return out

    # String name lookup
    shift_name = str(name).lower()

    if shift_name == "clean" or level == 0:
        return image.copy()

    config = get_shift_config(config_path)

    # 1. Check severity_levels table from config
    severity_table = config.get("shifts", {}).get("severity_levels", {})
    if shift_name in severity_table:
        level_map = severity_table[shift_name]
        # Level keys in YAML might be int or str
        level_params = level_map.get(level) or level_map.get(str(level))
        if level_params is None:
            raise ValueError(
                f"Level {level} not defined for shift '{shift_name}'. "
                f"Available levels: {list(level_map.keys())}"
            )

        if shift_name == "brightness":
            return brightness(image, factor=float(level_params["factor"]))
        elif shift_name == "contrast":
            return contrast(image, factor=float(level_params["factor"]))
        elif shift_name == "gamma":
            return gamma(image, g=float(level_params["g"]))
        elif shift_name == "gaussian_blur":
            return gaussian_blur(image, sigma=float(level_params["sigma"]))
        elif shift_name == "gaussian_noise":
            noise_seed = seed if seed is not None else config.get("system", {}).get("seed", 42)
            return gaussian_noise(image, std=float(level_params["std"]), seed=noise_seed)
        elif shift_name == "uneven_illumination":
            direction = level_params.get("direction", "left_to_right")
            strength = float(level_params.get("strength", 0.0))
            return uneven_illumination(image, direction=direction, strength=strength)

    # 2. Check legacy scenario levels table
    scenario_table = config.get("shifts", {}).get("levels", {})
    if shift_name in scenario_table:
        return apply_shift(image, scenario_table[shift_name], level=1, seed=seed, config_path=config_path)

    raise ValueError(
        f"Unknown shift name: '{shift_name}'. "
        f"Available severity shifts: {list(severity_table.keys())}, "
        f"or scenario levels: {list(scenario_table.keys())}."
    )

