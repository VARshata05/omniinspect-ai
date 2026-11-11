"""Tests for deterministic illumination shifts module (src/shifts.py).

Verifies:
- Level 0 identity invariant across all shifts: np.array_equal(apply_shift(img, name, 0), img)
- Deterministic behavior and reproducible seeds
- Dual invocation styles: fn(image, param) vs fn(param)(image)
- Monotonic shift severities defined in configs/config.yaml
- Shape, dtype, and valid range [0, 255] preservation
- Error handling for invalid parameters
"""

import numpy as np
import pytest

from src.shifts import (
    brightness,
    contrast,
    gamma,
    gaussian_blur,
    gaussian_noise,
    uneven_illumination,
    apply_shift,
    get_shift_config,
)


@pytest.fixture
def sample_rgb_image() -> np.ndarray:
    """Fixture providing a deterministic non-uniform RGB test image."""
    h, w = 64, 64
    y, x = np.mgrid[:h, :w]
    r = np.clip(100 + 30 * np.sin(x / 5.0), 0, 255).astype(np.uint8)
    g = np.clip(120 + 30 * np.cos(y / 5.0), 0, 255).astype(np.uint8)
    b = np.clip(140 + 20 * np.sin((x + y) / 8.0), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def test_level_0_identity_invariant_all_shifts(sample_rgb_image: np.ndarray) -> None:
    """Verify that Level 0 returns the identical image array for all shifts."""
    cfg = get_shift_config()
    shift_names = list(cfg["shifts"]["severity_levels"].keys())

    for name in shift_names:
        result = apply_shift(sample_rgb_image, name=name, level=0, seed=42)
        assert np.array_equal(
            result, sample_rgb_image
        ), f"Level 0 for shift '{name}' failed identity invariant!"
        assert result.dtype == sample_rgb_image.dtype
        assert result.shape == sample_rgb_image.shape


def test_brightness_deterministic_and_curried(sample_rgb_image: np.ndarray) -> None:
    """Test brightness adjustments with direct, curried, and neutral factors."""
    # Neutral factor = 1.0 must be identical
    neutral = brightness(sample_rgb_image, factor=1.0)
    assert np.array_equal(neutral, sample_rgb_image)

    # Direct invocation
    dimmed = brightness(sample_rgb_image, factor=0.5)
    assert dimmed.mean() < sample_rgb_image.mean()

    brightened = brightness(sample_rgb_image, factor=1.5)
    assert brightened.mean() > sample_rgb_image.mean()

    # Curried functional invocation
    transform_dim = brightness(factor=0.5)
    dimmed_curried = transform_dim(sample_rgb_image)
    assert np.array_equal(dimmed, dimmed_curried)

    # Positional float factory: brightness(0.5)(img)
    dimmed_pos = brightness(0.5)(sample_rgb_image)
    assert np.array_equal(dimmed, dimmed_pos)


def test_contrast_deterministic(sample_rgb_image: np.ndarray) -> None:
    """Test contrast reduction and enhancement around midpoint 128."""
    neutral = contrast(sample_rgb_image, factor=1.0)
    assert np.array_equal(neutral, sample_rgb_image)

    low_contrast = contrast(sample_rgb_image, factor=0.4)
    assert low_contrast.std() < sample_rgb_image.std()

    high_contrast = contrast(sample_rgb_image, factor=1.6)
    assert high_contrast.std() > sample_rgb_image.std()

    # Curried invocation
    low_contrast_curried = contrast(factor=0.4)(sample_rgb_image)
    assert np.array_equal(low_contrast, low_contrast_curried)


def test_gamma_deterministic(sample_rgb_image: np.ndarray) -> None:
    """Test gamma power-law correction."""
    neutral = gamma(sample_rgb_image, g=1.0)
    assert np.array_equal(neutral, sample_rgb_image)

    dark = gamma(sample_rgb_image, g=0.5)
    assert dark.mean() < sample_rgb_image.mean()

    bright = gamma(sample_rgb_image, g=1.8)
    assert bright.mean() > sample_rgb_image.mean()

    # Invalid non-positive gamma should raise ValueError
    with pytest.raises(ValueError, match="Gamma g must be strictly positive"):
        gamma(sample_rgb_image, g=0.0)

    with pytest.raises(ValueError):
        gamma(sample_rgb_image, g=-1.5)


def test_gaussian_blur_deterministic(sample_rgb_image: np.ndarray) -> None:
    """Test Gaussian blur smoothing."""
    neutral = gaussian_blur(sample_rgb_image, sigma=0.0)
    assert np.array_equal(neutral, sample_rgb_image)

    blurred_mild = gaussian_blur(sample_rgb_image, sigma=1.0)
    blurred_heavy = gaussian_blur(sample_rgb_image, sigma=3.5)

    assert blurred_mild.shape == sample_rgb_image.shape
    assert blurred_heavy.shape == sample_rgb_image.shape

    # Higher blur should reduce high-frequency variation (Laplacian variance)
    import cv2
    lap_orig = cv2.Laplacian(sample_rgb_image, cv2.CV_64F).var()
    lap_mild = cv2.Laplacian(blurred_mild, cv2.CV_64F).var()
    lap_heavy = cv2.Laplacian(blurred_heavy, cv2.CV_64F).var()

    assert lap_mild < lap_orig
    assert lap_heavy < lap_mild


def test_gaussian_noise_determinism_and_seeding(sample_rgb_image: np.ndarray) -> None:
    """Verify reproducible noise generation under fixed seeds."""
    neutral = gaussian_noise(sample_rgb_image, std=0.0)
    assert np.array_equal(neutral, sample_rgb_image)

    noisy1 = gaussian_noise(sample_rgb_image, std=16.0, seed=42)
    noisy2 = gaussian_noise(sample_rgb_image, std=16.0, seed=42)
    different_seed = gaussian_noise(sample_rgb_image, std=16.0, seed=99)

    # Identical seed must yield exact same array
    assert np.array_equal(noisy1, noisy2)
    # Different seed must yield distinct noise
    assert not np.array_equal(noisy1, different_seed)

    # Error magnitude should scale with std
    diff_mild = np.abs(gaussian_noise(sample_rgb_image, std=8.0, seed=42).astype(float) - sample_rgb_image).mean()
    diff_heavy = np.abs(gaussian_noise(sample_rgb_image, std=32.0, seed=42).astype(float) - sample_rgb_image).mean()
    assert diff_heavy > diff_mild


def test_uneven_illumination_directions(sample_rgb_image: np.ndarray) -> None:
    """Test spatial gradient illumination in all supported directions."""
    neutral = uneven_illumination(sample_rgb_image, strength=0.0)
    assert np.array_equal(neutral, sample_rgb_image)

    directions = [
        "left_to_right",
        "right_to_left",
        "top_to_bottom",
        "bottom_to_top",
        "radial",
        "diagonal",
    ]

    for d in directions:
        shifted = uneven_illumination(sample_rgb_image, direction=d, strength=0.5)
        assert shifted.shape == sample_rgb_image.shape
        assert shifted.dtype == np.uint8
        assert not np.array_equal(shifted, sample_rgb_image)

    # Invalid direction should raise ValueError
    with pytest.raises(ValueError, match="Unsupported uneven illumination direction"):
        uneven_illumination(sample_rgb_image, direction="zigzag", strength=0.5)


def test_severity_levels_monotonic_deviation(sample_rgb_image: np.ndarray) -> None:
    """Verify that higher severity levels from config produce monotonically larger MSE."""
    cfg = get_shift_config()
    severity_table = cfg["shifts"]["severity_levels"]

    for name in ["brightness", "contrast", "gamma", "gaussian_blur", "gaussian_noise", "uneven_illumination"]:
        levels = sorted([int(k) for k in severity_table[name].keys()])
        prev_mse = -1.0

        for lvl in levels:
            out = apply_shift(sample_rgb_image, name=name, level=lvl, seed=42)
            mse = np.mean((out.astype(np.float64) - sample_rgb_image.astype(np.float64)) ** 2)

            if lvl == 0:
                assert mse == 0.0, f"Level 0 for {name} must have 0.0 MSE"
            else:
                assert mse > prev_mse, f"Level {lvl} MSE ({mse:.4f}) should exceed previous level MSE ({prev_mse:.4f}) for {name}"
            prev_mse = mse


def test_apply_shift_legacy_dict_and_errors(sample_rgb_image: np.ndarray) -> None:
    """Test backward compatibility with dict params and validation errors."""
    legacy_params = {
        "brightness_factor": 0.8,
        "contrast_factor": 0.9,
        "gamma": 0.85,
        "color_temp_kelvin": 6500,
    }
    shifted = apply_shift(sample_rgb_image, legacy_params)
    assert shifted.shape == sample_rgb_image.shape
    assert shifted.dtype == np.uint8

    # Unknown shift name raises ValueError
    with pytest.raises(ValueError, match="Unknown shift name"):
        apply_shift(sample_rgb_image, name="nonexistent_shift", level=2)

    # Undefined level raises ValueError
    with pytest.raises(ValueError, match="not defined for shift"):
        apply_shift(sample_rgb_image, name="brightness", level=999)

