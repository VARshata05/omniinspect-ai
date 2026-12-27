"""Automatic image-condition correction before inference for OmniInspect-AI.

Implements artifact-capped optical repairs for mild and moderate degradations:
1. Low brightness or glare: gamma correction derived from measured brightness.
2. Low contrast: CLAHE applied on the L channel in LAB color space.
3. Focus blur: unsharp masking with strength scaled by measured Laplacian variance.

Severe degradations bypass correction completely and route directly to REVIEW.
Post-correction safety guards verify nominal condition recovery, non-increased
PatchCore embedding manifold distance, and structural/histogram similarity.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml
from skimage.metrics import structural_similarity as skimage_ssim

from src.feature_table import extract_condition_features

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_CONDITION_CORRECTION_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "nominal_ranges": {
        "min_brightness": 0.45,
        "max_brightness": 0.80,
        "min_contrast": 0.25,
        "min_blur_laplacian_var": 8.0,
    },
    "severity_cutoffs": {
        "min_brightness": 0.25,
        "max_brightness": 0.85,
        "min_contrast": 0.12,
        "min_blur_laplacian_var": 1.5,
        "max_embedding_distance_ratio": 3.5,
    },
    "gamma": {
        "target_brightness": 0.54,
        "min_gamma": 0.65,
        "max_gamma": 1.75,
    },
    "clahe": {
        "clip_limit": 1.5,
        "max_clip_limit": 2.0,
        "tile_grid_size": [8, 8],
    },
    "sharpen": {
        "target_blur_laplacian_var": 30.0,
        "max_strength": 0.80,
        "kernel_size": 5,
    },
    "safety": {
        "min_ssim": 0.60,
        "max_hist_distance": 0.55,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_condition_correction_config(
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load the `condition_correction` section from YAML config with defaults."""
    target = Path(config_path) if config_path else (_REPO_ROOT / "configs" / "config.yaml")
    if not target.exists():
        return copy.deepcopy(DEFAULT_CONDITION_CORRECTION_CONFIG)

    with open(target, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("condition_correction", {}) or {}
    return _deep_merge(DEFAULT_CONDITION_CORRECTION_CONFIG, section)


class ConditionCorrector:
    """Bounded optical condition corrector with severity gating and safety guards."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize ConditionCorrector from config dict or default YAML."""
        if config is None:
            self.cfg = load_condition_correction_config()
        elif "condition_correction" in config:
            self.cfg = _deep_merge(DEFAULT_CONDITION_CORRECTION_CONFIG, config["condition_correction"])
        else:
            self.cfg = _deep_merge(DEFAULT_CONDITION_CORRECTION_CONFIG, config)

        self.enabled: bool = bool(self.cfg.get("enabled", False))
        self.nominal_ranges: Dict[str, float] = {
            k: float(v) for k, v in self.cfg["nominal_ranges"].items()
        }
        self.severity_cutoffs: Dict[str, float] = {
            k: float(v) for k, v in self.cfg["severity_cutoffs"].items()
        }
        self.gamma_cfg: Dict[str, float] = {
            k: float(v) for k, v in self.cfg["gamma"].items()
        }
        self.clahe_cfg: Dict[str, Any] = dict(self.cfg["clahe"])
        self.sharpen_cfg: Dict[str, Any] = dict(self.cfg["sharpen"])
        self.safety_cfg: Dict[str, float] = {
            k: float(v) for k, v in self.cfg["safety"].items()
        }

    def is_nominal(self, conditions: Dict[str, float]) -> bool:
        """Return True iff measured optical conditions fall within nominal bounds."""
        b = float(conditions.get("cond_mean_brightness", 0.5))
        c = float(conditions.get("cond_contrast", 0.2))
        blur = float(conditions.get("cond_blur_laplacian_var", 100.0))

        return (
            self.nominal_ranges["min_brightness"] <= b <= self.nominal_ranges["max_brightness"]
            and c >= self.nominal_ranges["min_contrast"]
            and blur >= self.nominal_ranges["min_blur_laplacian_var"]
        )

    def classify_severity(
        self,
        conditions: Dict[str, float],
        embedding_distance: Optional[float] = None,
        embedding_cutoff: Optional[float] = None,
    ) -> str:
        """Classify optical degradation into 'nominal', 'mild', 'moderate', or 'severe'.

        Severe cases must bypass correction and route directly to REVIEW.
        """
        b = float(conditions.get("cond_mean_brightness", 0.5))
        c = float(conditions.get("cond_contrast", 0.2))
        blur = float(conditions.get("cond_blur_laplacian_var", 100.0))

        # 1. Severe cutoffs (e.g., Level 4 darkening, extreme glare, extreme blur/contrast/OOD)
        if (
            b < self.severity_cutoffs["min_brightness"]
            or b > self.severity_cutoffs["max_brightness"]
            or c < self.severity_cutoffs["min_contrast"]
            or blur < self.severity_cutoffs["min_blur_laplacian_var"]
        ):
            return "severe"

        if (
            embedding_distance is not None
            and embedding_cutoff is not None
            and math.isfinite(embedding_cutoff)
            and embedding_cutoff > 0.0
        ):
            max_emb = embedding_cutoff * self.severity_cutoffs["max_embedding_distance_ratio"]
            if embedding_distance > max_emb:
                return "severe"

        # 2. Nominal check
        if self.is_nominal(conditions):
            return "nominal"

        # 3. Mild vs moderate based on normalized excursion toward severe cutoffs
        excursions: List[float] = []
        if b < self.nominal_ranges["min_brightness"]:
            denom = max(1e-6, self.nominal_ranges["min_brightness"] - self.severity_cutoffs["min_brightness"])
            excursions.append((self.nominal_ranges["min_brightness"] - b) / denom)
        elif b > self.nominal_ranges["max_brightness"]:
            denom = max(1e-6, self.severity_cutoffs["max_brightness"] - self.nominal_ranges["max_brightness"])
            excursions.append((b - self.nominal_ranges["max_brightness"]) / denom)

        if c < self.nominal_ranges["min_contrast"]:
            denom = max(1e-6, self.nominal_ranges["min_contrast"] - self.severity_cutoffs["min_contrast"])
            excursions.append((self.nominal_ranges["min_contrast"] - c) / denom)

        if blur < self.nominal_ranges["min_blur_laplacian_var"]:
            denom = max(1e-6, self.nominal_ranges["min_blur_laplacian_var"] - self.severity_cutoffs["min_blur_laplacian_var"])
            excursions.append((self.nominal_ranges["min_blur_laplacian_var"] - blur) / denom)

        max_exc = max(excursions) if excursions else 0.0
        if max_exc >= 0.5 or len(excursions) >= 2:
            return "moderate"
        return "mild"

    def _apply_gamma(self, image: np.ndarray, measured_brightness: float) -> Tuple[np.ndarray, float]:
        """Apply clamped gamma correction derived from measured brightness."""
        target = float(np.clip(self.gamma_cfg["target_brightness"], 0.05, 0.95))
        b_clamped = float(np.clip(measured_brightness, 0.02, 0.98))
        raw_gamma = math.log(b_clamped) / math.log(target)
        g = float(np.clip(raw_gamma, self.gamma_cfg["min_gamma"], self.gamma_cfg["max_gamma"]))

        if abs(g - 1.0) < 1e-3:
            return image.copy(), 1.0

        inv_gamma = 1.0 / g
        lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)],
            dtype=np.float32,
        ).clip(0.0, 255.0).astype(np.uint8)
        return cv2.LUT(image, lut), g

    def _apply_clahe(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply bounded CLAHE on the L channel in LAB color space."""
        clip_limit = min(
            float(self.clahe_cfg.get("clip_limit", 1.5)),
            float(self.clahe_cfg.get("max_clip_limit", 2.0)),
        )
        clip_limit = max(0.1, clip_limit)
        tile_size = tuple(int(x) for x in self.clahe_cfg.get("tile_grid_size", [8, 8]))

        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge([l_eq, a_ch, b_ch])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB), clip_limit

    def _apply_unsharp_mask(self, image: np.ndarray, blur_var: float) -> Tuple[np.ndarray, float]:
        """Apply capped unsharp masking with strength scaled by blur deficit."""
        target_blur = max(1e-6, float(self.sharpen_cfg.get("target_blur_laplacian_var", 30.0)))
        max_strength = float(self.sharpen_cfg.get("max_strength", 0.80))
        ksize = int(self.sharpen_cfg.get("kernel_size", 5))
        if ksize % 2 == 0:
            ksize += 1
        ksize = max(3, ksize)

        deficit = max(0.0, (target_blur - float(blur_var)) / target_blur)
        strength = float(np.clip(deficit * max_strength, 0.0, max_strength))
        if strength <= 1e-3:
            return image.copy(), 0.0

        blurred = cv2.GaussianBlur(image, (ksize, ksize), sigmaX=1.0)
        sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0.0)
        return np.clip(sharpened, 0, 255).astype(np.uint8), strength

    def correct(
        self,
        image: np.ndarray,
        conditions: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Apply only needed optical corrections within configured strength caps.

        Args:
            image: uint8 RGB numpy array of shape (H, W, 3).
            conditions: Optional pre-computed condition dict from
                        `extract_condition_features(image)`. Computed if None.

        Returns:
            Tuple of `(corrected_image, applied_steps)`.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected RGB image of shape (H, W, 3).")

        work = image.astype(np.uint8, copy=True)
        cond = dict(conditions) if conditions is not None else extract_condition_features(work)
        applied_steps: List[str] = []

        # 1. Brightness / glare -> gamma correction
        b = float(cond.get("cond_mean_brightness", 0.5))
        if b < self.nominal_ranges["min_brightness"] or b > self.nominal_ranges["max_brightness"]:
            work, g_used = self._apply_gamma(work, b)
            if abs(g_used - 1.0) >= 1e-3:
                applied_steps.append(f"gamma(g={g_used:.3f})")
                cond = extract_condition_features(work)

        # 2. Low contrast -> CLAHE on L channel in LAB space
        c = float(cond.get("cond_contrast", 0.2))
        if c < self.nominal_ranges["min_contrast"]:
            work, clip_used = self._apply_clahe(work)
            applied_steps.append(f"clahe(clip={clip_used:.2f})")
            cond = extract_condition_features(work)

        # 3. Blur -> unsharp masking scaled by measured Laplacian variance
        blur_var = float(cond.get("cond_blur_laplacian_var", 100.0))
        if blur_var < self.nominal_ranges["min_blur_laplacian_var"]:
            work, strength_used = self._apply_unsharp_mask(work, blur_var)
            if strength_used > 1e-3:
                applied_steps.append(f"unsharp_mask(strength={strength_used:.3f})")

        return work, applied_steps

    def check_similarity(
        self,
        original: np.ndarray,
        corrected: np.ndarray,
    ) -> Dict[str, Any]:
        """Verify corrected image did not diverge excessively from original."""
        gray_orig = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        gray_corr = cv2.cvtColor(corrected, cv2.COLOR_RGB2GRAY)

        ssim_val = float(skimage_ssim(gray_orig, gray_corr, data_range=255))

        hist_orig = cv2.calcHist([gray_orig], [0], None, [64], [0, 256])
        hist_corr = cv2.calcHist([gray_corr], [0], None, [64], [0, 256])
        cv2.normalize(hist_orig, hist_orig, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        cv2.normalize(hist_corr, hist_corr, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        hist_dist = float(cv2.compareHist(hist_orig, hist_corr, cv2.HISTCMP_BHATTACHARYYA))

        min_ssim = self.safety_cfg["min_ssim"]
        max_hist = self.safety_cfg["max_hist_distance"]
        passed = bool(ssim_val >= min_ssim and hist_dist <= max_hist)

        return {
            "ssim": ssim_val,
            "hist_distance": hist_dist,
            "min_ssim": min_ssim,
            "max_hist_distance": max_hist,
            "passed": passed,
        }


def correct(
    image: np.ndarray,
    conditions: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Functional wrapper for bounded image-condition correction.

    Args:
        image: uint8 RGB image array of shape (H, W, 3).
        conditions: Optical condition dictionary from `extract_condition_features`.
        config: Optional `condition_correction` config dict.

    Returns:
        Tuple of `(corrected_image, applied_steps)`.
    """
    return ConditionCorrector(config=config).correct(image, conditions)
