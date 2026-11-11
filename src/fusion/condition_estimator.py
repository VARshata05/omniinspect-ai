"""Environmental condition estimator for OmniInspect-AI.

Extracts illumination, contrast, saturation, and optical quality indicators
from incoming images to determine condition uncertainty and adjust branch weighting.
"""

from typing import Dict, Any
import numpy as np


class ConditionEstimator:
    """Estimates lighting quality and illumination shifts from image statistics."""

    def __init__(
        self,
        nominal_brightness: float = 0.50,
        nominal_contrast: float = 0.20,
    ) -> None:
        """Initialize ConditionEstimator.

        Args:
            nominal_brightness: Expected normalized luminance under calibrated lighting [0, 1].
            nominal_contrast: Expected normalized contrast (std dev of luminance) [0, 1].
        """
        self.nominal_brightness = nominal_brightness
        self.nominal_contrast = nominal_contrast

    def estimate(self, image: np.ndarray) -> Dict[str, float]:
        """Estimate condition metrics from uint8 or float image.

        Args:
            image: Image array of shape (H, W, 3) or (H, W).

        Returns:
            Dictionary containing:
                - 'mean_brightness': Mean luminance normalized in [0, 1].
                - 'contrast': Standard deviation of luminance in [0, 1].
                - 'underexposure_ratio': Fraction of dark pixels (< 0.05).
                - 'overexposure_ratio': Fraction of saturated pixels (> 0.95).
                - 'condition_uncertainty': Overall distance score from nominal [0, 1].
        """
        img_arr = image.astype(np.float32)
        if img_arr.max() > 1.0:
            img_arr = img_arr / 255.0

        if img_arr.ndim == 3 and img_arr.shape[-1] >= 3:
            # Standard perceptual luminance (Rec. 601 / 709)
            luminance = 0.299 * img_arr[..., 0] + 0.587 * img_arr[..., 1] + 0.114 * img_arr[..., 2]
        else:
            luminance = img_arr

        mean_b = float(np.mean(luminance))
        contrast = float(np.std(luminance))
        underexposed = float(np.mean(luminance < 0.05))
        overexposed = float(np.mean(luminance > 0.95))

        # Deviation penalty from nominal baseline
        b_dev = abs(mean_b - self.nominal_brightness) / max(self.nominal_brightness, 1.0 - self.nominal_brightness)
        c_dev = abs(contrast - self.nominal_contrast) / max(self.nominal_contrast, 0.5)

        # Composite uncertainty score bounded in [0, 1]
        uncertainty = 0.5 * b_dev + 0.3 * (underexposed + overexposed) + 0.2 * c_dev
        uncertainty = float(np.clip(uncertainty, 0.0, 1.0))

        return {
            "mean_brightness": mean_b,
            "contrast": contrast,
            "underexposure_ratio": underexposed,
            "overexposure_ratio": overexposed,
            "condition_uncertainty": uncertainty,
        }

