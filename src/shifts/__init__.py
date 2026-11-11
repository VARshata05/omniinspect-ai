"""Illumination and synthetic shift simulation module.

Loads and re-exports all deterministic shift functions from src/shifts.py.
"""

import importlib.util
from pathlib import Path

# Load implementation from src/shifts.py
_shifts_path = Path(__file__).resolve().parent.parent / "shifts.py"
_spec = importlib.util.spec_from_file_location("_shifts_impl", _shifts_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Re-export all public attributes
for _k, _v in _mod.__dict__.items():
    if not _k.startswith("_"):
        globals()[_k] = _v

__all__ = [
    "brightness",
    "contrast",
    "gamma",
    "gaussian_blur",
    "gaussian_noise",
    "uneven_illumination",
    "adjust_color_temperature",
    "adjust_brightness_contrast",
    "apply_gamma",
    "apply_shift",
    "get_shift_config",
]
