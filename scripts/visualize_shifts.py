"""Visualization script for deterministic illumination shifts in OmniInspect-AI.

Generates a grid figure showing a sample inspection image subjected to every shift
transformation across all severity levels defined in configs/config.yaml.
Saves output figure to results/shifts_grid.png.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure matplotlib uses a writable cache directory within the workspace
os.environ.setdefault("MPLCONFIGDIR", str((_REPO_ROOT / "results" / ".matplotlib").resolve()))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.shifts import apply_shift, get_shift_config


def create_synthetic_target_image(height: int = 224, width: int = 224) -> np.ndarray:
    """Create a rich synthetic target image if no dataset image is available.

    Args:
        height: Image height.
        width: Image width.

    Returns:
        RGB uint8 image array (H, W, 3).
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Background gradient
    for y in range(height):
        val = int(120 + 40 * np.sin(2 * np.pi * y / height))
        img[y, :, :] = [val, int(val * 0.95), int(val * 1.05)]

    # Draw geometric inspection features
    cv2.circle(img, (width // 2, height // 2), 60, (200, 210, 220), -1)
    cv2.circle(img, (width // 2, height // 2), 45, (80, 90, 110), 3)
    cv2.rectangle(img, (width // 4, height // 4), (width * 3 // 4, height * 3 // 4), (160, 170, 180), 2)
    cv2.putText(
        img,
        "OMNI",
        (width // 2 - 38, height // 2 + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return img


def load_target_image(image_path: Optional[str] = None) -> np.ndarray:
    """Load target image from path or find first available MVTec image.

    Args:
        image_path: Optional specific path to image.

    Returns:
        RGB uint8 image array.
    """
    if image_path and Path(image_path).exists():
        bgr = cv2.imread(str(image_path))
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Search for an existing dataset image
    candidate_patterns = [
        "data/mvtec/bottle/train/good/*.png",
        "data/mvtec/tile/train/good/*.png",
        "data/mvtec/hazelnut/train/good/*.png",
        "data/mvtec/**/*.png",
    ]
    for pattern in candidate_patterns:
        matches = list(Path(".").glob(pattern))
        # Filter out masks
        valid = [m for m in matches if "mask" not in m.name]
        if valid:
            bgr = cv2.imread(str(valid[0]))
            if bgr is not None:
                print(f"[visualize_shifts] Using dataset image: {valid[0]}")
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    print("[visualize_shifts] No image file found, generating synthetic inspection target.")
    return create_synthetic_target_image()


def generate_shifts_grid(
    image: np.ndarray,
    config: Dict,
    output_path: Path,
    seed: int = 42,
) -> Path:
    """Generate and save grid of images under all shifts and severity levels.

    Args:
        image: Source RGB uint8 image array.
        config: Parsed configuration dictionary.
        output_path: Destination path for the saved grid PNG.
        seed: Random seed for stochastic shifts.

    Returns:
        Path to the saved figure.
    """
    severity_table = config.get("shifts", {}).get("severity_levels", {})
    if not severity_table:
        raise ValueError("No 'shifts.severity_levels' found in configuration.")

    shift_names = list(severity_table.keys())
    # Determine levels (sorted)
    sample_levels = sorted([int(k) for k in severity_table[shift_names[0]].keys()])
    num_rows = len(shift_names)
    num_cols = len(sample_levels)

    fig, axes = plt.subplots(
        nrows=num_rows,
        ncols=num_cols,
        figsize=(num_cols * 3.0, num_rows * 3.0),
        dpi=150,
    )

    level_descriptions = {
        0: "Level 0 (Identical)",
        1: "Level 1 (Mild)",
        2: "Level 2 (Moderate)",
        3: "Level 3 (Severe)",
        4: "Level 4 (Extreme)",
    }

    print(f"\n[visualize_shifts] Rendering {num_rows}x{num_cols} grid ({num_rows} shifts, {num_cols} levels)...")

    for r_idx, shift_name in enumerate(shift_names):
        level_map = severity_table[shift_name]
        for c_idx, level in enumerate(sample_levels):
            ax = axes[r_idx, c_idx] if num_rows > 1 else axes[c_idx]

            shifted_img = apply_shift(image, shift_name, level=level, seed=seed)

            ax.imshow(shifted_img)
            ax.set_xticks([])
            ax.set_yticks([])

            # Column header on first row
            if r_idx == 0:
                header = level_descriptions.get(level, f"Level {level}")
                ax.set_title(header, fontsize=12, fontweight="bold", pad=8)

            # Row label on first column
            if c_idx == 0:
                clean_name = shift_name.replace("_", " ").title()
                ax.set_ylabel(clean_name, fontsize=11, fontweight="bold", labelpad=8)

            # Parameter annotation caption below each subplot
            params = level_map.get(level) or level_map.get(str(level), {})
            caption_parts = []
            for k, v in params.items():
                if isinstance(v, float):
                    caption_parts.append(f"{k}={v:.2f}")
                else:
                    caption_parts.append(f"{k}={v}")
            caption = ", ".join(caption_parts) if caption_parts else "identity"
            ax.set_xlabel(caption, fontsize=9, color="#333333", labelpad=4)

    plt.suptitle("OmniInspect-AI: Deterministic Illumination Shift Profiles", fontsize=15, fontweight="bold", y=0.995)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"[visualize_shifts] Successfully saved grid figure to: {output_path.resolve()}\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render deterministic illumination shifts grid figure.")
    parser.add_argument("--image", type=str, default=None, help="Path to input image.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml.")
    parser.add_argument("--output", type=str, default="results/shifts_grid.png", help="Output path for figure.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic noise.")
    args = parser.parse_args()

    cfg = get_shift_config(args.config)
    img = load_target_image(args.image)
    out_path = Path(args.output)
    generate_shifts_grid(img, cfg, out_path, seed=args.seed)


if __name__ == "__main__":
    main()
