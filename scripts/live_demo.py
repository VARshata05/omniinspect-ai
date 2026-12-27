#!/usr/bin/env python3
"""OpenCV Live Demo for OmniInspect-AI Industrial Inspection.

Streams video from a live webcam, pre-recorded video file, or synthetic image sequence.
Processes every Nth frame through the condition-aware multimodal inspection pipeline,
overlaying:
- YOLO defect bounding boxes & confidence scores
- PatchCore localized anomaly heatmap
- Environmental condition telemetry (brightness, contrast, focus blur, manifold distance)
- Final triage badge (ACCEPT / REJECT / REVIEW) with plain-language rationale
- Real-time display FPS and measured inference latency / FPS

Acceptance requirement: Reports measured FPS honestly without unverified real-time claims.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

# Ensure project root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.app.inspector import InspectionPipeline, InspectionResult
from src.eval.latency import get_cpu_info


class FrameSource:
    """Unified wrapper around cv2.VideoCapture with automatic image/directory fallback."""

    def __init__(self, source: str, category: str = "bottle") -> None:
        self.source = source
        self.category = category
        self.cap: Optional[cv2.VideoCapture] = None
        self.image_files: List[Path] = []
        self.img_idx = 0
        self.is_video_capture = False

        # Check if source is integer camera index
        is_cam_idx = source.isdigit() or (source.startswith("-") and source[1:].isdigit())

        if is_cam_idx:
            cam_id = int(source)
            self.cap = cv2.VideoCapture(cam_id)
            if self.cap.isOpened():
                self.is_video_capture = True
            else:
                self.cap.release()
                self.cap = None

        if not self.is_video_capture:
            # Check if source is a video file
            src_path = Path(source)
            if src_path.is_file() and src_path.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                self.cap = cv2.VideoCapture(str(src_path))
                if self.cap.isOpened():
                    self.is_video_capture = True

        if not self.is_video_capture:
            # Fallback to image or directory of images
            src_path = Path(source)
            if src_path.is_dir():
                self.image_files = sorted(
                    list(src_path.glob("*.png")) + list(src_path.glob("*.jpg"))
                )
            elif src_path.is_file() and src_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                self.image_files = [src_path]
            else:
                # Default fallback: search category test dataset
                good_dir = _REPO_ROOT / "data" / "mvtec" / category / "test" / "good"
                defect_dirs = list((_REPO_ROOT / "data" / "mvtec" / category / "test").glob("*/"))
                sample_files = []
                if good_dir.exists():
                    sample_files.extend(sorted(good_dir.glob("*.png"))[:5])
                for d in defect_dirs:
                    if d.name != "good":
                        sample_files.extend(sorted(d.glob("*.png"))[:3])
                self.image_files = sample_files

            if not self.image_files:
                raise RuntimeError(
                    f"Could not open camera '{source}' and no sample images found for category '{category}'."
                )

    def is_opened(self) -> bool:
        if self.is_video_capture and self.cap is not None:
            return self.cap.isOpened()
        return len(self.image_files) > 0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.is_video_capture and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                # Loop video
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            return ret, frame
        else:
            if not self.image_files:
                return False, None
            file_path = self.image_files[self.img_idx % len(self.image_files)]
            self.img_idx += 1
            bgr = cv2.imread(str(file_path))
            return (bgr is not None), bgr

    def release(self) -> None:
        if self.is_video_capture and self.cap is not None:
            self.cap.release()


def render_inspection_hud(
    frame_bgr: np.ndarray,
    result: Optional[InspectionResult],
    display_fps: float,
    inference_ms: float,
    process_every_n: int,
    frame_num: int,
) -> np.ndarray:
    """Render comprehensive inspection HUD, boxes, heatmap, and telemetry onto frame."""
    canvas = frame_bgr.copy()
    H, W = canvas.shape[:2]

    # Overlay banner bar on top
    banner_height = 80
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (W, banner_height), (20, 24, 28), -1)
    cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)

    # Telemetry bar on bottom
    bottom_height = 40
    overlay_bot = canvas.copy()
    cv2.rectangle(overlay_bot, (0, H - bottom_height), (W, H), (20, 24, 28), -1)
    cv2.addWeighted(overlay_bot, 0.85, canvas, 0.15, 0, canvas)

    if result is None:
        cv2.putText(
            canvas,
            "INITIALIZING PIPELINE...",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),
            2,
        )
        return canvas

    # Draw YOLO Bounding Boxes
    for box, cls_name in zip(result.yolo_boxes, result.yolo_classes):
        if len(box) >= 4:
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 80, 255), 2)
            cv2.putText(
                canvas,
                f"DEFECT: {cls_name.upper()}",
                (x1, max(15, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 80, 255),
                2,
            )

    # Draw Decision Badge
    decision = result.decision.upper()
    if decision == "ACCEPT":
        badge_color = (60, 210, 60)   # Green
        badge_bg = (15, 70, 15)
    elif decision == "REJECT":
        badge_color = (60, 60, 240)   # Red
        badge_bg = (70, 15, 15)
    else:  # REVIEW
        badge_color = (40, 180, 255)  # Amber
        badge_bg = (70, 45, 10)

    # Draw badge box
    cv2.rectangle(canvas, (15, 12), (185, 68), badge_bg, -1)
    cv2.rectangle(canvas, (15, 12), (185, 68), badge_color, 2)
    cv2.putText(
        canvas,
        decision,
        (25, 52),
        cv2.FONT_HERSHEY_DUPLEX,
        1.1,
        badge_color,
        2,
    )

    # Decision rationale and confidence
    conf_pct = int(round(result.confidence * 100))
    cv2.putText(
        canvas,
        f"Confidence: {conf_pct}% | Fused Defect Score: {result.fused_score:.3f}",
        (200, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    # Truncate reason to fit width
    reason_text = result.reason
    if len(reason_text) > 65:
        reason_text = reason_text[:62] + "..."
    cv2.putText(
        canvas,
        reason_text,
        (200, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 220, 220),
        1,
    )

    # Draw PatchCore Heatmap Inset (Picture-in-Picture)
    if result.anomaly_heatmap_overlay is not None:
        inset_w = min(160, W // 4)
        inset_h = int(inset_w * (H / max(1, W)))
        inset_x = W - inset_w - 15
        inset_y = banner_height + 15

        # Convert RGB heatmap overlay to BGR
        heatmap_bgr = cv2.cvtColor(result.anomaly_heatmap_overlay, cv2.COLOR_RGB2BGR)
        resized_inset = cv2.resize(heatmap_bgr, (inset_w, inset_h))

        # Border
        cv2.rectangle(
            canvas,
            (inset_x - 2, inset_y - 2),
            (inset_x + inset_w + 2, inset_y + inset_h + 2),
            (255, 255, 255),
            1,
        )
        canvas[inset_y : inset_y + inset_h, inset_x : inset_x + inset_w] = resized_inset

        cv2.putText(
            canvas,
            "ANOMALY HEATMAP",
            (inset_x + 5, inset_y + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )

    # Bottom Telemetry Bar: Condition & FPS
    cond = result.condition_indicators
    bri = cond.get("cond_mean_brightness", 0.0)
    con = cond.get("cond_contrast", 0.0)
    blr = cond.get("cond_blur_laplacian", 0.0)
    emb = cond.get("embedding_distance", 0.0)

    inf_fps = (1000.0 / inference_ms) if inference_ms > 0 else 0.0

    hud_left = f"Condition: Lum={bri:.2f} | Con={con:.2f} | Blur={blr:.0f} | Dist={emb:.3f}"
    hud_right = (
        f"Display: {display_fps:.1f} FPS | Inspect: {inf_fps:.1f} FPS ({inference_ms:.1f} ms) | "
        f"Frame: {frame_num} (every {process_every_n})"
    )

    cv2.putText(
        canvas,
        hud_left,
        (15, H - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 200, 220),
        1,
    )

    # Right align FPS info
    (tw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(
        canvas,
        hud_right,
        (max(15, W - tw - 15), H - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (160, 240, 160),
        1,
    )

    return canvas


def run_live_demo(
    source: str = "0",
    category: str = "bottle",
    seed: int = 42,
    process_every_n: int = 3,
    t_low: float = 0.35,
    t_high: float = 0.65,
    embedding_cutoff: float = 0.065,
    max_frames: Optional[int] = None,
    output_path: Optional[str] = None,
    headless: bool = False,
) -> Dict[str, Any]:
    """Execute live video inspection loop.

    Returns summary metrics with honest measured FPS.
    """
    sys_info = get_cpu_info()
    print("=" * 80)
    print("OmniInspect-AI: Real-Time Live Inspection Demo")
    print("=" * 80)
    print(f"Host CPU Model      : {sys_info['cpu_model']} ({sys_info['logical_cores']} cores)")
    print(f"Target Category     : {category} (seed={seed})")
    print(f"Video Source        : {source}")
    print(f"Process Subsampling : Every {process_every_n} frame(s)")
    print(f"Thresholds          : t_low={t_low}, t_high={t_high}, cutoff={embedding_cutoff}")
    print(f"Headless Mode       : {headless}")

    # 1. Open Source
    frame_source = FrameSource(source=source, category=category)
    if not frame_source.is_opened():
        raise RuntimeError(f"Failed to open video source: {source}")

    # 2. Initialize Cached Pipeline
    print("Loading cached models (YOLO + PatchCore)...")
    pipeline = InspectionPipeline(category=category, seed=seed)

    # 3. Optional VideoWriter
    writer: Optional[cv2.VideoWriter] = None

    frame_count = 0
    inspected_count = 0
    last_result: Optional[InspectionResult] = None
    last_inference_ms = 0.0

    display_times: List[float] = []
    inference_times: List[float] = []

    print("\nStarting video stream... (Press 'q' in video window to exit)")

    try:
        t_prev_frame = time.perf_counter()
        while True:
            ret, frame = frame_source.read()
            if not ret or frame is None:
                print("End of stream or no frame received.")
                break

            frame_count += 1
            H, W = frame.shape[:2]

            # Initialize video writer if requested
            if output_path and writer is None:
                out_p = Path(output_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_p), fourcc, 20.0, (W, H))

            # Process every Nth frame
            if frame_count % max(1, process_every_n) == 0 or last_result is None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t_inf_0 = time.perf_counter()
                last_result = pipeline.inspect(
                    frame_rgb,
                    t_low=t_low,
                    t_high=t_high,
                    embedding_cutoff=embedding_cutoff,
                )
                t_inf_1 = time.perf_counter()
                last_inference_ms = (t_inf_1 - t_inf_0) * 1000.0
                inference_times.append(last_inference_ms)
                inspected_count += 1

            # Compute current display FPS
            t_now = time.perf_counter()
            dt = t_now - t_prev_frame
            t_prev_frame = t_now
            current_display_fps = (1.0 / dt) if dt > 0 else 0.0
            display_times.append(current_display_fps)

            # Render overlay HUD
            annotated_frame = render_inspection_hud(
                frame_bgr=frame,
                result=last_result,
                display_fps=current_display_fps,
                inference_ms=last_inference_ms,
                process_every_n=process_every_n,
                frame_num=frame_count,
            )

            # Write frame if recording
            if writer is not None:
                writer.write(annotated_frame)

            # Display GUI window if not headless
            if not headless:
                cv2.imshow("OmniInspect-AI Live Inspection", annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:  # 'q' or ESC
                    print("\nUser requested stop.")
                    break

            if max_frames and frame_count >= max_frames:
                print(f"\nReached max frames limit ({max_frames}).")
                break

    finally:
        frame_source.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()

    # Calculate final performance metrics
    avg_display_fps = float(np.mean(display_times)) if display_times else 0.0
    median_inference_ms = float(np.median(inference_times)) if inference_times else 0.0
    measured_inference_fps = (1000.0 / median_inference_ms) if median_inference_ms > 0 else 0.0

    is_realtime = measured_inference_fps >= 30.0

    print("\n" + "=" * 80)
    print("Demo Execution Summary & Honest Throughput Profile")
    print("=" * 80)
    print(f"Total Frames Rendered   : {frame_count}")
    print(f"Deep Inspections Run    : {inspected_count}")
    print(f"Average Display Rate    : {avg_display_fps:.1f} FPS")
    print(f"Median Inference Latency: {median_inference_ms:.1f} ms")
    print(f"Measured Inspection FPS : {measured_inference_fps:.1f} FPS")
    print(f"Real-Time (>30 FPS)     : {'VERIFIED' if is_realtime else 'NOT CLAIMED (Honest Measurement)'}")

    if output_path:
        print(f"Recorded Video Saved To : {output_path}")
    print("=" * 80)

    return {
        "total_frames": frame_count,
        "inspected_frames": inspected_count,
        "avg_display_fps": round(avg_display_fps, 2),
        "median_inference_ms": round(median_inference_ms, 2),
        "measured_inference_fps": round(measured_inference_fps, 2),
        "is_realtime": is_realtime,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live industrial inspection demo with OpenCV VideoCapture and HUD overlays."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam device index (e.g. 0), path to video file (.mp4), or path to image/directory.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="bottle",
        help="MVTec object category to inspect (default: bottle).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed model to load (default: 42).",
    )
    parser.add_argument(
        "--process-every",
        type=int,
        default=3,
        help="Subsampling interval: run full deep inspection every Nth frame (default: 3).",
    )
    parser.add_argument(
        "--t-low",
        type=float,
        default=0.35,
        help="Acceptance threshold (default: 0.35).",
    )
    parser.add_argument(
        "--t-high",
        type=float,
        default=0.65,
        help="Rejection threshold (default: 0.65).",
    )
    parser.add_argument(
        "--embedding-cutoff",
        type=float,
        default=0.065,
        help="Condition manifold cutoff forcing review (default: 0.065).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process before exiting (optional).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save annotated output video (.mp4).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying cv2.imshow GUI window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_live_demo(
        source=args.source,
        category=args.category,
        seed=args.seed,
        process_every_n=args.process_every,
        t_low=args.t_low,
        t_high=args.t_high,
        embedding_cutoff=args.embedding_cutoff,
        max_frames=args.max_frames,
        output_path=args.output,
        headless=args.headless,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

