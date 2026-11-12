"""Tests for Live Demo and CPU Latency Benchmarking (Prompt 10).

Verifies:
1. System CPU hardware profiling and model storage footprint calculations.
2. Stage-by-stage latency benchmarking across YOLO, PatchCore, Fusion, and Total.
3. Acceptance criterion: measured FPS is reported honestly without unverified real-time claims.
4. OpenCV Live Demo streaming, subsampling, HUD overlay, and headless execution.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Generator

import cv2
import numpy as np
import pytest

from scripts.live_demo import FrameSource, render_inspection_hud, run_live_demo
from src.app.inspector import InspectionPipeline, InspectionResult
from src.eval.latency import (
    benchmark_pipeline_latency,
    get_cpu_info,
    get_model_file_sizes,
    save_latency_results,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def pipeline() -> InspectionPipeline:
    return InspectionPipeline(category="bottle")


@pytest.fixture(scope="module")
def sample_image() -> np.ndarray:
    img_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
    if img_path.exists():
        bgr = cv2.imread(str(img_path))
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.full((224, 224, 3), 128, dtype=np.uint8)


class TestSystemInfoAndModelSizes:
    """Validate hardware profiling and storage size calculations."""

    def test_get_cpu_info(self):
        info = get_cpu_info()
        assert isinstance(info, dict)
        assert "cpu_model" in info
        assert len(info["cpu_model"]) > 0
        assert info["logical_cores"] >= 1
        assert "architecture" in info
        assert "python_version" in info

    def test_get_model_file_sizes(self):
        sizes = get_model_file_sizes(category="bottle")
        assert sizes["yolo_mb"] > 0.0
        assert sizes["patchcore_mb"] > 0.0
        assert abs(sizes["total_mb"] - (sizes["yolo_mb"] + sizes["patchcore_mb"])) <= 0.02
        assert Path(sizes["yolo_file"]).exists()
        assert Path(sizes["patchcore_file"]).exists()


class TestBenchmarkPipelineLatency:
    """Validate timing measurements across all branches."""

    def test_benchmark_pipeline_latency_contract(
        self, pipeline: InspectionPipeline, sample_image: np.ndarray
    ):
        data = benchmark_pipeline_latency(
            pipeline=pipeline,
            image=sample_image,
            num_warmup=1,
            num_runs=3,
        )

        assert "stages" in data
        stages = data["stages"]
        required_stages = [
            "yolo_branch",
            "patchcore_branch",
            "fusion_and_condition",
            "total_pipeline",
        ]
        for stg in required_stages:
            assert stg in stages
            metrics = stages[stg]
            assert metrics["median_ms"] > 0.0
            assert metrics["p95_ms"] >= metrics["median_ms"] * 0.7  # Reasonable percentile relation
            assert metrics["mean_ms"] > 0.0
            assert metrics["measured_fps"] > 0.0

    def test_save_latency_results(
        self, pipeline: InspectionPipeline, sample_image: np.ndarray, tmp_path: Path
    ):
        data = benchmark_pipeline_latency(
            pipeline=pipeline,
            image=sample_image,
            num_warmup=1,
            num_runs=2,
        )
        csv_file = tmp_path / "test_latency.csv"
        md_file = tmp_path / "test_latency.md"

        saved_csv, saved_md = save_latency_results(
            benchmark_data=data,
            output_csv=csv_file,
            output_md=md_file,
        )

        assert saved_csv.exists()
        assert saved_md.exists()

        csv_content = saved_csv.read_text(encoding="utf-8")
        assert "yolo_branch" in csv_content
        assert "patchcore_branch" in csv_content
        assert "total_pipeline" in csv_content

        md_content = saved_md.read_text(encoding="utf-8")
        assert "System Hardware Specifications" in md_content
        assert "Measured CPU Latency by Pipeline Stage" in md_content
        assert "Honest Real-Time Performance Assessment" in md_content


class TestAcceptanceHonestFPSReporting:
    """Acceptance: report measured FPS honestly; do not claim real-time unless measured."""

    def test_acceptance_honest_fps_reporting(
        self, pipeline: InspectionPipeline, sample_image: np.ndarray
    ):
        data = benchmark_pipeline_latency(
            pipeline=pipeline,
            image=sample_image,
            num_warmup=1,
            num_runs=3,
        )

        total_fps = data["measured_fps"]
        median_total_ms = data["stages"]["total_pipeline"]["median_ms"]

        # 1. Assert measured FPS strictly matches 1000.0 / median latency
        expected_fps = round(1000.0 / median_total_ms, 2)
        assert abs(total_fps - expected_fps) <= 0.05

        # 2. Assert is_realtime_30fps is strictly conditioned on measured FPS >= 30.0
        if total_fps < 30.0:
            assert data["is_realtime_30fps"] is False, (
                "Must NOT claim real-time (30 FPS) when measured FPS is below 30.0!"
            )
            assert "near-real-time" in data["honest_assessment"].lower() or "sub-real-time" in data["honest_assessment"].lower()
        else:
            assert data["is_realtime_30fps"] is True

        # 3. Assert honest assessment text reports the exact measured FPS number
        assert f"{total_fps:.1f}" in data["honest_assessment"]


class TestLiveDemoExecution:
    """Validate OpenCV live demo streaming, subsampling, and overlay HUD."""

    def test_render_inspection_hud(
        self, pipeline: InspectionPipeline, sample_image: np.ndarray
    ):
        bgr = cv2.cvtColor(sample_image, cv2.COLOR_RGB2BGR)

        # Test with None result (initialization state)
        canvas_init = render_inspection_hud(
            frame_bgr=bgr,
            result=None,
            display_fps=30.0,
            inference_ms=0.0,
            process_every_n=3,
            frame_num=1,
        )
        assert canvas_init.shape == bgr.shape
        assert canvas_init.dtype == np.uint8

        # Test with real InspectionResult
        result = pipeline.inspect(sample_image)
        canvas_hud = render_inspection_hud(
            frame_bgr=bgr,
            result=result,
            display_fps=28.5,
            inference_ms=105.0,
            process_every_n=3,
            frame_num=3,
        )
        assert canvas_hud.shape == bgr.shape
        assert canvas_hud.dtype == np.uint8

    def test_frame_source_image_fallback(self):
        source = FrameSource(source="non_existent_camera_or_file.xyz", category="bottle")
        assert source.is_opened()
        ret, frame = source.read()
        assert ret is True
        assert frame is not None
        assert frame.ndim == 3
        source.release()

    def test_live_demo_headless_loop(self):
        # Run headless demo with max 4 frames and subsampling every 2nd frame
        summary = run_live_demo(
            source="0",
            category="bottle",
            process_every_n=2,
            max_frames=4,
            headless=True,
        )

        assert summary["total_frames"] == 4
        assert summary["inspected_frames"] >= 2
        assert summary["avg_display_fps"] > 0.0
        assert summary["median_inference_ms"] > 0.0
        assert summary["measured_inference_fps"] > 0.0
        assert isinstance(summary["is_realtime"], bool)

