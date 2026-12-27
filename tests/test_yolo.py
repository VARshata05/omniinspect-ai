"""Unit tests for the YOLO known-defect branch (src/yolo_branch).

Verifies:
- Detector initialization with YOLOv8n
- predict(image) contract: boxes, classes, confidences, max_confidence
- Library-driven validation evaluating mAP metrics
- Handling of numpy arrays, PIL Images, and file paths
"""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from src.yolo_branch.detector import YOLOBranch


@pytest.fixture
def dummy_rgb_image() -> np.ndarray:
    """Fixture providing a deterministic test image."""
    img = np.full((224, 224, 3), 128, dtype=np.uint8)
    return img


def test_yolo_initialization() -> None:
    """Test YOLOBranch initialization."""
    detector = YOLOBranch(model_path="yolov8n.pt", imgsz=416, device="cpu")
    assert detector.model is not None
    assert detector.imgsz == 416
    assert detector.device == "cpu"
    assert detector.conf_threshold == 0.25


def test_yolo_predict_contract(dummy_rgb_image: np.ndarray, tmp_path: Path) -> None:
    """Verify predict(image) returns boxes, classes, confidences, max_confidence."""
    detector = YOLOBranch(model_path="yolov8n.pt", imgsz=416, device="cpu")

    # 1. From numpy array
    res_np = detector.predict(dummy_rgb_image)
    assert "boxes" in res_np
    assert "classes" in res_np
    assert "confidences" in res_np
    assert "max_confidence" in res_np
    assert "annotated_image" in res_np

    assert isinstance(res_np["boxes"], list)
    assert isinstance(res_np["classes"], list)
    assert isinstance(res_np["confidences"], list)
    assert isinstance(res_np["max_confidence"], float)
    assert 0.0 <= res_np["max_confidence"] <= 1.0
    assert isinstance(res_np["annotated_image"], np.ndarray)

    # 2. From file path
    img_file = tmp_path / "test_sample.png"
    Image.fromarray(dummy_rgb_image).save(img_file)

    res_file = detector.predict(img_file)
    assert isinstance(res_file["boxes"], list)
    assert isinstance(res_file["max_confidence"], float)

    # 3. From PIL Image
    pil_img = Image.open(img_file)
    res_pil = detector.predict(pil_img)
    assert isinstance(res_pil["boxes"], list)
    assert isinstance(res_pil["max_confidence"], float)


def test_yolo_library_validation_contract() -> None:
    """Acceptance: verify that evaluate uses library validation returning mAP50 and mAP50-95."""
    data_yaml = Path("data/yolo/bottle_seed42/data.yaml")
    if not data_yaml.exists():
        pytest.skip("data/yolo/bottle_seed42/data.yaml not found")

    detector = YOLOBranch(model_path="yolov8n.pt", imgsz=320, device="cpu")
    metrics = detector.evaluate(data_yaml=data_yaml, split="val")

    assert "map50" in metrics
    assert "map50_95" in metrics
    assert "cpu_seconds_per_image" in metrics
    assert "fps" in metrics

    assert isinstance(metrics["map50"], float)
    assert isinstance(metrics["map50_95"], float)
    assert metrics["cpu_seconds_per_image"] > 0.0

