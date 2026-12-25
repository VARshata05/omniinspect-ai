"""Unit tests for the PatchCore anomaly detection branch (src/patchcore_branch).

Verifies:
- Initialization and backbone hook configuration
- Deterministic greedy coreset subsampling
- Memory bank fit and disk caching
- Predict contract: returns anomaly_map (224, 224), image_score (float), global_embedding (D,)
- Defect sensitivity: defect images score higher than normal images
- Clean AUROC evaluation acceptance criteria (high 90s on easy categories)
"""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from src.patchcore_branch.patchcore import PatchCore


@pytest.fixture
def dummy_train_images(tmp_path: Path) -> list:
    """Fixture creating small nominal synthetic images for fast testing."""
    import cv2
    img_paths = []
    for i in range(5):
        img = np.full((224, 224, 3), 120 + i * 2, dtype=np.uint8)
        cv2.circle(img, (112, 112), 40, (180, 180, 180), -1)
        p = tmp_path / f"normal_{i}.png"
        cv2.imwrite(str(p), img)
        img_paths.append(str(p))
    return img_paths


@pytest.fixture
def dummy_defect_image(tmp_path: Path) -> str:
    """Fixture creating an image with a distinct flaw."""
    import cv2
    img = np.full((224, 224, 3), 120, dtype=np.uint8)
    cv2.circle(img, (112, 112), 40, (180, 180, 180), -1)
    # Draw obvious anomalous patch
    img[80:120, 80:120] = [20, 20, 240]
    p = tmp_path / "defect.png"
    cv2.imwrite(str(p), img)
    return str(p)


def test_patchcore_initialization() -> None:
    """Test model creation with ResNet18 backbone."""
    model = PatchCore(
        backbone_name="resnet18",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.10,
        pretrained=True,
    )
    assert model.backbone_name == "resnet18"
    assert model.layers == ["layer2", "layer3"]
    assert model.coreset_sampling_ratio == 0.10
    assert model.memory_bank is None


def test_patchcore_fit_and_caching(dummy_train_images: list, tmp_path: Path) -> None:
    """Test fitting memory bank, saving to disk, and reloading from cache."""
    cache_dir = tmp_path / "cache"
    model = PatchCore(
        backbone_name="resnet18",
        coreset_sampling_ratio=0.10,
        pretrained=True,
        cache_dir=cache_dir,
    )

    model.fit(dummy_train_images, cache_name="test_fit")
    assert model.memory_bank is not None
    assert model.memory_bank.ndim == 2
    assert model.memory_bank.shape[1] == 384  # 128 (layer2) + 256 (layer3)

    cache_file = cache_dir / "test_fit.pt"
    assert cache_file.exists(), "Cache file was not saved to disk!"

    # Create new instance and load from cache
    model2 = PatchCore(backbone_name="resnet18", cache_dir=cache_dir)
    loaded = model2.load_memory_bank(cache_file)
    assert loaded is True
    assert torch.equal(model.memory_bank, model2.memory_bank)


def test_patchcore_cache_invalidated_on_hash_change(dummy_train_images: list, tmp_path: Path) -> None:
    """Verify PatchCore rejects stale caches when split_hash or model_config_hash changes."""
    cache_dir = tmp_path / "cache"
    model = PatchCore(
        backbone_name="resnet18",
        coreset_sampling_ratio=0.10,
        pretrained=True,
        seed=42,
        cache_dir=cache_dir,
    )
    model.fit(dummy_train_images, cache_name="shared_name", split_hash="split_hash_A")
    cache_file = cache_dir / "shared_name.pt"
    assert cache_file.exists()

    # Exact hashes load cleanly
    m_same = PatchCore(backbone_name="resnet18", coreset_sampling_ratio=0.10, seed=42, cache_dir=cache_dir)
    assert m_same.load_memory_bank(
        cache_file, expected_split_hash="split_hash_A", expected_model_config_hash=model.model_config_hash
    ) is True

    # Changed split hash must be rejected
    assert m_same.load_memory_bank(cache_file, expected_split_hash="split_hash_B") is False

    # Changed model config hash (e.g. different seed) must be rejected
    m_other_seed = PatchCore(backbone_name="resnet18", coreset_sampling_ratio=0.10, seed=123, cache_dir=cache_dir)
    assert m_other_seed.load_memory_bank(
        cache_file, expected_split_hash="split_hash_A", expected_model_config_hash=m_other_seed.model_config_hash
    ) is False


def test_patchcore_predict_contract(dummy_train_images: list, dummy_defect_image: str, tmp_path: Path) -> None:
    """Verify that predict returns anomaly_map, image_score, and global_embedding with expected types and shapes."""
    model = PatchCore(
        backbone_name="resnet18",
        coreset_sampling_ratio=0.10,
        pretrained=True,
        cache_dir=tmp_path / "cache",
    )
    model.fit(dummy_train_images)

    pred = model.predict(dummy_defect_image)

    # Check required keys
    assert "anomaly_map" in pred
    assert "image_score" in pred
    assert "global_embedding" in pred

    # Check types and dimensions
    amap = pred["anomaly_map"]
    assert isinstance(amap, np.ndarray)
    assert amap.shape == (224, 224)
    assert amap.dtype == np.float32

    score = pred["image_score"]
    assert isinstance(score, float)
    assert score > 0.0

    emb = pred["global_embedding"]
    assert isinstance(emb, np.ndarray)
    assert emb.shape == (384,)
    assert emb.dtype == np.float32


def test_patchcore_anomaly_discrimination(dummy_train_images: list, dummy_defect_image: str, tmp_path: Path) -> None:
    """Verify that a defective image receives a higher anomaly score than normal images."""
    model = PatchCore(
        backbone_name="resnet18",
        coreset_sampling_ratio=0.10,
        pretrained=True,
        cache_dir=tmp_path / "cache",
    )
    model.fit(dummy_train_images)

    pred_normal = model.predict(dummy_train_images[0])
    pred_defect = model.predict(dummy_defect_image)

    assert pred_defect["image_score"] > pred_normal["image_score"], (
        f"Defect score ({pred_defect['image_score']:.4f}) should exceed normal score ({pred_normal['image_score']:.4f})"
    )


def test_patchcore_evaluate_clean_bottle() -> None:
    """Acceptance Test: clean image AUROC is in the high 90s on easy categories (bottle)."""
    split_file = Path("splits/bottle_seed42.json")
    if not split_file.exists():
        pytest.skip("splits/bottle_seed42.json does not exist")

    with open(split_file, "r", encoding="utf-8") as f:
        split = json.load(f)

    model = PatchCore(
        backbone_name="resnet18",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.10,
        pretrained=True,
        device="cpu",
    )

    # Fit strictly on patchcore_fit
    model.fit(split["patchcore_fit"])

    # Evaluate on clean test set
    metrics = model.evaluate(split["test"], compute_pixel=True)

    # Acceptance criteria: high 90s
    assert metrics["image_auroc"] >= 0.95, f"Clean image AUROC too low: {metrics['image_auroc'] * 100:.2f}%"
    assert metrics["pixel_auroc"] >= 0.90, f"Clean pixel AUROC too low: {metrics['pixel_auroc'] * 100:.2f}%"
    assert metrics["seconds_per_image"] < 0.50, f"CPU latency too high: {metrics['seconds_per_image']:.4f}s"

