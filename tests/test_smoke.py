"""Smoke test for OmniInspect-AI environment and dependencies.

Verifies imports for all required libraries (PyTorch CPU, torchvision, ultralytics,
opencv-python, scikit-learn, pandas, matplotlib, streamlit, pytest, anomalib)
and runs a tiny forward pass on a random tensor.
"""

import numpy as np


def test_imports():
    """Verify that all core dependencies import without errors."""
    import torch
    import torchvision
    import ultralytics
    import cv2
    import sklearn
    import pandas as pd
    import matplotlib
    import streamlit
    import pytest
    import yaml
    import anomalib

    assert torch.__version__ is not None
    assert torchvision.__version__ is not None
    assert ultralytics.__version__ is not None
    assert cv2.__version__ is not None
    assert sklearn.__version__ is not None
    assert pd.__version__ is not None
    assert matplotlib.__version__ is not None
    assert streamlit.__version__ is not None
    assert pytest.__version__ is not None
    assert yaml.__version__ is not None
    assert anomalib.__version__ is not None


def test_torch_cpu_forward_pass():
    """Verify a tiny forward pass on a random tensor on CPU."""
    import torch
    import torchvision.models as models

    # Instantiate lightweight ResNet18 model on CPU
    model = models.resnet18(weights=None)
    model.eval()

    # Create dummy batch (B=1, C=3, H=64, W=64)
    x = torch.randn(1, 3, 64, 64, dtype=torch.float32)

    with torch.no_grad():
        out = model(x)

    assert out is not None
    assert out.shape == (1, 1000)
    assert not torch.isnan(out).any()


def test_pipeline_smoke():
    """Verify that shifts, condition estimation, fusion, and triage run end-to-end."""
    from src.shifts.transforms import apply_shift
    from src.fusion.condition_estimator import ConditionEstimator
    from src.fusion.fuser import ConditionAwareFuser
    from src.triage.triage_engine import TriageEngine, TriageDecision

    # 1. Synthetic dummy image
    img = np.full((64, 64, 3), fill_value=128, dtype=np.uint8)

    # 2. Shift transform
    shifted = apply_shift(img, {"brightness_factor": 0.8, "contrast_factor": 1.1, "gamma": 0.9})
    assert shifted.shape == (64, 64, 3)

    # 3. Condition estimation
    estimator = ConditionEstimator()
    cond = estimator.estimate(shifted)
    assert "condition_uncertainty" in cond
    assert 0.0 <= cond["condition_uncertainty"] <= 1.0

    # 4. Multimodal condition-aware fusion
    fuser = ConditionAwareFuser()
    fusion_res = fuser.fuse(yolo_score=0.85, patchcore_score=0.40, condition_metrics=cond)
    assert 0.0 <= fusion_res["fused_score"] <= 1.0

    # 5. 3-Way Triage
    triager = TriageEngine(tau_reject=0.65, tau_accept=0.35, max_condition_uncertainty=0.40)
    triage_res = triager.evaluate(
        final_score=fusion_res["fused_score"],
        condition_uncertainty=fusion_res["condition_uncertainty"],
    )
    assert triage_res.decision in (TriageDecision.ACCEPT, TriageDecision.REJECT, TriageDecision.REVIEW)
    assert isinstance(triage_res.reason, str)

