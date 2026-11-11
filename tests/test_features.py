"""Unit tests for PatchFeatureExtractor backbone and multi-scale patch embeddings."""

import pytest
import torch
from src.features.extractor import PatchFeatureExtractor


def test_feature_extractor_shapes():
    """Verify forward pass output dimensions and spatial shape."""
    extractor = PatchFeatureExtractor(backbone_name="resnet18", layers=["layer2", "layer3"], pretrained=False)
    extractor.eval()

    # Input: batch of 2 images of size (224, 224)
    x = torch.randn(2, 3, 224, 224, dtype=torch.float32)

    with torch.no_grad():
        patch_embeddings, spatial_shape = extractor(x)

    # For ResNet18, layer2 has 128 channels, layer3 has 256 channels -> D = 384
    # At 224x224 input, layer2 resolution is 28x28 = 784 patches
    assert spatial_shape == (28, 28)
    assert patch_embeddings.shape == (2, 784, 384)
    assert not torch.isnan(patch_embeddings).any()


def test_feature_extractor_invalid_layer():
    """Verify that specifying a non-existent layer raises AttributeError."""
    with pytest.raises(AttributeError):
        _ = PatchFeatureExtractor(backbone_name="resnet18", layers=["non_existent_layer"])

