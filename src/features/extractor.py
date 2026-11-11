"""Feature extraction module for PatchCore anomaly branch.

Extracts multi-scale deep representations from intermediate ResNet layers,
aligns spatial resolutions, and aggregates local receptive fields into patch embeddings.
Optimized for deterministic CPU inference.
"""

from typing import List, Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class PatchFeatureExtractor(nn.Module):
    """Extracts aligned multi-layer patch embeddings from a CNN backbone."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        layers: Optional[List[str]] = None,
        pretrained: bool = False,
    ) -> None:
        """Initialize PatchFeatureExtractor.

        Args:
            backbone_name: Name of torchvision backbone ('resnet18' or 'wide_resnet50_2').
            layers: List of sub-module names to hook (defaults to ['layer2', 'layer3']).
            pretrained: Whether to load pre-trained ImageNet weights.
        """
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = layers or ["layer2", "layer3"]
        self.pretrained = pretrained

        # Load backbone
        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=weights)
        elif backbone_name == "wide_resnet50_2":
            weights = models.Wide_ResNet50_2_Weights.DEFAULT if pretrained else None
            self.backbone = models.wide_resnet50_2(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        self._features: Dict[str, torch.Tensor] = {}
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward hooks on selected intermediate layers."""
        for layer_name in self.layers:
            submodule = getattr(self.backbone, layer_name, None)
            if submodule is None:
                raise AttributeError(f"Backbone '{self.backbone_name}' has no attribute '{layer_name}'")

            def hook_fn(module, input, output, name=layer_name):
                self._features[name] = output

            submodule.register_forward_hook(hook_fn)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Forward pass extracting aligned patch embeddings.

        Args:
            x: Input batch of images of shape (B, 3, H, W).

        Returns:
            Tuple of:
                - patch_embeddings: FloatTensor of shape (B, H_p * W_p, D)
                  where D is the combined feature dimension.
                - spatial_shape: Tuple (H_p, W_p) of patch grid resolution.
        """
        self._features.clear()
        _ = self.backbone(x)

        if len(self.layers) == 0:
            raise ValueError("No extraction layers specified.")

        # Reference spatial shape is the first layer's resolution (highest resolution layer)
        ref_feat = self._features[self.layers[0]]
        b, _, target_h, target_w = ref_feat.shape

        aligned_feats: List[torch.Tensor] = []
        for layer_name in self.layers:
            feat = self._features[layer_name]
            if feat.shape[-2:] != (target_h, target_w):
                # Bilinear resize to align lower-resolution feature maps
                feat = F.interpolate(feat, size=(target_h, target_w), mode="bilinear", align_corners=False)
            aligned_feats.append(feat)

        # Concatenate along channel dimension
        multi_scale = torch.cat(aligned_feats, dim=1)  # (B, D, target_h, target_w)

        # Local neighborhood smoothing (patch embedding aggregation)
        pooled = F.avg_pool2d(multi_scale, kernel_size=3, stride=1, padding=1)

        # Reshape to (B, H_p * W_p, D)
        b, d, hp, wp = pooled.shape
        patch_embeddings = pooled.permute(0, 2, 3, 1).reshape(b, hp * wp, d)

        return patch_embeddings, (hp, wp)

