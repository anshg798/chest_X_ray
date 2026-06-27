"""
DenseNet-121 Baseline Model
============================
CheXNet (Rajpurkar et al. 2017) demonstrated DenseNet-121 pretrained on
ImageNet can exceed radiologist performance on pneumonia detection.
We replicate and extend that architecture for all 14 pathologies.

Architecture:
  ImageNet-pretrained DenseNet-121
  → Global Average Pooling
  → Dropout
  → Linear(1024, 14)   [multi-label sigmoid output]
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torchvision.models as tvm

from data.dataset import NUM_CLASSES


class DenseNet121Baseline(nn.Module):
    """
    DenseNet-121 fine-tuned for 14-class multi-label chest X-ray classification.

    The classifier head replaces the default 1000-class ImageNet head.
    The backbone can be progressively unfrozen after warmup epochs.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        weights = tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.densenet121(weights=weights)

        # ── Feature extractor ─────────────────────────────────────────────────
        self.features = backbone.features          # (B, 1024, H/32, W/32)

        # ── Classifier head ───────────────────────────────────────────────────
        in_features = backbone.classifier.in_features   # 1024
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        self.num_classes = num_classes

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) normalised image tensor.

        Returns:
            logits: (B, 14) — raw logits (apply sigmoid for probabilities).
        """
        features = self.features(x)
        features = torch.relu(features)           # DenseNet uses relu before GAP
        return self.classifier(features)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probabilities."""
        return torch.sigmoid(self.forward(x))

    # ── Grad-CAM target layer ─────────────────────────────────────────────────

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the last convolutional block for Grad-CAM."""
        return self.features.denseblock4

    # ── Freeze / unfreeze ────────────────────────────────────────────────────

    def freeze_backbone(self) -> None:
        """Freeze all backbone weights — only classifier trains."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze the full network for end-to-end fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True

    def get_param_groups(self, lr: float, backbone_lr_multiplier: float = 0.1) -> list:
        """
        Separate param groups for backbone (small lr) and head (larger lr).
        Use with optimisers that accept param groups.
        """
        return [
            {"params": self.features.parameters(),    "lr": lr * backbone_lr_multiplier},
            {"params": self.classifier.parameters(),  "lr": lr},
        ]

    def count_parameters(self) -> Dict[str, int]:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}
