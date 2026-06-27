"""
Vision Transformer + LoRA Fine-tuning
=======================================
Uses HuggingFace Transformers + PEFT (Parameter-Efficient Fine-Tuning).

LoRA adds low-rank adapters to the Q and V projection matrices of every
self-attention layer. Only ~0.5% of parameters are trainable vs the full ViT,
making this far more practical on consumer GPUs.

Trainable parameters:
  Full ViT-B/16:     86M
  LoRA only (r=8):   ~400K   (~0.5%)
  LoRA + head:       ~414K
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import ViTForImageClassification, ViTConfig

from data.dataset import NUM_CLASSES


class ViTLoRAModel(nn.Module):
    """
    ViT-B/16 with LoRA adapters for multi-label chest X-ray classification.

    The HuggingFace ViT outputs a single logit per label via its
    ``classifier`` head; we keep that structure but swap in a multi-label
    14-class head and wrap with PEFT LoRA.
    """

    def __init__(
        self,
        backbone: str = "google/vit-base-patch16-224-in21k",
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        bias: str = "none",
    ) -> None:
        super().__init__()

        if lora_target_modules is None:
            lora_target_modules = ["query", "value"]

        # ── Load backbone ─────────────────────────────────────────────────────
        config = ViTConfig.from_pretrained(backbone)
        config.num_labels = num_classes
        config.hidden_dropout_prob = dropout
        config.attention_probs_dropout_prob = dropout

        self.vit = ViTForImageClassification.from_pretrained(
            backbone,
            config=config,
            ignore_mismatched_sizes=True,   # head size changes
        )

        # ── Apply LoRA ────────────────────────────────────────────────────────
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias=bias,
            task_type=TaskType.IMAGE_CLASSIFICATION,
        )
        self.vit = get_peft_model(self.vit, lora_config)
        self.num_classes = num_classes

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) normalised pixel values.

        Returns:
            logits: (B, 14)
        """
        # pixel_values is the expected kwarg for HuggingFace ViT
        outputs = self.vit(pixel_values=x)
        return outputs.logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))

    # ── LoRA utilities ────────────────────────────────────────────────────────

    def print_trainable_parameters(self) -> None:
        self.vit.print_trainable_parameters()

    def count_parameters(self) -> Dict[str, int]:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return last encoder layer for Grad-CAM."""
        # Access via peft wrapper
        base = self.vit.base_model.model
        return base.vit.encoder.layer[-1].output

    def save_lora_weights(self, path: str) -> None:
        """Save only the LoRA adapter weights (very small)."""
        self.vit.save_pretrained(path)

    @classmethod
    def load_lora_weights(
        cls,
        adapter_path: str,
        backbone: str = "google/vit-base-patch16-224-in21k",
        num_classes: int = NUM_CLASSES,
    ) -> "ViTLoRAModel":
        """Load a model from saved LoRA adapter weights."""
        model = cls(backbone=backbone, num_classes=num_classes)
        model.vit = PeftModel.from_pretrained(model.vit, adapter_path)
        return model

    def merge_and_export(self) -> nn.Module:
        """Merge LoRA weights into the base model (for faster inference)."""
        merged = self.vit.merge_and_unload()
        return merged
