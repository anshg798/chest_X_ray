"""
Grad-CAM and Grad-CAM++ Visualizations
========================================
Generates saliency heatmaps showing which image regions drove each
pathology prediction. Critical for clinical trust and model debugging.

Implements both:
  - Grad-CAM  (Selvaraju et al., 2017)
  - Grad-CAM++ (Chattopadhyay et al., 2018) — better for multiple instances

References:
  https://arxiv.org/abs/1610.02391
  https://arxiv.org/abs/1710.11063
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from data.dataset import PATHOLOGY_NAMES
from data.preprocessing import denormalize


# ── Grad-CAM ─────────────────────────────────────────────────────────────────


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Usage::

        gcam = GradCAM(model, target_layer=model.get_gradcam_target_layer())
        heatmap, pred_label = gcam(image_tensor, class_idx=6)   # class 6 = Effusion
        gcam.overlay(heatmap, original_pil_image)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model        = model
        self.target_layer = target_layer
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hooks: List = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, inp, output):
            self._activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._hooks = [
            self.target_layer.register_forward_hook(forward_hook),
            self.target_layer.register_full_backward_hook(backward_hook),
        ]

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()

    def __call__(
        self,
        image: torch.Tensor,
        class_idx: int,
        relu: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        Compute Grad-CAM for a single image and class.

        Args:
            image:      (1, 3, H, W) or (3, H, W) — preprocessed image tensor.
            class_idx:  Target class index (0–13).
            relu:       Apply ReLU to the final heatmap.

        Returns:
            heatmap:  (H, W) float32 array in [0, 1].
            prob:     Predicted probability for class_idx.
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(next(self.model.parameters()).device)
        image.requires_grad_(False)

        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        logits = self.model(image)                        # (1, 14)
        prob   = torch.sigmoid(logits[0, class_idx]).item()

        # Backward for target class
        score = logits[0, class_idx]
        score.backward()

        # Grad-CAM: weight activations by global-average-pooled gradients
        grads = self._gradients          # (1, C, H', W')
        acts  = self._activations        # (1, C, H', W')

        weights = grads.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam     = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, H', W')

        if relu:
            cam = F.relu(cam)

        # Upscale to input resolution
        h, w   = image.shape[2], image.shape[3]
        cam    = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        cam    = cam.squeeze().cpu().numpy()

        # Normalise to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32), float(prob)


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ — improved localisation, especially for multiple instances.
    Uses second-order gradients for the weighting coefficients.
    """

    def __call__(
        self,
        image: torch.Tensor,
        class_idx: int,
        relu: bool = True,
    ) -> Tuple[np.ndarray, float]:
        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(next(self.model.parameters()).device)
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(image)
        prob   = torch.sigmoid(logits[0, class_idx]).item()
        score  = logits[0, class_idx]
        score.backward()

        grads = self._gradients    # (1, C, H', W')
        acts  = self._activations  # (1, C, H', W')

        # Grad-CAM++ weighting
        grads_pow2 = grads ** 2
        grads_pow3 = grads ** 3
        sum_acts   = acts.sum(dim=(2, 3), keepdim=True)
        alpha_denom = 2 * grads_pow2 + sum_acts * grads_pow3 + 1e-7
        alpha       = grads_pow2 / alpha_denom
        weights     = (alpha * F.relu(grads)).mean(dim=(2, 3), keepdim=True)

        cam = (weights * acts).sum(dim=1, keepdim=True)
        if relu:
            cam = F.relu(cam)

        h, w = image.shape[2], image.shape[3]
        cam  = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        cam  = cam.squeeze().cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        return cam.astype(np.float32), float(prob)


# ── Visualisation ─────────────────────────────────────────────────────────────


class GradCAMVisualizer:
    """
    High-level interface for generating and saving Grad-CAM visualisations.
    """

    COLORMAP = cv2.COLORMAP_JET   # JET or INFERNO

    def __init__(
        self,
        model: nn.Module,
        use_plusplus: bool = True,
    ) -> None:
        target_layer = model.get_gradcam_target_layer()
        cls          = GradCAMPlusPlus if use_plusplus else GradCAM
        self.gcam    = cls(model, target_layer)
        self.model   = model

    def overlay(
        self,
        heatmap: np.ndarray,
        original_rgb: np.ndarray,
        alpha: float = 0.45,
    ) -> np.ndarray:
        """
        Blend heatmap onto original image.

        Args:
            heatmap:      (H, W) float32 in [0, 1].
            original_rgb: (H, W, 3) uint8 image.
            alpha:        Blend weight for heatmap.

        Returns: (H, W, 3) uint8 blended image.
        """
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, self.COLORMAP)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        if original_rgb.shape[:2] != heatmap.shape[:2]:
            original_rgb = cv2.resize(original_rgb, (heatmap.shape[1], heatmap.shape[0]))

        blended = (alpha * heatmap_color + (1 - alpha) * original_rgb).astype(np.uint8)
        return blended

    def visualize_all_pathologies(
        self,
        image_tensor: torch.Tensor,
        original_pil: Image.Image,
        save_path: Optional[str | Path] = None,
        threshold: float = 0.5,
        top_k: Optional[int] = None,
    ) -> plt.Figure:
        """
        Generate a grid of Grad-CAM overlays for all predicted pathologies.

        Args:
            image_tensor:  Preprocessed (3, H, W) tensor.
            original_pil:  Original PIL image (for overlay).
            save_path:     If given, save the figure.
            threshold:     Show heatmap for classes above this probability.
            top_k:         If set, show only top-K predicted classes.

        Returns: matplotlib Figure.
        """
        original_rgb = np.array(original_pil.convert("RGB").resize((224, 224)))

        # Get all predictions
        self.model.eval()
        with torch.no_grad():
            logits = self.model(image_tensor.unsqueeze(0).to(next(self.model.parameters()).device))
            probs  = torch.sigmoid(logits[0]).cpu().numpy()

        # Select which classes to visualise
        if top_k:
            indices = np.argsort(probs)[-top_k:][::-1]
        else:
            indices = np.where(probs >= threshold)[0]
            if len(indices) == 0:
                indices = np.argsort(probs)[-4:][::-1]  # fallback: top-4

        n_cols = min(4, len(indices) + 1)
        n_rows = (len(indices) + n_cols) // n_cols + 1

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
        axes = np.array(axes).flatten()

        # Original image
        axes[0].imshow(original_rgb, cmap="gray")
        axes[0].set_title("Original X-ray", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        for i, idx in enumerate(indices):
            ax = axes[i + 1]
            heatmap, prob = self.gcam(image_tensor, class_idx=int(idx))
            blended       = self.overlay(heatmap, original_rgb)

            ax.imshow(blended)
            ax.set_title(
                f"{PATHOLOGY_NAMES[idx]}\np={prob:.2f}",
                fontsize=9,
                color="red" if prob >= threshold else "gray",
            )
            ax.axis("off")

        # Hide unused axes
        for ax in axes[len(indices) + 1:]:
            ax.axis("off")

        fig.suptitle("Grad-CAM++ Pathology Localisation", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Grad-CAM figure saved → {save_path}")

        return fig

    def __del__(self):
        if hasattr(self, "gcam"):
            self.gcam.remove_hooks()
