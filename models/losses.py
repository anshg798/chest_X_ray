"""
Loss Functions for Multi-Label Chest X-Ray Classification
===========================================================

Three loss functions are provided:

1. WeightedBCELoss    — Binary cross-entropy with per-class positive weights.
                        Simple and effective; the NIH paper baseline.

2. FocalLoss          — Lin et al., 2017 (RetinaNet). Adds (1-p)^γ factor to
                        down-weight easy negatives. Excellent for severe imbalance.

3. AsymmetricLoss     — Ridnik et al., 2021. Different γ for positives/negatives.
                        State-of-the-art on multi-label medical imaging.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Weighted BCE ──────────────────────────────────────────────────────────────


class WeightedBCELoss(nn.Module):
    """
    Binary cross-entropy with per-class ``pos_weight`` tensors.

    ``pos_weight[i]`` scales the loss for positive examples of class i,
    effectively telling the model "false negatives on this class cost more."
    """

    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )


# ── Focal Loss ────────────────────────────────────────────────────────────────


class FocalLoss(nn.Module):
    """
    Multi-label Focal Loss.

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Args:
        gamma:  Focusing parameter (default 2.0). Higher = more focus on hard examples.
        alpha:  Optional class-balance weighting scalar or (14,) tensor.
                Set to None to disable.
        reduction: ``'mean'`` | ``'sum'`` | ``'none'``
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | torch.Tensor | None = 0.25,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if isinstance(alpha, torch.Tensor):
            self.register_buffer("alpha", alpha.float())
        elif alpha is not None:
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# ── Asymmetric Loss (SOTA for multi-label) ────────────────────────────────────


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss (ASL) — Ridnik et al., 2021.

    Uses different γ for positives (γ_pos) and negatives (γ_neg), and
    optionally applies a probability shift (``clip``) to hard-threshold
    very-easy negatives to zero loss.

    Recommended defaults:  γ_neg=4, γ_pos=1, clip=0.05
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)

        # Shift and clip probabilities for negative examples
        if self.clip > 0:
            p_neg = (p + self.clip).clamp(max=1)
        else:
            p_neg = p

        # log-probabilities
        log_pos = torch.log(p.clamp(min=self.eps))
        log_neg = torch.log((1 - p_neg).clamp(min=self.eps))

        loss = (
            targets       * (1 - p        ) ** self.gamma_pos * log_pos
            + (1 - targets) * p_neg          ** self.gamma_neg * log_neg
        )
        return -loss.mean()


# ── Factory ───────────────────────────────────────────────────────────────────


def build_loss(
    name: str,
    pos_weight: torch.Tensor | None = None,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
) -> nn.Module:
    """Return a loss module by name string (from YAML config)."""
    name = name.lower()
    if name == "weighted_bce":
        return WeightedBCELoss(pos_weight=pos_weight)
    if name == "focal":
        return FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
    if name == "asymmetric":
        return AsymmetricLoss()
    if name == "bce":
        return WeightedBCELoss()  # unweighted
    raise ValueError(f"Unknown loss function: {name!r}")
