"""
Model Calibration
==================
A well-calibrated model should predict p=0.8 for examples that are
positive 80% of the time.  Medical models are often overconfident.

We provide:
  1. Temperature Scaling — post-hoc calibration (single scalar T)
  2. Expected Calibration Error (ECE) metric
  3. Calibration curve data for plotting

Reference:
  Guo et al., "On Calibration of Modern Neural Networks", ICML 2017.
  https://arxiv.org/abs/1706.04599
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.calibration import calibration_curve


# ── Temperature Scaling ───────────────────────────────────────────────────────


class TemperatureScaling(nn.Module):
    """
    Post-hoc calibration via a single temperature parameter T.

    Usage::

        ts = TemperatureScaling()
        ts.fit(logits_val, labels_val)       # fits T on validation set
        cal_probs = ts(logits_test)          # returns calibrated probabilities

    The forward pass returns **probabilities** (sigmoid applied internally).
    """

    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits / self.temperature.clamp(min=1e-3))

    def fit(
        self,
        logits: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 100,
    ) -> float:
        """
        Find T that minimises BCE loss on the calibration set.

        Returns the optimal temperature value.
        """
        if isinstance(logits, np.ndarray):
            logits = torch.from_numpy(logits).float()
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels).float()

        logits = logits.detach()
        labels = labels.detach()

        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        criterion = nn.BCEWithLogitsLoss()

        def eval_step():
            optimizer.zero_grad()
            scaled = logits / self.temperature.clamp(min=1e-3)
            loss   = criterion(scaled, labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        optimal_t = self.temperature.item()
        print(f"Temperature Scaling: T = {optimal_t:.4f}")
        return optimal_t

    def calibrate_numpy(self, logits: np.ndarray) -> np.ndarray:
        """Calibrate numpy logits → numpy probabilities."""
        t = self.temperature.item()
        return 1.0 / (1.0 + np.exp(-logits / max(t, 1e-3)))


# ── ECE and calibration statistics ────────────────────────────────────────────


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error — mean absolute difference between
    confidence and accuracy, weighted by bin size.

    Works on flattened (all classes concatenated) arrays.
    """
    y_true = y_true.ravel()
    y_prob = y_prob.ravel()

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n   = len(y_true)

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob > lo) & (y_prob <= hi)
        if not mask.any():
            continue
        bin_conf  = y_prob[mask].mean()
        bin_acc   = y_true[mask].mean()
        bin_size  = mask.sum()
        ece += (bin_size / n) * abs(bin_conf - bin_acc)

    return float(ece)


def compute_calibration_stats(
    y_true: np.ndarray,
    y_prob_before: np.ndarray,
    y_prob_after: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    n_bins: int = 10,
) -> Dict:
    """
    Compute calibration statistics for each class and overall.

    Returns a dict with:
      - ``ece_before``:   ECE before calibration (scalar)
      - ``ece_after``:    ECE after calibration (scalar, if y_prob_after given)
      - ``per_class``:    dict mapping class → calibration curve (fraction_pos, mean_pred_val)
      - ``overall``:      overall calibration curve
    """
    from data.dataset import PATHOLOGY_NAMES
    if class_names is None:
        class_names = PATHOLOGY_NAMES

    ece_before = compute_ece(y_true, y_prob_before, n_bins)
    result = {
        "ece_before": round(ece_before, 4),
        "per_class_before": {},
        "per_class_after":  {},
    }

    for c, name in enumerate(class_names):
        if y_true[:, c].sum() == 0:
            continue
        frac_pos, mean_pred = calibration_curve(
            y_true[:, c], y_prob_before[:, c], n_bins=n_bins, strategy="uniform"
        )
        result["per_class_before"][name] = (frac_pos, mean_pred)

    if y_prob_after is not None:
        ece_after = compute_ece(y_true, y_prob_after, n_bins)
        result["ece_after"] = round(ece_after, 4)
        for c, name in enumerate(class_names):
            if y_true[:, c].sum() == 0:
                continue
            frac_pos, mean_pred = calibration_curve(
                y_true[:, c], y_prob_after[:, c], n_bins=n_bins, strategy="uniform"
            )
            result["per_class_after"][name] = (frac_pos, mean_pred)

    # Overall (flattened)
    frac_pos_all, mean_pred_all = calibration_curve(
        y_true.ravel(), y_prob_before.ravel(), n_bins=n_bins, strategy="uniform"
    )
    result["overall_before"] = (frac_pos_all, mean_pred_all)

    return result
