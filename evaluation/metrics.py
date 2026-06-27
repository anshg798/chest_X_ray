"""
Comprehensive Evaluation Metrics
==================================
Per-pathology and aggregate metrics with full statistical context:

  - AUC-ROC per class + macro/micro/weighted average
  - Precision / Recall / F1 at optimal threshold
  - Matthews Correlation Coefficient
  - Confusion matrix per class
  - Macro / micro averages

All functions accept numpy arrays so they work independently of the
training framework.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from data.dataset import PATHOLOGY_NAMES


# ── Per-class AUC ─────────────────────────────────────────────────────────────


def compute_per_class_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute AUC-ROC for every class.

    Args:
        y_true:       (N, C) integer ground-truth labels.
        y_score:      (N, C) predicted probabilities in [0, 1].
        class_names:  Optional list of C class names.

    Returns:
        DataFrame with columns [class, auc, n_positive, n_negative, support].
    """
    if class_names is None:
        class_names = PATHOLOGY_NAMES

    rows = []
    for c, name in enumerate(class_names):
        n_pos = int(y_true[:, c].sum())
        n_neg = int((1 - y_true[:, c]).sum())

        if n_pos == 0 or n_neg == 0:
            auc = float("nan")
        else:
            auc = roc_auc_score(y_true[:, c], y_score[:, c])

        rows.append({
            "class":      name,
            "auc":        round(auc, 4) if not np.isnan(auc) else None,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "support":    n_pos + n_neg,
        })

    df = pd.DataFrame(rows).set_index("class")
    return df


def compute_mean_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    average: str = "macro",
) -> float:
    """Return macro / micro / weighted mean AUC over all valid classes."""
    valid_cols = [c for c in range(y_true.shape[1]) if y_true[:, c].sum() > 0]
    if not valid_cols:
        return 0.0
    return float(roc_auc_score(
        y_true[:, valid_cols], y_score[:, valid_cols], average=average
    ))


# ── Optimal threshold selection ───────────────────────────────────────────────


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "youden",
) -> np.ndarray:
    """
    Find the decision threshold that maximises the chosen criterion per class.

    Methods:
        ``youden``   — maximise Sensitivity + Specificity - 1 (Youden's J)
        ``f1``       — maximise F1 score
        ``balanced`` — balance precision and recall (equal weights)

    Returns: (C,) array of thresholds in [0, 1].
    """
    C = y_true.shape[1]
    thresholds = np.full(C, 0.5)

    for c in range(C):
        if y_true[:, c].sum() == 0:
            continue

        if method == "youden":
            fpr, tpr, ths = roc_curve(y_true[:, c], y_score[:, c])
            j = tpr - fpr
            best = np.argmax(j)
            thresholds[c] = ths[best]

        elif method == "f1":
            best_f1 = 0.0
            for th in np.linspace(0.1, 0.9, 81):
                pred = (y_score[:, c] >= th).astype(int)
                f1   = f1_score(y_true[:, c], pred, zero_division=0)
                if f1 > best_f1:
                    best_f1        = f1
                    thresholds[c] = th

    return thresholds


# ── Full metrics suite ────────────────────────────────────────────────────────


def compute_all_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict:
    """
    Comprehensive metrics for the full evaluation harness.

    Returns a dict with:
      - ``per_class``:   DataFrame with AUC, AP, F1, P, R per pathology
      - ``aggregate``:   Dict with macro / micro / weighted averages
      - ``thresholds``:  Array of per-class decision thresholds
      - ``roc_data``:    Dict mapping class → (fpr, tpr) for plotting
    """
    if class_names is None:
        class_names = PATHOLOGY_NAMES

    if thresholds is None:
        thresholds = find_optimal_thresholds(y_true, y_score)

    y_pred = (y_score >= thresholds).astype(int)

    # ── Per-class metrics ─────────────────────────────────────────────────────
    rows = []
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for c, name in enumerate(class_names):
        n_pos = int(y_true[:, c].sum())
        if n_pos == 0:
            rows.append({"class": name, "auc": None, "ap": None,
                         "f1": None, "precision": None, "recall": None,
                         "mcc": None, "support": 0})
            continue

        auc  = roc_auc_score(y_true[:, c], y_score[:, c])
        ap   = average_precision_score(y_true[:, c], y_score[:, c])
        f1   = f1_score(y_true[:, c], y_pred[:, c], zero_division=0)
        prec = precision_score(y_true[:, c], y_pred[:, c], zero_division=0)
        rec  = recall_score(y_true[:, c], y_pred[:, c], zero_division=0)
        mcc  = matthews_corrcoef(y_true[:, c], y_pred[:, c])

        fpr, tpr, _ = roc_curve(y_true[:, c], y_score[:, c])
        roc_data[name] = (fpr, tpr)

        rows.append({
            "class":     name,
            "auc":       round(auc, 4),
            "ap":        round(ap, 4),
            "f1":        round(f1, 4),
            "precision": round(prec, 4),
            "recall":    round(rec, 4),
            "mcc":       round(mcc, 4),
            "support":   n_pos,
        })

    per_class = pd.DataFrame(rows).set_index("class")

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    valid = [r["class"] for r in rows if r["auc"] is not None]
    valid_idx = [class_names.index(c) for c in valid]

    aggregate = {
        "macro_auc":       round(compute_mean_auc(y_true, y_score, "macro"),    4),
        "weighted_auc":    round(compute_mean_auc(y_true, y_score, "weighted"), 4),
        "macro_f1":        round(f1_score(y_true[:, valid_idx], y_pred[:, valid_idx], average="macro",    zero_division=0), 4),
        "micro_f1":        round(f1_score(y_true[:, valid_idx], y_pred[:, valid_idx], average="micro",    zero_division=0), 4),
        "weighted_f1":     round(f1_score(y_true[:, valid_idx], y_pred[:, valid_idx], average="weighted", zero_division=0), 4),
        "macro_precision": round(precision_score(y_true[:, valid_idx], y_pred[:, valid_idx], average="macro",    zero_division=0), 4),
        "macro_recall":    round(recall_score(   y_true[:, valid_idx], y_pred[:, valid_idx], average="macro",    zero_division=0), 4),
    }

    return {
        "per_class":  per_class,
        "aggregate":  aggregate,
        "thresholds": thresholds,
        "roc_data":   roc_data,
        "y_pred":     y_pred,
    }


# ── Confusion matrix helpers ──────────────────────────────────────────────────


def compute_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Return a dict mapping class name → 2x2 confusion matrix."""
    if class_names is None:
        class_names = PATHOLOGY_NAMES
    return {
        name: confusion_matrix(y_true[:, c], y_pred[:, c])
        for c, name in enumerate(class_names)
    }


# ── Pretty-print results table ────────────────────────────────────────────────


def print_results_table(per_class: pd.DataFrame, aggregate: Dict) -> None:
    """Print a nicely formatted results table."""
    print("\n" + "=" * 75)
    print(f"{'Class':<22} {'AUC':>6}  {'AP':>6}  {'F1':>6}  {'Prec':>6}  {'Recall':>6}  {'Support':>8}")
    print("-" * 75)
    for cls, row in per_class.iterrows():
        if row["auc"] is None:
            print(f"{cls:<22}  {'N/A':>5}   {'N/A':>5}   {'N/A':>5}   {'N/A':>5}    {'N/A':>5}  {int(row['support']):>8}")
        else:
            print(
                f"{cls:<22}  {row['auc']:>5.3f}  {row['ap']:>5.3f}  {row['f1']:>5.3f}  "
                f"{row['precision']:>5.3f}  {row['recall']:>5.3f}  {int(row['support']):>8}"
            )
    print("=" * 75)
    print(f"{'MACRO AUC':<22}  {aggregate['macro_auc']:>5.3f}")
    print(f"{'WEIGHTED AUC':<22}  {aggregate['weighted_auc']:>5.3f}")
    print(f"{'MACRO F1':<22}  {aggregate['macro_f1']:>5.3f}")
    print("=" * 75 + "\n")
