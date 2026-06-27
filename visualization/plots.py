"""
Evaluation Plots
=================
Publication-quality figures for:
  - Per-class ROC curves with AUC annotations
  - Confusion matrices (per pathology)
  - Calibration curves (before / after temperature scaling)
  - Training curves (loss / AUC over epochs)
  - Baseline vs fine-tuned comparison bar chart
  - SHAP summary plots
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from data.dataset import PATHOLOGY_NAMES

plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       10,
    "axes.titlesize":  11,
    "axes.labelsize":  10,
    "figure.dpi":      120,
})


# ── ROC curves ────────────────────────────────────────────────────────────────


def plot_roc_curves(
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    per_class_auc: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    cols: int = 4,
) -> plt.Figure:
    """
    Plot per-pathology ROC curves in a grid layout.

    Args:
        roc_data:       {class_name: (fpr, tpr)} from compute_all_metrics.
        per_class_auc:  DataFrame with 'auc' column indexed by class name.
        save_path:      Optional file path for saving.
        cols:           Number of columns in the grid.
    """
    classes  = list(roc_data.keys())
    rows     = (len(classes) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5))
    axes     = np.array(axes).flatten()

    colors = plt.cm.tab20(np.linspace(0, 1, len(classes)))

    for i, (cls, color) in enumerate(zip(classes, colors)):
        ax       = axes[i]
        fpr, tpr = roc_data[cls]
        auc_val  = per_class_auc.loc[cls, "auc"] if cls in per_class_auc.index else None

        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"AUC = {auc_val:.3f}" if auc_val else "N/A")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
        ax.fill_between(fpr, tpr, alpha=0.1, color=color)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.05])
        ax.set_title(cls, fontweight="bold")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.3)

    # Hide empty axes
    for ax in axes[len(classes):]:
        ax.axis("off")

    fig.suptitle("Per-Pathology ROC Curves", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Confusion matrices ────────────────────────────────────────────────────────


def plot_confusion_matrices(
    conf_matrices: Dict[str, np.ndarray],
    save_path: Optional[str | Path] = None,
    cols: int = 4,
    normalize: bool = True,
) -> plt.Figure:
    """
    Plot per-pathology binary confusion matrices.
    """
    classes  = list(conf_matrices.keys())
    rows     = (len(classes) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.8))
    axes     = np.array(axes).flatten()

    for i, cls in enumerate(classes):
        ax  = axes[i]
        cm  = conf_matrices[cls].astype(float)
        if normalize:
            cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
            sns.heatmap(cm_norm, annot=cm.astype(int), fmt="d",
                        cmap="Blues", ax=ax, vmin=0, vmax=1,
                        annot_kws={"size": 9})
            ax.set_title(f"{cls}\n(row-normalised)", fontsize=9)
        else:
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title(cls, fontsize=9)

        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("True", fontsize=8)
        ax.set_xticklabels(["Neg", "Pos"], fontsize=8)
        ax.set_yticklabels(["Neg", "Pos"], fontsize=8, rotation=0)

    for ax in axes[len(classes):]:
        ax.axis("off")

    fig.suptitle("Per-Pathology Confusion Matrices", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Calibration curves ────────────────────────────────────────────────────────


def plot_calibration(
    cal_stats: Dict,
    save_path: Optional[str | Path] = None,
    max_classes: int = 8,
) -> plt.Figure:
    """
    Plot reliability diagrams (calibration curves) before and after
    temperature scaling.
    """
    before = cal_stats.get("per_class_before", {})
    after  = cal_stats.get("per_class_after",  {})
    classes = list(before.keys())[:max_classes]

    has_after = bool(after)
    ncols     = 2 if has_after else 1
    nrows     = (len(classes) + 1) // 2 + (1 if has_after else 0)
    nrows     = max(nrows, 2)

    fig, axes = plt.subplots(nrows, ncols * 2, figsize=(14, nrows * 3))
    axes_flat = axes.flatten()

    for i, cls in enumerate(classes):
        for j, (label, data) in enumerate([("Before", before), ("After", after)]):
            if not has_after and j == 1:
                break
            ax = axes_flat[i * (2 if has_after else 1) + j]
            if cls not in data:
                ax.axis("off")
                continue
            frac_pos, mean_pred = data[cls]
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
            ax.plot(mean_pred, frac_pos, "s-", color="royalblue", lw=1.5, label=label)
            ax.set_title(f"{cls} ({label})", fontsize=8)
            ax.set_xlabel("Mean predicted prob", fontsize=7)
            ax.set_ylabel("Fraction of positives", fontsize=7)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)

    ece_before = cal_stats.get("ece_before", "N/A")
    ece_after  = cal_stats.get("ece_after",  "N/A")
    title = f"Calibration Curves  |  ECE before={ece_before}"
    if has_after:
        title += f"  after={ece_after}"

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Training curves ───────────────────────────────────────────────────────────


def plot_training_curves(
    history: Dict[str, list],
    save_path: Optional[str | Path] = None,
    title: str = "Training Curves",
) -> plt.Figure:
    """Plot train/val loss and val AUC over epochs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train loss", color="steelblue")
    ax1.plot(epochs, history["val_loss"],   label="Val loss",   color="tomato")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_auc"], label="Val mean AUC", color="mediumseagreen")
    best_epoch = int(np.argmax(history["val_auc"])) + 1
    best_auc   = max(history["val_auc"])
    ax2.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best={best_auc:.4f}")
    ax2.set_title("Validation Mean AUC")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean AUC")
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Baseline vs fine-tuned comparison ────────────────────────────────────────


def plot_model_comparison(
    results_baseline: pd.DataFrame,
    results_finetuned: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    metric: str = "auc",
) -> plt.Figure:
    """
    Side-by-side bar chart comparing per-class AUC between two models.
    """
    classes = results_baseline.index.tolist()
    x       = np.arange(len(classes))
    width   = 0.35

    base_vals = results_baseline[metric].fillna(0).values
    fine_vals = results_finetuned[metric].fillna(0).values

    fig, ax = plt.subplots(figsize=(14, 5))

    bars1 = ax.bar(x - width/2, base_vals, width, label="DenseNet-121 Baseline",
                   color="steelblue", alpha=0.8, edgecolor="white")
    bars2 = ax.bar(x + width/2, fine_vals, width, label="ViT-B/16 + LoRA",
                   color="tomato",     alpha=0.8, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel(f"{metric.upper()} Score")
    ax.set_ylim([0, 1.05])
    ax.set_title("Baseline vs Fine-Tuned ViT+LoRA — Per-Pathology AUC",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.axhline(0.5, color="gray", lw=1, linestyle="--", alpha=0.5, label="Random")
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate improvement
    for i, (bv, fv) in enumerate(zip(base_vals, fine_vals)):
        delta = fv - bv
        if abs(delta) > 0.01:
            ax.annotate(
                f"+{delta:.2f}" if delta > 0 else f"{delta:.2f}",
                xy=(x[i] + width/2, max(bv, fv) + 0.01),
                ha="center", fontsize=7,
                color="green" if delta > 0 else "red",
            )

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
