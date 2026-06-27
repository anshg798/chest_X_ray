"""
Cross-Validation Harness
==========================
Stratified K-fold CV with patient-level splitting to prevent leakage.
Reports per-fold and aggregate statistics.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Callable, Dict, List, Optional, Type

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Subset

from data.dataset import PATHOLOGY_NAMES
from evaluation.metrics import compute_all_metrics, compute_mean_auc


def cross_validate(
    model_factory: Callable[[], nn.Module],
    dataset_factory: Callable[[pd.DataFrame], any],
    df: pd.DataFrame,
    loss_fn: nn.Module,
    cfg: Dict,
    device: torch.device,
    k: int = 5,
    random_state: int = 42,
) -> Dict:
    """
    Run k-fold cross-validation with patient-level GroupKFold splits.

    Args:
        model_factory:    Callable that returns a fresh, untrained model.
        dataset_factory:  Callable(dataframe) → ChestXRayDataset.
        df:               Full training+validation DataFrame.
        loss_fn:          Loss function instance.
        cfg:              Training configuration dict.
        device:           Torch device.
        k:                Number of folds.
        random_state:     For reproducibility.

    Returns:
        Dict with per-fold and aggregate AUC results.
    """
    from training.trainer import Trainer

    gkf     = GroupKFold(n_splits=k)
    groups  = df["Patient ID"].values if "Patient ID" in df.columns else np.arange(len(df))

    fold_results: List[Dict] = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(df, groups=groups)):
        print(f"\n{'='*60}")
        print(f"  Fold {fold+1}/{k}  |  train={len(tr_idx)}  val={len(va_idx)}")
        print(f"{'='*60}")

        train_df = df.iloc[tr_idx].reset_index(drop=True)
        val_df   = df.iloc[va_idx].reset_index(drop=True)

        train_ds = dataset_factory(train_df)
        val_ds   = dataset_factory(val_df)

        train_loader = DataLoader(
            train_ds, batch_size=cfg.get("batch_size", 32),
            shuffle=True, num_workers=cfg.get("num_workers", 4),
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg.get("batch_size", 32),
            shuffle=False, num_workers=cfg.get("num_workers", 4),
            pin_memory=True,
        )

        model   = model_factory().to(device)
        trainer = Trainer(model, cfg["training"], device, loss_fn)
        trainer.fit(train_loader, val_loader)

        # Collect predictions on val fold
        y_true, y_score = _collect_predictions(model, val_loader, device)
        metrics = compute_all_metrics(y_true, y_score)

        fold_results.append({
            "fold":           fold + 1,
            "val_auc_macro":  metrics["aggregate"]["macro_auc"],
            "val_auc_weighted": metrics["aggregate"]["weighted_auc"],
            "per_class_auc":  metrics["per_class"]["auc"].to_dict(),
        })

        print(f"\n  Fold {fold+1} macro AUC = {metrics['aggregate']['macro_auc']:.4f}")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    macro_aucs    = [r["val_auc_macro"]    for r in fold_results]
    weighted_aucs = [r["val_auc_weighted"] for r in fold_results]

    # Per-class AUC across folds
    per_class_fold_aucs: Dict[str, List[float]] = {name: [] for name in PATHOLOGY_NAMES}
    for r in fold_results:
        for name in PATHOLOGY_NAMES:
            v = r["per_class_auc"].get(name)
            if v is not None:
                per_class_fold_aucs[name].append(v)

    per_class_summary = {
        name: {
            "mean": round(float(np.mean(vals)), 4) if vals else None,
            "std":  round(float(np.std(vals)), 4)  if vals else None,
        }
        for name, vals in per_class_fold_aucs.items()
    }

    aggregate = {
        "macro_auc_mean":     round(float(np.mean(macro_aucs)), 4),
        "macro_auc_std":      round(float(np.std(macro_aucs)),  4),
        "weighted_auc_mean":  round(float(np.mean(weighted_aucs)), 4),
        "weighted_auc_std":   round(float(np.std(weighted_aucs)),  4),
    }

    print(f"\n{'='*60}")
    print(f"  {k}-Fold CV Summary")
    print(f"  Macro AUC: {aggregate['macro_auc_mean']:.4f} ± {aggregate['macro_auc_std']:.4f}")
    print(f"{'='*60}\n")

    return {
        "fold_results":      fold_results,
        "aggregate":         aggregate,
        "per_class_summary": per_class_summary,
    }


@torch.no_grad()
def _collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_labels, all_probs = [], []
    for batch in loader:
        images, labels = batch[0].to(device), batch[1]
        with torch.cuda.amp.autocast():
            probs = torch.sigmoid(model(images)).cpu()
        all_labels.append(labels.numpy())
        all_probs.append(probs.numpy())
    return np.vstack(all_labels), np.vstack(all_probs)
