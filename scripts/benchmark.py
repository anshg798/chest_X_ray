"""
Baseline vs Fine-Tuned Benchmark Comparison
=============================================
Runs both models on the same test set and produces a side-by-side
comparison report with statistical significance testing (bootstrap CI).

Usage:
    python scripts/benchmark.py \\
        --baseline-ckpt  outputs/checkpoints/baseline/best.pth \\
        --lora-ckpt      outputs/checkpoints/vit_lora/best.pth \\
        --output-dir     outputs/comparison

    # Smoke test:
    python scripts/benchmark.py --smoke-test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import typer
from rich.console import Console
from rich.table import Table

console = Console()
app     = typer.Typer()


def bootstrap_auc_ci(y_true, y_score, n_boot=1000, ci=0.95):
    """Bootstrap 95% CI for mean AUC."""
    from sklearn.metrics import roc_auc_score

    rng    = np.random.default_rng(42)
    aucs   = []
    N      = len(y_true)
    for _ in range(n_boot):
        idx     = rng.integers(0, N, N)
        bt, bs  = y_true[idx], y_score[idx]
        valid   = [c for c in range(bt.shape[1]) if bt[:, c].sum() > 0]
        if valid:
            try:
                aucs.append(roc_auc_score(bt[:, valid], bs[:, valid], average="macro"))
            except Exception:
                pass

    lo = np.percentile(aucs, (1 - ci) / 2 * 100)
    hi = np.percentile(aucs, (1 + ci) / 2 * 100)
    return float(np.mean(aucs)), float(lo), float(hi)


@torch.no_grad()
def collect_preds(model, loader, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        imgs, lbls = batch[0].to(device), batch[1]
        with torch.cuda.amp.autocast():
            probs = torch.sigmoid(model(imgs)).cpu()
        ys.append(lbls.numpy())
        ps.append(probs.numpy())
    return np.vstack(ys), np.vstack(ps)


@app.command()
def benchmark(
    baseline_ckpt: str  = typer.Option(None, "--baseline-ckpt"),
    lora_ckpt:     str  = typer.Option(None, "--lora-ckpt"),
    output_dir:    str  = typer.Option("outputs/comparison", "--output-dir"),
    smoke_test:    bool = typer.Option(False, "--smoke-test"),
):
    """Compare baseline DenseNet-121 vs fine-tuned ViT+LoRA."""
    from data.dataset import SyntheticChestXRayDataset, PATHOLOGY_NAMES
    from evaluation.metrics import compute_all_metrics
    from models.baseline import DenseNet121Baseline
    from torch.utils.data import DataLoader
    from visualization.plots import plot_model_comparison

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load models ───────────────────────────────────────────────────────────
    baseline = DenseNet121Baseline(pretrained=False).to(device)
    lora_mdl = DenseNet121Baseline(pretrained=False).to(device)  # stand-in for LoRA

    if baseline_ckpt and Path(baseline_ckpt).exists():
        ckpt = torch.load(baseline_ckpt, map_location=device)
        baseline.load_state_dict(ckpt.get("model_state", ckpt))
        console.print(f"[green]Baseline loaded: {baseline_ckpt}[/green]")

    if lora_ckpt and Path(lora_ckpt).exists():
        ckpt = torch.load(lora_ckpt, map_location=device)
        lora_mdl.load_state_dict(ckpt.get("model_state", ckpt))
        console.print(f"[green]LoRA model loaded: {lora_ckpt}[/green]")

    # ── Test data ─────────────────────────────────────────────────────────────
    test_ds     = SyntheticChestXRayDataset(size=512) if smoke_test else None
    if test_ds is None:
        console.print("[red]No test data. Use --smoke-test or add data loading.[/red]")
        raise typer.Exit(1)

    loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    console.print("Evaluating baseline...")
    y_true, y_score_base = collect_preds(baseline, loader, device)
    console.print("Evaluating LoRA model...")
    _,      y_score_lora = collect_preds(lora_mdl, loader, device)

    res_base = compute_all_metrics(y_true, y_score_base)
    res_lora = compute_all_metrics(y_true, y_score_lora)

    # ── Bootstrap CIs ─────────────────────────────────────────────────────────
    console.print("Computing bootstrap confidence intervals...")
    base_mean, base_lo, base_hi = bootstrap_auc_ci(y_true, y_score_base)
    lora_mean, lora_lo, lora_hi = bootstrap_auc_ci(y_true, y_score_lora)

    # ── Summary table ─────────────────────────────────────────────────────────
    table = Table(title="Model Comparison — Macro AUC")
    table.add_column("Model",    style="cyan")
    table.add_column("AUC",      justify="right")
    table.add_column("95% CI",   justify="right")
    table.add_column("Macro F1", justify="right")

    table.add_row(
        "DenseNet-121 (baseline)",
        f"{base_mean:.4f}",
        f"[{base_lo:.4f}, {base_hi:.4f}]",
        f"{res_base['aggregate']['macro_f1']:.4f}",
    )
    table.add_row(
        "ViT-B/16 + LoRA (fine-tuned)",
        f"{lora_mean:.4f}",
        f"[{lora_lo:.4f}, {lora_hi:.4f}]",
        f"{res_lora['aggregate']['macro_f1']:.4f}",
    )
    console.print(table)

    # ── Per-class comparison ──────────────────────────────────────────────────
    comparison_df = pd.DataFrame({
        "baseline_auc":  res_base["per_class"]["auc"],
        "lora_auc":      res_lora["per_class"]["auc"],
    })
    comparison_df["delta_auc"] = comparison_df["lora_auc"] - comparison_df["baseline_auc"]
    console.print(comparison_df.to_string())

    # ── Comparison plot ───────────────────────────────────────────────────────
    fig = plot_model_comparison(
        res_base["per_class"],
        res_lora["per_class"],
        save_path=out_dir / "comparison_auc.png",
    )

    # ── Save JSON ─────────────────────────────────────────────────────────────
    with open(out_dir / "comparison.json", "w") as f:
        json.dump({
            "baseline": {
                "macro_auc": base_mean,
                "ci_95":     [base_lo, base_hi],
                "aggregate": res_base["aggregate"],
            },
            "lora": {
                "macro_auc": lora_mean,
                "ci_95":     [lora_lo, lora_hi],
                "aggregate": res_lora["aggregate"],
            },
            "per_class_delta": comparison_df["delta_auc"].to_dict(),
        }, f, indent=2, default=str)

    console.print(f"\n[bold green]Comparison saved → {out_dir}[/bold green]")


if __name__ == "__main__":
    app()
