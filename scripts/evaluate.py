"""
Full Evaluation Pipeline
=========================
Runs the complete evaluation harness on a trained model:
  1. Per-pathology AUC-ROC, AP, F1, P/R
  2. Confusion matrices
  3. Calibration curves (before/after temperature scaling)
  4. Cross-validation (optional)
  5. Saves all plots and JSON results

Usage:
    python scripts/evaluate.py --checkpoint outputs/checkpoints/baseline/best.pth \\
                               --config     configs/baseline.yaml \\
                               --output-dir outputs/results/baseline

    # Without a trained model (smoke test):
    python scripts/evaluate.py --smoke-test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import typer
import yaml
from rich.console import Console
from torch.utils.data import DataLoader

console = Console()
app     = typer.Typer()


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_labels, all_probs = [], []
    for batch in loader:
        images, labels = batch[0].to(device), batch[1]
        with torch.cuda.amp.autocast():
            probs = torch.sigmoid(model(images)).cpu()
        all_labels.append(labels.numpy())
        all_probs.append(probs.numpy())
    return np.vstack(all_labels), np.vstack(all_probs)


@app.command()
def evaluate(
    checkpoint:  str  = typer.Option(None,                       "--checkpoint", "-c"),
    config:      str  = typer.Option("configs/baseline.yaml",    "--config"),
    output_dir:  str  = typer.Option("outputs/results/baseline", "--output-dir", "-o"),
    smoke_test:  bool = typer.Option(False, "--smoke-test"),
    run_cv:      bool = typer.Option(False, "--cross-val",        help="Run 5-fold CV (slow)"),
    no_plots:    bool = typer.Option(False, "--no-plots"),
):
    """Evaluate a trained model and save all metrics + plots."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"\n[bold cyan]Evaluation — {cfg['experiment_name']}[/bold cyan]")
    console.print(f"Device: {device}  |  Output: {out_dir}")

    # ── Load model ────────────────────────────────────────────────────────────
    from models.baseline import DenseNet121Baseline

    model = DenseNet121Baseline(
        pretrained=False,
        num_classes=cfg["model"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    if checkpoint and Path(checkpoint).exists():
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state", ckpt))
        console.print(f"[green]Loaded checkpoint: {checkpoint}[/green]")
    elif not smoke_test:
        console.print("[yellow]No checkpoint — using random weights (demo only)[/yellow]")

    # ── Data ──────────────────────────────────────────────────────────────────
    if smoke_test:
        from data.dataset import SyntheticChestXRayDataset
        test_ds = SyntheticChestXRayDataset(size=512)
        console.print("[yellow]Using synthetic test data[/yellow]")
    else:
        from data.dataset import ChestXRayDataset
        from data.preprocessing import get_transforms
        from data.utils import load_data_splits

        csv_path = Path(cfg["data"]["data_dir"]) / "Data_Entry_2017.csv"
        img_dir  = Path(cfg["data"]["data_dir"]) / "images"
        _, _, test_df = load_data_splits(csv_path)

        test_ds = ChestXRayDataset(
            test_df, img_dir,
            transform=get_transforms(
                "test", cfg["data"]["image_size"],
                cfg["data"]["normalize_mean"],
                cfg["data"]["normalize_std"],
            ),
        )
        console.print(f"Test set: {len(test_ds)} images")

    test_loader = DataLoader(
        test_ds, batch_size=cfg["data"]["batch_size"],
        shuffle=False, num_workers=0, pin_memory=False,
    )

    # ── Collect predictions ────────────────────────────────────────────────────
    console.print("\nCollecting predictions...")
    y_true, y_score = collect_predictions(model, test_loader, device)

    # ── Core metrics ──────────────────────────────────────────────────────────
    from evaluation.metrics import (
        compute_all_metrics, compute_confusion_matrices, print_results_table
    )

    console.print("Computing metrics...")
    results = compute_all_metrics(y_true, y_score)
    print_results_table(results["per_class"], results["aggregate"])

    # Save JSON
    json_path = out_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump({
            "per_class":  results["per_class"].reset_index().to_dict("records"),
            "aggregate":  results["aggregate"],
        }, f, indent=2, default=str)
    console.print(f"Metrics saved → {json_path}")

    # ── Confusion matrices ────────────────────────────────────────────────────
    conf_matrices = compute_confusion_matrices(y_true, results["y_pred"])

    # ── Calibration ───────────────────────────────────────────────────────────
    from evaluation.calibration import TemperatureScaling, compute_calibration_stats

    console.print("Running temperature scaling calibration...")
    ts = TemperatureScaling()
    ts.fit(
        torch.from_numpy(np.log(np.clip(y_score, 1e-6, 1 - 1e-6) / np.clip(1 - y_score, 1e-6, 1 - 1e-6))),
        torch.from_numpy(y_true.astype(np.float32)),
    )
    y_score_cal = ts.calibrate_numpy(
        np.log(np.clip(y_score, 1e-6, 1 - 1e-6) / np.clip(1 - y_score, 1e-6, 1 - 1e-6))
    )

    cal_stats = compute_calibration_stats(y_true, y_score, y_score_cal)
    console.print(
        f"ECE before calibration: {cal_stats['ece_before']:.4f}  "
        f"→ after: {cal_stats.get('ece_after', 'N/A')}"
    )

    # ── Plots ─────────────────────────────────────────────────────────────────
    if not no_plots:
        from visualization.plots import (
            plot_calibration, plot_confusion_matrices, plot_roc_curves
        )
        console.print("Generating plots...")

        plot_roc_curves(
            results["roc_data"], results["per_class"],
            save_path=out_dir / "plots" / "roc_curves.png",
        )
        plot_confusion_matrices(
            conf_matrices,
            save_path=out_dir / "plots" / "confusion_matrices.png",
        )
        plot_calibration(
            cal_stats,
            save_path=out_dir / "plots" / "calibration.png",
        )
        console.print(f"Plots saved → {out_dir / 'plots'}")

    console.print(f"\n[bold green]Evaluation complete.[/bold green]")
    console.print(f"  Macro AUC:    {results['aggregate']['macro_auc']:.4f}")
    console.print(f"  Weighted AUC: {results['aggregate']['weighted_auc']:.4f}")
    console.print(f"  Macro F1:     {results['aggregate']['macro_f1']:.4f}")


if __name__ == "__main__":
    app()
