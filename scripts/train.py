"""
Training Entry Point
=====================
Usage:
    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/vit_lora.yaml --device cuda:0
    python scripts/train.py --config configs/baseline.yaml --smoke-test
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import typer
import yaml
from rich.console import Console
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.dataset import ChestXRayDataset, SyntheticChestXRayDataset
from data.preprocessing import get_transforms
from data.utils import compute_class_weights, load_data_splits
from models.baseline import DenseNet121Baseline
from models.losses import build_loss
from models.vit_lora import ViTLoRAModel
from training.trainer import Trainer

console = Console()
app     = typer.Typer()


def build_model(cfg: dict) -> torch.nn.Module:
    name = cfg["model"]["name"]
    if name == "densenet121":
        return DenseNet121Baseline(
            num_classes=cfg["model"]["num_classes"],
            pretrained=cfg["model"]["pretrained"],
            dropout=cfg["model"]["dropout"],
        )
    if name == "vit_b16_lora":
        model = ViTLoRAModel(
            backbone=cfg["model"]["backbone"],
            num_classes=cfg["model"]["num_classes"],
            lora_r=cfg["model"]["lora_r"],
            lora_alpha=cfg["model"]["lora_alpha"],
            lora_dropout=cfg["model"]["lora_dropout"],
            lora_target_modules=cfg["model"]["lora_target_modules"],
        )
        model.print_trainable_parameters()
        return model
    raise ValueError(f"Unknown model: {name!r}")


@app.command()
def train(
    config:     str = typer.Option("configs/baseline.yaml", "--config", "-c"),
    device:     str = typer.Option("auto",                  "--device", "-d"),
    smoke_test: bool = typer.Option(False, "--smoke-test",  help="Run on synthetic data (no download needed)"),
    resume:     str = typer.Option(None,   "--resume",      help="Resume from checkpoint path"),
):
    """Train a chest X-ray diagnosis model."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    console.print(f"\n[bold cyan]Experiment:[/bold cyan] {cfg['experiment_name']}")
    console.print(f"[bold cyan]Device:[/bold cyan]     {dev}")

    # ── Data ─────────────────────────────────────────────────────────────────
    if smoke_test:
        console.print("[yellow]Smoke-test mode: using synthetic data[/yellow]")
        train_ds = SyntheticChestXRayDataset(size=256, image_size=cfg["data"]["image_size"])
        val_ds   = SyntheticChestXRayDataset(size=64,  image_size=cfg["data"]["image_size"])
        pos_weight = None
    else:
        csv_path = Path(cfg["data"]["data_dir"]) / "Data_Entry_2017.csv"
        img_dir  = Path(cfg["data"]["data_dir"]) / "images"

        console.print(f"Loading data from {csv_path}...")
        train_df, val_df, test_df = load_data_splits(
            csv_path,
            train_frac=cfg["data"]["train_frac"],
            val_frac=cfg["data"]["val_frac"],
            test_frac=cfg["data"]["test_frac"],
        )

        mean = cfg["data"]["normalize_mean"]
        std  = cfg["data"]["normalize_std"]

        train_ds = ChestXRayDataset(
            train_df, img_dir,
            transform=get_transforms("train", cfg["data"]["image_size"], mean, std),
        )
        val_ds = ChestXRayDataset(
            val_df, img_dir,
            transform=get_transforms("val", cfg["data"]["image_size"], mean, std),
        )

        pos_weight = compute_class_weights(train_df, method="effective_num").to(dev)
        console.print(
            f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_df)}"
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=0 if smoke_test else cfg["data"]["num_workers"],
        pin_memory=str(dev) != "cpu",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=0 if smoke_test else cfg["data"]["num_workers"],
        pin_memory=str(dev) != "cpu",
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg)
    params = model.count_parameters()
    console.print(
        f"[bold]Model parameters:[/bold]  "
        f"total={params['total']:,}  trainable={params['trainable']:,}"
    )

    # ── Loss ──────────────────────────────────────────────────────────────────
    loss_fn = build_loss(
        cfg["loss"]["name"],
        pos_weight=pos_weight,
        focal_gamma=cfg["loss"].get("focal_gamma", 2.0),
        focal_alpha=cfg["loss"].get("focal_alpha", 0.25),
    )
    loss_fn = loss_fn.to(dev)

    # ── TensorBoard ───────────────────────────────────────────────────────────
    tb_dir  = Path(cfg["paths"]["results_dir"]) / "tensorboard"
    writer  = SummaryWriter(log_dir=tb_dir)

    # ── Trainer ───────────────────────────────────────────────────────────────
    training_cfg = {
        **cfg["training"],
        "batch_size":            cfg["data"]["batch_size"],
        "freeze_backbone_epochs": cfg["model"].get("freeze_backbone_epochs", 0),
    }
    trainer = Trainer(model, training_cfg, dev, loss_fn, writer)

    if resume:
        trainer.load_checkpoint(resume)

    if smoke_test:
        training_cfg["epochs"] = 2

    console.print("\n[bold green]Starting training...[/bold green]\n")
    history = trainer.fit(train_loader, val_loader)

    # ── Save ──────────────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(ckpt_dir / "best.pth")

    writer.close()
    console.print(f"\n[bold green]Training complete.[/bold green]  Best val AUC = {trainer.best_auc:.4f}")


if __name__ == "__main__":
    app()
