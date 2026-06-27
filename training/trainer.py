"""
Training Loop
==============
Handles:
  - Mixed-precision (AMP) training
  - Gradient clipping + accumulation
  - LR warm-up → cosine annealing
  - Early stopping on val mean AUC
  - Checkpointing (best + last)
  - TensorBoard logging
  - Progressive backbone unfreezing
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.dataset import PATHOLOGY_NAMES


class EarlyStopping:
    """Stop training when the monitored metric hasn't improved."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4, mode: str = "max") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = -np.inf if mode == "max" else np.inf
        self.should_stop = False

    def step(self, value: float) -> bool:
        improved = (
            value > self.best_value + self.min_delta
            if self.mode == "max"
            else value < self.best_value - self.min_delta
        )
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved


class Trainer:
    """
    Unified trainer for DenseNet-121 and ViT-LoRA models.

    Usage::

        trainer = Trainer(model, cfg, device)
        history = trainer.fit(train_loader, val_loader)
        trainer.save_checkpoint("best.pth")
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: dict,
        device: torch.device,
        loss_fn: Optional[nn.Module] = None,
        writer: Optional[SummaryWriter] = None,
    ) -> None:
        self.model    = model.to(device)
        self.cfg      = cfg
        self.device   = device
        self.loss_fn  = loss_fn or nn.BCEWithLogitsLoss()
        self.writer   = writer

        self._build_optimizer()
        self._build_scheduler()

        self.scaler     = torch.cuda.amp.GradScaler(enabled=cfg.get("mixed_precision", True))
        self.early_stop = EarlyStopping(patience=cfg.get("patience", 7))
        self.history: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_auc": []}
        self.best_state: Optional[Dict] = None
        self.best_auc   = 0.0
        self.epoch      = 0

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _build_optimizer(self) -> None:
        lr   = self.cfg.get("lr", 1e-4)
        wd   = self.cfg.get("weight_decay", 1e-5)
        name = self.cfg.get("optimizer", "adam").lower()

        # Use differential LR if model exposes get_param_groups
        if hasattr(self.model, "get_param_groups"):
            params = self.model.get_param_groups(lr)
        else:
            params = self.model.parameters()

        if name == "adam":
            self.optimizer = Adam(params, lr=lr, weight_decay=wd)
        elif name == "adamw":
            self.optimizer = AdamW(params, lr=lr, weight_decay=wd)
        else:
            raise ValueError(f"Unknown optimizer: {name!r}")

    def _build_scheduler(self) -> None:
        epochs       = self.cfg.get("epochs", 30)
        warmup       = self.cfg.get("warmup_epochs", 2)
        sched_name   = self.cfg.get("scheduler", "cosine_annealing")

        if sched_name == "cosine_annealing":
            cosine = CosineAnnealingLR(self.optimizer, T_max=epochs - warmup, eta_min=1e-7)
            if warmup > 0:
                warmup_sched = LinearLR(
                    self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
                )
                self.scheduler = SequentialLR(
                    self.optimizer,
                    schedulers=[warmup_sched, cosine],
                    milestones=[warmup],
                )
            else:
                self.scheduler = cosine
        else:
            self.scheduler = None

    # ── Training ──────────────────────────────────────────────────────────────

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss   = 0.0
        accumulate   = self.cfg.get("accumulate_grad_batches", 1)
        clip         = self.cfg.get("gradient_clip", 1.0)

        self.optimizer.zero_grad()

        for step, batch in enumerate(tqdm(loader, desc=f"  Train epoch {self.epoch+1}", leave=False)):
            images, labels = batch[0].to(self.device), batch[1].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(images)
                loss   = self.loss_fn(logits, labels) / accumulate

            self.scaler.scale(loss).backward()

            if (step + 1) % accumulate == 0 or (step + 1) == len(loader):
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * accumulate

        return total_loss / len(loader)

    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        all_labels  = []
        all_probs   = []
        total_loss  = 0.0

        for batch in tqdm(loader, desc=f"  Val   epoch {self.epoch+1}", leave=False):
            images, labels = batch[0].to(self.device), batch[1].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(images)
                loss   = self.loss_fn(logits, labels)

            total_loss += loss.item()
            all_labels.append(labels.cpu().numpy())
            all_probs.append(torch.sigmoid(logits).cpu().numpy())

        y_true  = np.vstack(all_labels)
        y_score = np.vstack(all_probs)

        # Mean AUC across classes with ≥1 positive
        aucs = []
        for c in range(y_true.shape[1]):
            if y_true[:, c].sum() > 0:
                aucs.append(roc_auc_score(y_true[:, c], y_score[:, c]))
        mean_auc = float(np.mean(aucs)) if aucs else 0.0

        return total_loss / len(loader), mean_auc

    # ── Full training loop ────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: Optional[int] = None,
    ) -> Dict[str, list]:
        """
        Run the full training loop.

        Returns: history dict with train_loss / val_loss / val_auc per epoch.
        """
        max_epochs = max_epochs or self.cfg.get("epochs", 30)
        freeze_for = self.cfg.get("freeze_backbone_epochs", 0)

        if freeze_for > 0 and hasattr(self.model, "freeze_backbone"):
            print(f"  Freezing backbone for first {freeze_for} epochs")
            self.model.freeze_backbone()

        for epoch in range(max_epochs):
            self.epoch = epoch

            # Progressive unfreezing
            if freeze_for > 0 and epoch == freeze_for and hasattr(self.model, "unfreeze_backbone"):
                print(f"  Unfreezing backbone at epoch {epoch}")
                self.model.unfreeze_backbone()

            t0          = time.time()
            train_loss  = self._train_epoch(train_loader)
            val_loss, val_auc = self._val_epoch(val_loader)

            if self.scheduler:
                self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_auc"].append(val_auc)

            elapsed = time.time() - t0
            lr_now  = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch+1:03d}/{max_epochs}  "
                f"loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val_auc={val_auc:.4f}  lr={lr_now:.2e}  "
                f"({elapsed:.0f}s)"
            )

            # TensorBoard
            if self.writer:
                self.writer.add_scalar("Loss/train", train_loss, epoch)
                self.writer.add_scalar("Loss/val",   val_loss,   epoch)
                self.writer.add_scalar("AUC/val",    val_auc,    epoch)
                self.writer.add_scalar("LR",         lr_now,     epoch)

            # Checkpoint
            improved = self.early_stop.step(val_auc)
            if improved:
                self.best_auc   = val_auc
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                print(f"  ✓ New best val AUC: {val_auc:.4f}")

            if self.early_stop.should_stop:
                print(f"  Early stopping triggered after {epoch+1} epochs")
                break

        # Restore best weights
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
            print(f"\nRestored best model (val AUC={self.best_auc:.4f})")

        return self.history

    # ── Checkpointing ─────────────────────────────────────────────────────────

    def save_checkpoint(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch":        self.epoch,
            "model_state":  self.model.state_dict(),
            "optimizer":    self.optimizer.state_dict(),
            "history":      self.history,
            "best_auc":     self.best_auc,
            "cfg":          self.cfg,
        }, path)
        print(f"Checkpoint saved → {path}")

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.history  = ckpt.get("history", self.history)
        self.best_auc = ckpt.get("best_auc", 0.0)
        self.epoch    = ckpt.get("epoch", 0)
        print(f"Loaded checkpoint from {path}  (epoch={self.epoch}, best_auc={self.best_auc:.4f})")
