#!/usr/bin/env python3
"""
NIMATrainer - improved training loop for NIMA-style models.

Improvements / fixes over the minimal snippet you provided:
- Correct import path for EMDLoss (relative import inside package)
- Proper device handling (accepts str or torch.device)
- Configurable optimizer, scheduler, batch_size, num_workers, grad_clip
- Optional validation loop and checkpoint saving
- Mixed-precision (AMP) support for faster training on modern GPUs
- Basic progress reporting and epoch-level average loss
- Returns training history for plotting/inspection

Usage (from package root):
    from selector.src.train.nima_trainer import NIMATrainer
    trainer = NIMATrainer(model, device="cuda", lr=1e-4)
    trainer.train(train_dataset, val_dataset=val_dataset, epochs=10, batch_size=32)

Note: this file uses a relative import to the EMDLoss defined in selector/src/losses/emd_loss.py
"""

from typing import Optional, Dict, Any
import os
import math
import time
import logging

import torch
from torch.utils.data import DataLoader

# Relative import to losses module in package
from ..losses.emd_loss import EMDLoss

logger = logging.getLogger(__name__)


class NIMATrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[torch.device | str] = "cpu",
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        optimizer_cls: torch.optim.Optimizer = torch.optim.Adam,
        loss_fn: Optional[torch.nn.Module] = None,
        use_amp: bool = False,
    ):
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.model = model.to(self.device)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.use_amp = bool(use_amp)

        self.optimizer = optimizer_cls(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.loss_fn = loss_fn if loss_fn is not None else EMDLoss(apply_softmax=True, normalize_target=True, reduction="mean")

        # Optional scheduler placeholder (user can set later)
        self.scheduler = None

        # AMP scaler
        self.scaler = torch.cuda.amp.GradScaler() if (self.use_amp and self.device.type == "cuda") else None

    def set_scheduler(self, scheduler: torch.optim.lr_scheduler._LRScheduler):
        self.scheduler = scheduler

    def save_checkpoint(self, path: str, epoch: int, extra: Optional[Dict[str, Any]] = None):
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr": self.lr,
        }
        if self.scheduler is not None:
            try:
                state["scheduler_state_dict"] = self.scheduler.state_dict()
            except Exception:
                pass
        if extra:
            state.update(extra)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(state, path)
        logger.info("Saved checkpoint to %s", path)

    def load_checkpoint(self, path: str, map_location: Optional[torch.device | str] = None):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        map_loc = map_location or self.device
        ckpt = torch.load(path, map_location=map_loc)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                logger.warning("Failed to load optimizer state: %s", e)
        if "scheduler_state_dict" in ckpt and self.scheduler is not None:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                logger.debug("Failed to load scheduler state")
        logger.info("Loaded checkpoint from %s (epoch=%s)", path, ckpt.get("epoch"))

    def train(
        self,
        train_dataset,
        val_dataset: Optional[torch.utils.data.Dataset] = None,
        epochs: int = 10,
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: Optional[bool] = None,
        grad_clip: Optional[float] = None,
        save_every: Optional[int] = None,
        checkpoint_dir: str = "checkpoints",
    ) -> Dict[str, Any]:
        """
        Train the model.

        Returns:
            history dict containing 'train_loss' and optional 'val_loss' lists.
        """
        pin_memory = pin_memory if pin_memory is not None else (self.device.type == "cuda")

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
        val_loader = None
        if val_dataset is not None:
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=max(0, num_workers // 2), pin_memory=pin_memory)

        history = {"train_loss": [], "val_loss": [] if val_loader is not None else None}
        self.model.train()

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            batch_count = 0
            t0 = time.time()

            for images, targets in train_loader:
                images = images.to(self.device, non_blocking=pin_memory)
                targets = targets.to(self.device, non_blocking=pin_memory)

                self.optimizer.zero_grad()

                if self.scaler is not None:
                    with torch.cuda.amp.autocast():
                        preds = self.model(images)
                        loss = self.loss_fn(preds, targets)
                    self.scaler.scale(loss).backward()
                    if grad_clip is not None and grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    preds = self.model(images)
                    loss = self.loss_fn(preds, targets)
                    loss.backward()
                    if grad_clip is not None and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    self.optimizer.step()

                batch_loss = float(loss.item())
                epoch_loss += batch_loss
                batch_count += 1

            avg_train_loss = epoch_loss / max(1, batch_count)
            history["train_loss"].append(avg_train_loss)

            # optional scheduler step (per epoch)
            if self.scheduler is not None:
                try:
                    self.scheduler.step()
                except Exception:
                    logger.debug("Scheduler step failed")

            # Validation
            if val_loader is not None:
                val_loss = self._evaluate(val_loader)
                history["val_loss"].append(val_loss)
                logger.info("Epoch %d/%d | Train Loss: %.6f | Val Loss: %.6f | Time: %.1fs", epoch, epochs, avg_train_loss, val_loss, time.time() - t0)
            else:
                logger.info("Epoch %d/%d | Train Loss: %.6f | Time: %.1fs", epoch, epochs, avg_train_loss, time.time() - t0)

            # Save checkpoint
            if save_every is not None and save_every > 0 and epoch % save_every == 0:
                ckpt_path = os.path.join(checkpoint_dir, f"nima_epoch_{epoch}.pth")
                self.save_checkpoint(ckpt_path, epoch)

        return history

    def _evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for images, targets in loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                preds = self.model(images)
                loss = self.loss_fn(preds, targets)
                total += float(loss.item()) * images.size(0)
                count += images.size(0)
        self.model.train()
        return float(total / max(1, count))