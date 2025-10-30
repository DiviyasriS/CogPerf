"""Training pipeline with advanced features.

Features:
- Data loaders with augmentation
- Learning rate scheduling (cosine annealing, warmup)
- Gradient accumulation
- Mixed precision training (AMP)
- Distributed training support (DDP-ready)
- Checkpoint saving/loading
- TensorBoard/WandB logging
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Dict, Any
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from loguru import logger

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TB_AVAILABLE = True
except ImportError:
    TB_AVAILABLE = False


@dataclass
class TrainerConfig:
    # Training
    max_epochs: int = 100
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Mixed precision
    use_amp: bool = True
    
    # Learning rate
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    use_cosine_schedule: bool = True
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 10
    keep_last_n_checkpoints: int = 3
    
    # Logging
    log_every_n_steps: int = 10
    use_wandb: bool = False
    use_tensorboard: bool = True
    experiment_name: str = "cogperf_experiment"
    
    # Distributed
    distributed: bool = False
    local_rank: int = 0


class Trainer:
    """Training orchestrator with all advanced features."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: TrainerConfig,
        loss_fn: Optional[Callable] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.loss_fn = loss_fn or nn.MSELoss()
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Setup learning rate scheduler
        self.scheduler = self._setup_scheduler()
        
        # Mixed precision
        self.scaler = GradScaler() if config.use_amp else None
        
        # Checkpointing
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Logging
        self.global_step = 0
        self.current_epoch = 0
        self._setup_logging()
        
        logger.info(f"Initialized Trainer on device={device}, "
                   f"AMP={config.use_amp}, distributed={config.distributed}")
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler with warmup and cosine annealing."""
        if self.config.warmup_epochs > 0:
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=self.config.warmup_epochs * len(self.train_loader)
            )
        else:
            warmup_scheduler = None
        
        if self.config.use_cosine_schedule:
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.max_epochs * len(self.train_loader),
                eta_min=self.config.learning_rate * 0.01
            )
        else:
            main_scheduler = None
        
        if warmup_scheduler and main_scheduler:
            return SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[self.config.warmup_epochs * len(self.train_loader)]
            )
        elif main_scheduler:
            return main_scheduler
        else:
            return None
    
    def _setup_logging(self):
        """Setup experiment tracking."""
        self.writer = None
        
        if self.config.use_tensorboard and TB_AVAILABLE:
            log_dir = Path("runs") / self.config.experiment_name
            self.writer = SummaryWriter(log_dir)
            logger.info(f"TensorBoard logging to {log_dir}")
        
        if self.config.use_wandb and WANDB_AVAILABLE:
            wandb.init(
                project="cogperf",
                name=self.config.experiment_name,
                config=self.config.__dict__
            )
            logger.info("W&B logging initialized")
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move batch to device
            if isinstance(batch, (tuple, list)):
                batch = [b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch]
                inputs, targets = batch[0], batch[1]
            elif isinstance(batch, dict):
                inputs = batch["input"].to(self.device)
                targets = batch["target"].to(self.device)
            else:
                raise ValueError("Unsupported batch format")
            
            # Forward pass with AMP
            if self.config.use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.loss_fn(outputs, targets)
                    loss = loss / self.config.gradient_accumulation_steps
            else:
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                loss = loss / self.config.gradient_accumulation_steps
            
            # Backward pass
            if self.config.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.config.use_amp:
                    self.scaler.unscale_(self.optimizer)
                
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm
                )
                
                # Optimizer step
                if self.config.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Scheduler step
                if self.scheduler is not None:
                    self.scheduler.step()
                
                self.global_step += 1
                
                # Logging
                if self.global_step % self.config.log_every_n_steps == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    self._log_metrics({
                        "train/loss": loss.item() * self.config.gradient_accumulation_steps,
                        "train/lr": lr,
                        "train/epoch": self.current_epoch
                    })
            
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            num_batches += 1
        
        return {"loss": total_loss / num_batches}
    
    def validate(self) -> Dict[str, float]:
        """Validate on validation set."""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                # Move batch to device
                if isinstance(batch, (tuple, list)):
                    batch = [b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch]
                    inputs, targets = batch[0], batch[1]
                elif isinstance(batch, dict):
                    inputs = batch["input"].to(self.device)
                    targets = batch["target"].to(self.device)
                else:
                    continue
                
                # Forward pass
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        val_metrics = {"val/loss": total_loss / num_batches if num_batches > 0 else 0.0}
        self._log_metrics(val_metrics)
        
        return val_metrics
    
    def train(self) -> Dict[str, Any]:
        """Full training loop."""
        best_val_loss = float("inf")
        
        for epoch in range(self.config.max_epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            epoch_time = time.time() - epoch_start
            
            logger.info(
                f"Epoch {epoch}/{self.config.max_epochs} - "
                f"train_loss: {train_metrics['loss']:.4f} - "
                f"val_loss: {val_metrics.get('val/loss', 0):.4f} - "
                f"time: {epoch_time:.2f}s"
            )
            
            # Checkpointing
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.save_checkpoint(epoch, val_metrics.get("val/loss", train_metrics["loss"]))
            
            # Save best model
            if val_metrics and val_metrics["val/loss"] < best_val_loss:
                best_val_loss = val_metrics["val/loss"]
                self.save_checkpoint(epoch, best_val_loss, is_best=True)
        
        return {"best_val_loss": best_val_loss}
    
    def save_checkpoint(self, epoch: int, loss: float, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "loss": loss,
            "global_step": self.global_step
        }
        
        if is_best:
            path = self.checkpoint_dir / "best_model.pt"
        else:
            path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")
        
        # Clean up old checkpoints
        if not is_best:
            self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Keep only last N checkpoints."""
        checkpoints = sorted(
            self.checkpoint_dir.glob("checkpoint_epoch_*.pt"),
            key=lambda p: p.stat().st_mtime
        )
        
        if len(checkpoints) > self.config.keep_last_n_checkpoints:
            for ckpt in checkpoints[:-self.config.keep_last_n_checkpoints]:
                ckpt.unlink()
    
    def load_checkpoint(self, path: str | Path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        logger.info(f"Loaded checkpoint from {path}")
    
    def _log_metrics(self, metrics: Dict[str, float]):
        """Log metrics to configured backends."""
        if self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, self.global_step)
        
        if self.config.use_wandb and WANDB_AVAILABLE:
            wandb.log(metrics, step=self.global_step)


__all__ = ["Trainer", "TrainerConfig"]
