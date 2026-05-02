"""
Tartel Quran Trainer

ESPnet2-compatible trainer for the 3-stage Tartel training pipeline.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, ConstantLR
import torch.nn.functional as F
from tqdm import tqdm
# Try to import wandb, fallback if not available
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available, logging disabled")
from omegaconf import DictConfig

from .config import TartelTrainingConfig, get_stage_config
from .model import TartelModel, create_model
from .data import create_dataloaders


logger = logging.getLogger(__name__)


class TartelTrainer:
    """Trainer for Tartel Quran model with ESPnet2-style training."""

    def __init__(
        self,
        config: TartelTrainingConfig,
        exp_dir: Path,
        device: torch.device,
        use_wandb: bool = True
    ):
        self.config = config
        self.exp_dir = exp_dir
        self.device = device
        self.use_wandb = use_wandb

        # Setup components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.dataloaders = None

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stopping_counter = 0

        # Setup logging
        self.setup_logging()

        # Initialize wandb if requested
        if self.use_wandb:
            self.setup_wandb()

    def setup_logging(self):
        """Setup logging for training."""
        log_file = self.exp_dir / "logs" / "training.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)

    def setup_wandb(self):
        """Setup Weights & Biases logging."""
        if not WANDB_AVAILABLE:
            self.use_wandb = False
            return

        try:
            wandb.init(
                project="tartel-quran",
                name=f"stage_{self.config.training.stage}",
                config=self.config,
                dir=str(self.exp_dir)
            )
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            self.use_wandb = False

    def setup_model(self):
        """Setup model, optimizer, and scheduler."""
        # Create model
        self.model = create_model(self.config.model)
        self.model.to(self.device)

        # Setup optimizer
        stage_config = get_stage_config(self.config)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=stage_config["learning_rate"],
            weight_decay=stage_config["weight_decay"]
        )

        # Setup scheduler
        self.setup_scheduler(stage_config)

        logger.info(f"Model setup complete with {self.model.count_parameters()} parameters")

    def setup_scheduler(self, stage_config: Dict[str, Any]):
        """Setup learning rate scheduler."""
        scheduler_type = stage_config.get("lr_scheduler", "linear")

        if scheduler_type == "linear":
            self.scheduler = LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=stage_config["warmup_steps"]
            )
        elif scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.max_epochs
            )
        elif scheduler_type == "constant":
            self.scheduler = ConstantLR(self.optimizer, factor=1.0)
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    def setup_dataloaders(self):
        """Setup data loaders for current stage."""
        stage_config = get_stage_config(self.config)
        batch_size = stage_config["batch_size"]

        self.dataloaders = create_dataloaders(
            self.config.data,
            self.config.training.stage,
            batch_size
        )

        logger.info(f"Data loaders setup for stage {self.config.training.stage}")

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(self.dataloaders["train"], desc=f"Epoch {self.current_epoch + 1}")

        for batch in progress_bar:
            loss = self.train_step(batch)
            total_loss += loss
            num_batches += 1

            # Update progress bar
            progress_bar.set_postfix({"loss": f"{loss:.4f}"})

            # Log to wandb
            if self.use_wandb and num_batches % self.config.training.log_interval == 0:
                wandb.log({"train_loss": loss, "step": num_batches})

        avg_loss = total_loss / num_batches
        return {"train_loss": avg_loss}

    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Single training step."""
        # Move to device
        waveforms = batch["waveforms"].to(self.device)
        waveform_lengths = batch["waveform_lengths"].to(self.device)
        phoneme_ids = batch["phoneme_ids"].to(self.device)
        phoneme_lengths = batch["phoneme_lengths"].to(self.device)
        sifat_labels = batch["sifat_labels"].to(self.device)

        # Forward pass
        outputs = self.model(
            waveforms=waveforms,
            waveform_lengths=waveform_lengths,
            phoneme_targets=phoneme_ids,
            phoneme_lengths=phoneme_lengths
        )

        # Compute losses
        loss = self.compute_loss(outputs, phoneme_ids, phoneme_lengths, sifat_labels)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        stage_config = get_stage_config(self.config)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=stage_config["max_grad_norm"]
        )

        self.optimizer.step()

        # Scheduler step
        if isinstance(self.scheduler, LinearLR):
            self.scheduler.step()

        return loss.item()

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        phoneme_targets: torch.Tensor,
        phoneme_lengths: torch.Tensor,
        sifat_labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute total loss."""
        loss_weights = self.config.training.loss_weights

        total_loss = 0.0

        # Phoneme CTC loss
        if "phoneme_logits" in outputs and loss_weights["phoneme_ctc"] > 0:
            phoneme_loss = self.compute_ctc_loss(
                outputs["phoneme_logits"],
                phoneme_targets,
                outputs["waveform_lengths"],
                phoneme_lengths
            )
            total_loss += loss_weights["phoneme_ctc"] * phoneme_loss

        # Sifat CTC losses
        if "sifat_logits" in outputs and loss_weights["sifat_ctc"] > 0:
            sifat_loss = self.compute_sifat_loss(outputs["sifat_logits"], sifat_labels)
            total_loss += loss_weights["sifat_ctc"] * sifat_loss

        # Attention loss
        if "decoder_logits" in outputs and loss_weights["attention"] > 0:
            attention_loss = self.compute_attention_loss(
                outputs["decoder_logits"], phoneme_targets
            )
            total_loss += loss_weights["attention"] * attention_loss

        # Language model loss
        if "lm_scores" in outputs and loss_weights["lm"] > 0:
            lm_loss = self.compute_lm_loss(outputs["lm_scores"], phoneme_targets)
            total_loss += loss_weights["lm"] * lm_loss

        return total_loss

    def compute_ctc_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Compute CTC loss for phoneme prediction."""
        # CTC expects [time, batch, vocab]
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)

        # Remove blank token from targets for CTC
        targets = targets.masked_fill(targets == 0, 0)  # Assuming 0 is blank

        loss = F.ctc_loss(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            blank=0,
            reduction='mean'
        )

        return loss

    def compute_sifat_loss(
        self,
        sifat_logits: torch.Tensor,
        sifat_labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute loss for Sifat predictions."""
        # sifat_logits: [batch, time, sifat_dims, 2]
        # sifat_labels: [batch, time, sifat_dims]

        batch_size, time_steps, sifat_dims, _ = sifat_logits.size()

        # Reshape for cross entropy
        logits_flat = sifat_logits.view(-1, 2)  # [batch*time*sifat_dims, 2]
        labels_flat = sifat_labels.view(-1).long()  # [batch*time*sifat_dims]

        loss = F.cross_entropy(logits_flat, labels_flat, reduction='mean')
        return loss

    def compute_attention_loss(
        self,
        decoder_logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute attention decoder loss."""
        # Shift targets for next token prediction
        shifted_targets = targets[:, 1:]  # Remove <sos>
        shifted_logits = decoder_logits[:, :-1]  # Remove last prediction

        loss = F.cross_entropy(
            shifted_logits.reshape(-1, shifted_logits.size(-1)),
            shifted_targets.reshape(-1),
            ignore_index=0,  # pad token
            reduction='mean'
        )

        return loss

    def compute_lm_loss(
        self,
        lm_scores: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute language model regularization loss."""
        loss = F.cross_entropy(
            lm_scores.reshape(-1, lm_scores.size(-1)),
            targets.reshape(-1),
            reduction='mean'
        )
        return loss

    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.dataloaders["val"], desc="Validation"):
                loss = self.validation_step(batch)
                total_loss += loss
                num_batches += 1

        avg_loss = total_loss / num_batches
        return {"val_loss": avg_loss}

    def validation_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Single validation step."""
        # Move to device
        waveforms = batch["waveforms"].to(self.device)
        waveform_lengths = batch["waveform_lengths"].to(self.device)
        phoneme_ids = batch["phoneme_ids"].to(self.device)
        phoneme_lengths = batch["phoneme_lengths"].to(self.device)
        sifat_labels = batch["sifat_labels"].to(self.device)

        # Forward pass
        outputs = self.model(
            waveforms=waveforms,
            waveform_lengths=waveform_lengths,
            phoneme_targets=phoneme_ids,
            phoneme_lengths=phoneme_lengths
        )

        # Compute loss
        loss = self.compute_loss(outputs, phoneme_ids, phoneme_lengths, sifat_labels)

        return loss.item()

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_dir = self.exp_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        # Save regular checkpoint
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)

        # Save best model
        if is_best:
            best_path = checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model checkpoint: {best_path}")

        logger.info(f"Saved checkpoint: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']

        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    def train(self):
        """Main training loop."""
        logger.info(f"Starting training for stage {self.config.training.stage}")

        for epoch in range(self.current_epoch, self.config.training.max_epochs):
            self.current_epoch = epoch

            # Train epoch
            train_metrics = self.train_epoch()

            # Validate
            if epoch % self.config.training.eval_interval == 0:
                val_metrics = self.validate()

                # Check for best model
                is_best = val_metrics["val_loss"] < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_metrics["val_loss"]
                    self.early_stopping_counter = 0
                else:
                    self.early_stopping_counter += 1

                # Save checkpoint
                if epoch % self.config.training.save_checkpoint_interval == 0:
                    self.save_checkpoint(epoch, is_best)

                # Log metrics
                metrics = {**train_metrics, **val_metrics}
                self.log_metrics(metrics, epoch)

                logger.info(
                    f"Epoch {epoch + 1}/{self.config.training.max_epochs} - "
                    f"Train Loss: {train_metrics['train_loss']:.4f} - "
                    f"Val Loss: {val_metrics['val_loss']:.4f}"
                )

                # Early stopping
                if self.early_stopping_counter >= self.config.training.early_stopping_patience:
                    logger.info("Early stopping triggered")
                    break

            # Scheduler step (for cosine annealing)
            if isinstance(self.scheduler, CosineAnnealingLR):
                self.scheduler.step()

        logger.info("Training completed")

    def log_metrics(self, metrics: Dict[str, float], epoch: int):
        """Log metrics to wandb and console."""
        if self.use_wandb:
            wandb.log(metrics, step=epoch)