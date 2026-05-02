#!/usr/bin/env python3
"""
Tartel Quran - ESPnet2 Training Pipeline

This script implements the complete 3-stage training pipeline for the Tartel Quran model:
- Stage 1: Arabic Adaptation (CommonVoice Arabic)
- Stage 2: Quranic Recitation (EveryAyah)
- Stage 3: Mispronunciation Distinction (IqraEval)

Usage:
    python scripts/training/train_tartel.py --stage 1 --config config/espnet2/train.yaml

Output:
    exp/tartel_quran/ - Model checkpoints and logs
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import yaml

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tartel.training.trainer import TartelTrainer
from tartel.training.config import TrainingConfig
from tartel.training.data import DataLoader
from tartel.training.model import TartelModel


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/training.log'),
            logging.StreamHandler()
        ]
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load training configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def create_experiment_dir(config: Dict[str, Any]) -> Path:
    """Create experiment directory with timestamp."""
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{config['model']['name']}_{timestamp}"
    exp_dir = Path(config['training']['output_dir']) / exp_name

    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description="Tartel Quran ESPnet2 Training")
    parser.add_argument('--config', type=str, default='config/espnet2/train.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--stage', type=int, choices=[1, 2, 3], required=True,
                       help='Training stage (1: Arabic adaptation, 2: Quranic recitation, 3: Error detection)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override stage in config
    config['training']['stage'] = args.stage

    # Setup logging
    log_level = "DEBUG" if args.debug else "INFO"
    setup_logging(log_level)

    logger = logging.getLogger(__name__)
    logger.info(f"Starting Tartel Quran training - Stage {args.stage}")

    # Set device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        logger.info(f"Using GPU: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device('cpu')
        logger.warning("CUDA not available, using CPU")

    # Create experiment directory
    exp_dir = create_experiment_dir(config)
    logger.info(f"Experiment directory: {exp_dir}")

    # Save config to experiment directory
    config_path = exp_dir / "config.yaml"
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False)

    try:
        # Initialize trainer
        trainer = TartelTrainer(config, exp_dir, device)

        # Load checkpoint if resuming
        if args.resume:
            trainer.load_checkpoint(args.resume)

        # Run training
        trainer.train()

        logger.info(f"Training completed successfully - Stage {args.stage}")
        logger.info(f"Best model saved to: {exp_dir / 'best_model.pth'}")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        if args.debug:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()