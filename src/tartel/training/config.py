"""
Tartel Quran Training Configuration

This module handles loading and validation of training configurations.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import yaml

# Try to import OmegaConf, fallback to yaml if not available
try:
    from omegaconf import OmegaConf, DictConfig
    OMEGACONF_AVAILABLE = True
except ImportError:
    OMEGACONF_AVAILABLE = False
    print("Warning: OmegaConf not available, using yaml fallback")


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    name: str = "tartel_quran_w2v_bert"
    encoder: str = "facebook/w2v-bert-2.0"

    # CTC Heads
    ctc_heads: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "phoneme": {
            "vocab_size": 68,
            "output_size": 768
        },
        "sifat": {
            "dimensions": 10,
            "output_size": 768
        }
    })

    # Attention Decoder
    attention_decoder: Dict[str, Any] = field(default_factory=lambda: {
        "num_layers": 6,
        "num_heads": 8,
        "hidden_size": 768,
        "dropout": 0.1
    })

    # Language Model
    language_model: Dict[str, Any] = field(default_factory=lambda: {
        "order": 5,
        "vocab_size": 68
    })


@dataclass
class TrainingConfig:
    """Training configuration."""
    output_dir: str = "exp"
    stage: int = 1
    max_epochs: int = 20
    early_stopping_patience: int = 5
    save_checkpoint_interval: int = 1
    log_interval: int = 10
    eval_interval: int = 1

    # Stage-specific configs
    stages: Dict[int, Dict[str, Any]] = field(default_factory=lambda: {
        1: {  # Arabic Adaptation
            "dataset": "commonvoice_arabic",
            "batch_size": 8,
            "gradient_accumulation_steps": 4,
            "learning_rate": 3e-5,
            "warmup_steps": 1000,
            "weight_decay": 0.01,
            "lr_scheduler": "linear",
            "max_grad_norm": 5.0
        },
        2: {  # Quranic Recitation
            "dataset": "everyayah",
            "batch_size": 4,
            "gradient_accumulation_steps": 8,
            "learning_rate": 1e-5,
            "warmup_steps": 500,
            "weight_decay": 0.01,
            "lr_scheduler": "cosine",
            "max_grad_norm": 5.0
        },
        3: {  # Error Detection
            "dataset": "iqraeval",
            "batch_size": 2,
            "gradient_accumulation_steps": 16,
            "learning_rate": 5e-6,
            "warmup_steps": 200,
            "weight_decay": 0.01,
            "lr_scheduler": "constant",
            "max_grad_norm": 5.0
        }
    })

    # Loss weights
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "phoneme_ctc": 1.0,
        "sifat_ctc": 0.5,
        "attention": 0.1,
        "lm": 0.05
    })


@dataclass
class DataConfig:
    """Data loading configuration."""
    train_manifest: str = "data/processed/manifests/train_manifest.json"
    val_manifest: str = "data/processed/manifests/val_manifest.json"
    test_manifest: str = "data/processed/manifests/test_manifest.json"

    # Audio processing
    audio: Dict[str, Any] = field(default_factory=lambda: {
        "sample_rate": 16000,
        "normalize": True,
        "spec_aug": True,
        "spec_aug_time_warp": True,
        "spec_aug_freq_mask": 27,
        "spec_aug_time_mask": 100
    })

    # Text processing
    text: Dict[str, Any] = field(default_factory=lambda: {
        "vocab_file": "data/processed/phonemes/vocab.txt",
        "blank_token": "<blank>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "sos_token": "<sos>",
        "eos_token": "<eos>"
    })

    # Sifat processing
    sifat: Dict[str, Any] = field(default_factory=lambda: {
        "num_dimensions": 10,
        "label_smoothing": 0.1
    })


@dataclass
class TartelTrainingConfig:
    """Complete Tartel training configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    # Additional configs
    evaluation: Dict[str, Any] = field(default_factory=dict)
    inference: Dict[str, Any] = field(default_factory=dict)
    hardware: Dict[str, Any] = field(default_factory=dict)
    tracking: Dict[str, Any] = field(default_factory=dict)
    debug: Dict[str, Any] = field(default_factory=dict)


def load_config(config_path: str) -> TartelTrainingConfig:
    """Load configuration from YAML file."""
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Load with OmegaConf or yaml fallback
    if OMEGACONF_AVAILABLE:
        cfg = OmegaConf.load(config_path)
        config = OmegaConf.to_container(cfg, resolve=True)
    else:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

    # Convert nested dicts to dataclasses
    return _dict_to_config(config)


def _dict_to_config(config_dict: Dict[str, Any]) -> TartelTrainingConfig:
    """Convert dictionary to TartelTrainingConfig dataclass."""
    # Convert model config
    model_dict = config_dict.get('model', {})
    model_config = ModelConfig(**model_dict)

    # Convert training config
    training_dict = config_dict.get('training', {})
    training_config = TrainingConfig(**training_dict)

    # Convert data config
    data_dict = config_dict.get('data', {})
    data_config = DataConfig(**data_dict)

    return TartelTrainingConfig(
        model=model_config,
        training=training_config,
        data=data_config,
        evaluation=config_dict.get('evaluation', {}),
        inference=config_dict.get('inference', {}),
        hardware=config_dict.get('hardware', {}),
        tracking=config_dict.get('tracking', {}),
        debug=config_dict.get('debug', {})
    )


def validate_config(config: TartelTrainingConfig) -> None:
    """Validate configuration parameters."""
    # Validate stage
    if config.training.stage not in [1, 2, 3]:
        raise ValueError(f"Invalid training stage: {config.training.stage}")

    # Validate paths
    required_paths = [
        config.data.train_manifest,
        config.data.val_manifest,
        config.data.text.vocab_file
    ]

    for path in required_paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    # Validate model parameters
    if config.model.ctc_heads["phoneme"]["vocab_size"] <= 0:
        raise ValueError("Phoneme vocab size must be positive")

    if config.model.ctc_heads["sifat"]["dimensions"] <= 0:
        raise ValueError("Sifat dimensions must be positive")


def get_stage_config(config: TartelTrainingConfig) -> Dict[str, Any]:
    """Get configuration for current training stage."""
    return config.training.stages[config.training.stage]


def setup_output_dirs(config: TartelTrainingConfig, exp_dir: Path) -> None:
    """Setup output directories for training."""
    dirs = [
        exp_dir / "checkpoints",
        exp_dir / "logs",
        exp_dir / "tensorboard",
        exp_dir / "predictions"
    ]

    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)