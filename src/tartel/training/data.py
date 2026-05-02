"""
Tartel Quran Data Loader

ESPnet2-compatible data loading for Tartel training pipeline.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Iterator, Tuple
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from omegaconf import DictConfig

from .config import DataConfig


logger = logging.getLogger(__name__)


@dataclass
class AudioSample:
    """Audio sample with metadata."""
    audio_path: str
    text: str
    phonemes: List[str]
    sifat_labels: List[int]
    duration: float
    sample_rate: int


class TartelDataset(Dataset):
    """ESPnet2-compatible dataset for Tartel training."""

    def __init__(
        self,
        manifest_path: str,
        config: DataConfig,
        mode: str = "train"
    ):
        """
        Initialize Tartel dataset.

        Args:
            manifest_path: Path to manifest JSON file
            config: Data configuration
            mode: Dataset mode (train/val/test)
        """
        self.manifest_path = Path(manifest_path)
        self.config = config
        self.mode = mode

        # Load manifest
        with open(self.manifest_path, 'r', encoding='utf-8') as f:
            self.manifest = json.load(f)

        # Load vocabulary
        self.vocab = self._load_vocab()
        self.phoneme_to_id = {p: i for i, p in enumerate(self.vocab)}
        self.id_to_phoneme = {i: p for i, p in enumerate(self.vocab)}

        # Setup audio transforms
        self.audio_transforms = self._setup_audio_transforms()

        logger.info(f"Loaded {len(self.manifest)} samples from {manifest_path}")

    def _load_vocab(self) -> List[str]:
        """Load phoneme vocabulary."""
        vocab_path = Path(self.config.text.vocab_file)
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = [line.strip() for line in f if line.strip()]
        return vocab

    def _setup_audio_transforms(self) -> torch.nn.Module:
        """Setup audio preprocessing transforms."""
        transforms = []

        if self.config.audio.normalize:
            transforms.append(torchaudio.transforms.Normalize())

        if self.mode == "train" and self.config.audio.spec_aug:
            transforms.append(
                torchaudio.transforms.SpecAugment(
                    n_time_masks=self.config.audio.spec_aug_time_mask,
                    n_freq_masks=self.config.audio.spec_aug_freq_mask,
                    time_mask_param=self.config.audio.spec_aug_time_warp,
                    freq_mask_param=self.config.audio.spec_aug_freq_mask
                )
            )

        if transforms:
            return torch.nn.Sequential(*transforms)
        return None

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample."""
        sample_data = self.manifest[idx]

        # Load audio
        audio_path = Path(sample_data["audio_path"])
        waveform, sample_rate = torchaudio.load(audio_path)

        # Resample if needed
        if sample_rate != self.config.audio.sample_rate:
            resampler = torchaudio.transforms.Resample(
                sample_rate, self.config.audio.sample_rate
            )
            waveform = resampler(waveform)

        # Apply transforms
        if self.audio_transforms:
            waveform = self.audio_transforms(waveform)

        # Process text/phonemes
        phonemes = sample_data.get("phonemes", [])
        phoneme_ids = [self.phoneme_to_id.get(p, self.phoneme_to_id["<unk>"])
                      for p in phonemes]

        # Process sifat labels
        sifat_labels = sample_data.get("sifat_labels", [])

        return {
            "waveform": waveform.squeeze(0),  # Remove channel dim
            "waveform_length": len(waveform.squeeze(0)),
            "phoneme_ids": torch.tensor(phoneme_ids, dtype=torch.long),
            "phoneme_length": len(phoneme_ids),
            "sifat_labels": torch.tensor(sifat_labels, dtype=torch.float),
            "text": sample_data.get("text", ""),
            "audio_path": str(audio_path)
        }


class TartelDataLoader:
    """Data loader manager for Tartel training."""

    def __init__(self, config: DataConfig):
        self.config = config
        self.datasets = {}
        self.loaders = {}

    def setup_datasets(self, stage: int) -> None:
        """Setup datasets for training stage."""
        # Determine which datasets to use based on stage
        if stage == 1:
            # Arabic adaptation - use common voice
            train_manifest = "data/external/commonvoice_ar/train_manifest.json"
            val_manifest = "data/external/commonvoice_ar/val_manifest.json"
        elif stage == 2:
            # Quranic recitation - use EveryAyah
            train_manifest = "data/external/everyayah/train_manifest.json"
            val_manifest = "data/external/everyayah/val_manifest.json"
        else:  # stage 3
            # Error detection - use IQRAEVAL
            train_manifest = self.config.train_manifest
            val_manifest = self.config.val_manifest

        # Create datasets
        self.datasets["train"] = TartelDataset(train_manifest, self.config, "train")
        self.datasets["val"] = TartelDataset(val_manifest, self.config, "val")

        # Add test set if available
        test_manifest = self.config.test_manifest
        if Path(test_manifest).exists():
            self.datasets["test"] = TartelDataset(test_manifest, self.config, "test")

    def get_dataloader(
        self,
        split: str,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 4
    ) -> DataLoader:
        """Get data loader for specific split."""
        if split not in self.datasets:
            raise ValueError(f"Dataset split '{split}' not found")

        dataset = self.datasets[split]

        # ESPnet2-style collate function
        def collate_fn(batch):
            return self._collate_batch(batch)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )

        self.loaders[split] = loader
        return loader

    def _collate_batch(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate batch for ESPnet2 compatibility."""
        # Sort by waveform length (descending) for efficient packing
        batch.sort(key=lambda x: x["waveform_length"], reverse=True)

        # Collate waveforms
        waveforms = [item["waveform"] for item in batch]
        waveform_lengths = torch.tensor([item["waveform_length"] for item in batch])

        # Pad waveforms to same length
        max_len = max(len(w) for w in waveforms)
        padded_waveforms = []
        for w in waveforms:
            if len(w) < max_len:
                padding = torch.zeros(max_len - len(w))
                w = torch.cat([w, padding])
            padded_waveforms.append(w)

        waveforms = torch.stack(padded_waveforms)

        # Collate phoneme sequences
        phoneme_ids = [item["phoneme_ids"] for item in batch]
        phoneme_lengths = torch.tensor([item["phoneme_length"] for item in batch])

        # Pad phoneme sequences
        max_phoneme_len = max(len(p) for p in phoneme_ids)
        padded_phonemes = []
        for p in phoneme_ids:
            if len(p) < max_phoneme_len:
                padding = torch.full((max_phoneme_len - len(p),), self.phoneme_to_id["<pad>"])
                p = torch.cat([p, padding])
            padded_phonemes.append(p)

        phoneme_ids = torch.stack(padded_phonemes)

        # Collate sifat labels
        sifat_labels = torch.stack([item["sifat_labels"] for item in batch])

        # Collect metadata
        texts = [item["text"] for item in batch]
        audio_paths = [item["audio_path"] for item in batch]

        return {
            "waveforms": waveforms,
            "waveform_lengths": waveform_lengths,
            "phoneme_ids": phoneme_ids,
            "phoneme_lengths": phoneme_lengths,
            "sifat_labels": sifat_labels,
            "texts": texts,
            "audio_paths": audio_paths
        }


def create_dataloaders(
    config: DataConfig,
    stage: int,
    batch_size: int
) -> Dict[str, DataLoader]:
    """Create data loaders for training."""
    data_loader = TartelDataLoader(config)
    data_loader.setup_datasets(stage)

    loaders = {}
    loaders["train"] = data_loader.get_dataloader("train", batch_size, shuffle=True)
    loaders["val"] = data_loader.get_dataloader("val", batch_size, shuffle=False)

    if "test" in data_loader.datasets:
        loaders["test"] = data_loader.get_dataloader("test", batch_size, shuffle=False)

    return loaders