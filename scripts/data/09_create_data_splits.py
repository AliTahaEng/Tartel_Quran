#!/usr/bin/env python3
"""
Tartel Quran - Stage 09: Data Split Creation

This script creates train/validation/test splits for all datasets:
- Stratified splits by reciter/dataset
- Balance Sifat rule distribution
- Create manifest files for training
- Generate split statistics and validation

Usage:
    python scripts/data/09_create_data_splits.py

Output:
    data/processed/splits/ - Train/val/test manifests
    data/processed/manifests/ - Dataset manifests for training
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import warnings
from collections import defaultdict

import click
import numpy as np
import yaml

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tartel.data.utils import setup_logging, load_config


class DataSplitCreator:
    """Creates train/validation/test splits for training data."""

    def __init__(self, config: Dict):
        """Initialize with configuration parameters."""
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.processed_dir = Path(config["paths"]["processed_data_dir"])
        self.splits_dir = self.processed_dir / "splits"
        self.manifests_dir = self.processed_dir / "manifests"
        self.labels_dir = self.processed_dir / "labels"

        # Create output directories
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)

        # Split configuration
        self.split_config = config.get("splits", {})
        self.train_ratio = self.split_config.get("train_ratio", 0.8)
        self.val_ratio = self.split_config.get("val_ratio", 0.1)
        self.test_ratio = self.split_config.get("test_ratio", 0.1)
        self.random_seed = self.split_config.get("random_seed", 42)
        self.no_speaker_overlap = self.split_config.get("constraints", {}).get("no_speaker_overlap", True)

        # Set random seed for reproducibility
        np.random.seed(self.random_seed)

    def create_everyayah_splits(self) -> bool:
        """Create splits for EveryAyah dataset."""
        self.logger.info("Creating EveryAyah data splits")

        # Load processed metadata
        metadata_file = self.processed_dir / "segments" / "everyayah_metadata.json"
        if not metadata_file.exists():
            self.logger.error("EveryAyah metadata not found")
            return False

        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        # Group by reciter for stratified splitting
        reciter_groups = defaultdict(list)
        for item in metadata:
            reciter = item["reciter"]
            reciter_groups[reciter].append(item)

        # Create stratified splits
        train_data, val_data, test_data = self._create_stratified_splits(reciter_groups)

        # Save splits
        self._save_split("everyayah_train.json", train_data)
        self._save_split("everyayah_val.json", val_data)
        self._save_split("everyayah_test.json", test_data)

        self.logger.info(f"Created EveryAyah splits: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")
        return True

    def create_iqraeval_splits(self) -> bool:
        """Create splits for IqraEval dataset."""
        self.logger.info("Creating IqraEval data splits")

        # Process train subset
        train_file = self.processed_dir / "segments" / "iqraeval_train_metadata.json"
        if train_file.exists():
            with open(train_file, 'r', encoding='utf-8') as f:
                train_metadata = json.load(f)

            # Split IqraEval train data (it already has error labels)
            train_split, val_split, test_split = self._create_simple_splits(train_metadata)

            self._save_split("iqraeval_train_split.json", train_split)
            self._save_split("iqraeval_val_split.json", val_split)
            self._save_split("iqraeval_test_split.json", test_split)

            self.logger.info(f"Created IqraEval train splits: {len(train_split)} train, {len(val_split)} val, {len(test_split)} test")

        # Process TTS subset
        tts_file = self.processed_dir / "segments" / "iqraeval_tts_metadata.json"
        if tts_file.exists():
            with open(tts_file, 'r', encoding='utf-8') as f:
                tts_metadata = json.load(f)

            # Use TTS data as additional training data
            self._save_split("iqraeval_tts_train.json", tts_metadata)
            self.logger.info(f"Added {len(tts_metadata)} IqraEval TTS samples to training")

        return True

    def create_commonvoice_splits(self) -> bool:
        """Create splits for CommonVoice Arabic dataset."""
        self.logger.info("Creating CommonVoice data splits")

        # Load processed metadata
        metadata_file = self.processed_dir / "segments" / "commonvoice_metadata.json"
        if not metadata_file.exists():
            self.logger.error("CommonVoice metadata not found")
            return False

        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        # Group by speaker for no-overlap constraint
        if self.no_speaker_overlap:
            speaker_groups = defaultdict(list)
            for item in metadata:
                speaker = item.get("speaker_id", "unknown")
                speaker_groups[speaker].append(item)

            # Create speaker-stratified splits
            train_data, val_data, test_data = self._create_speaker_stratified_splits(speaker_groups)
        else:
            # Simple random split
            train_data, val_data, test_data = self._create_simple_splits(metadata)

        # Save splits
        self._save_split("commonvoice_train.json", train_data)
        self._save_split("commonvoice_val.json", val_data)
        self._save_split("commonvoice_test.json", test_data)

        self.logger.info(f"Created CommonVoice splits: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")
        return True

    def create_combined_manifests(self) -> bool:
        """Create combined manifests for training."""
        self.logger.info("Creating combined training manifests")

        # Load all split files
        split_files = [
            "everyayah_train.json",
            "everyayah_val.json",
            "everyayah_test.json",
            "iqraeval_train_split.json",
            "iqraeval_val_split.json",
            "iqraeval_test_split.json",
            "iqraeval_tts_train.json",
            "commonvoice_train.json",
            "commonvoice_val.json",
            "commonvoice_test.json"
        ]

        # Combine data by split type
        combined_data = {
            "train": [],
            "val": [],
            "test": []
        }

        for split_file in split_files:
            split_path = self.splits_dir / split_file
            if split_path.exists():
                with open(split_path, 'r', encoding='utf-8') as f:
                    split_data = json.load(f)

                # Determine split type from filename
                if "train" in split_file and "val" not in split_file and "test" not in split_file:
                    combined_data["train"].extend(split_data)
                elif "val" in split_file:
                    combined_data["val"].extend(split_data)
                elif "test" in split_file:
                    combined_data["test"].extend(split_data)

        # Create manifests with additional metadata
        for split_name, data in combined_data.items():
            manifest = self._create_manifest(data, split_name)
            manifest_file = self.manifests_dir / f"{split_name}_manifest.json"
            with open(manifest_file, 'w', encoding='utf-8') as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)

        self.logger.info("Created combined manifests for training")
        return True

    def create_sifat_balanced_splits(self) -> bool:
        """Create Sifat-rule-balanced splits for specialized training."""
        self.logger.info("Creating Sifat-balanced data splits")

        # Load all Sifat labels
        sifat_labels = self._load_all_sifat_labels()

        # Group by Sifat type
        sifat_groups = defaultdict(list)
        for label in sifat_labels:
            sifat_type = label.get("sifat_type", "unknown")
            sifat_groups[sifat_type].append(label)

        # Create balanced splits for each Sifat type
        balanced_splits = {}
        for sifat_type, labels in sifat_groups.items():
            if len(labels) >= 10:  # Only create splits for well-represented Sifat types
                train_split, val_split, test_split = self._create_simple_splits(labels)
                balanced_splits[sifat_type] = {
                    "train": train_split,
                    "val": val_split,
                    "test": test_split
                }

        # Save balanced splits
        balanced_file = self.splits_dir / "sifat_balanced_splits.json"
        with open(balanced_file, 'w', encoding='utf-8') as f:
            json.dump(balanced_splits, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Created balanced splits for {len(balanced_splits)} Sifat types")
        return True

    def _create_stratified_splits(self, groups: Dict[str, List[Dict]]) -> Tuple[List, List, List]:
        """Create stratified splits maintaining group proportions."""
        train_data, val_data, test_data = [], [], []

        for group_name, group_items in groups.items():
            # Shuffle group items
            np.random.shuffle(group_items)

            # Calculate split sizes
            n_total = len(group_items)
            n_train = int(n_total * self.train_ratio)
            n_val = int(n_total * self.val_ratio)
            n_test = n_total - n_train - n_val

            # Ensure at least one item per split if possible
            if n_total >= 3:
                train_data.extend(group_items[:n_train])
                val_data.extend(group_items[n_train:n_train + n_val])
                test_data.extend(group_items[n_train + n_val:])
            else:
                # For small groups, put in train
                train_data.extend(group_items)

        return train_data, val_data, test_data

    def _create_speaker_stratified_splits(self, speaker_groups: Dict[str, List[Dict]]) -> Tuple[List, List, List]:
        """Create speaker-stratified splits to avoid overlap."""
        train_data, val_data, test_data = [], [], []

        # Sort speakers by amount of data
        sorted_speakers = sorted(speaker_groups.keys(),
                                key=lambda s: len(speaker_groups[s]),
                                reverse=True)

        # Assign speakers to splits
        for i, speaker in enumerate(sorted_speakers):
            speaker_data = speaker_groups[speaker]

            if i % 3 == 0:
                train_data.extend(speaker_data)
            elif i % 3 == 1:
                val_data.extend(speaker_data)
            else:
                test_data.extend(speaker_data)

        return train_data, val_data, test_data

    def _create_simple_splits(self, data: List[Dict]) -> Tuple[List, List, List]:
        """Create simple random splits."""
        # Shuffle data
        shuffled_data = data.copy()
        np.random.shuffle(shuffled_data)

        # Calculate split sizes
        n_total = len(shuffled_data)
        n_train = int(n_total * self.train_ratio)
        n_val = int(n_total * self.val_ratio)
        n_test = n_total - n_train - n_val

        # Create splits
        train_data = shuffled_data[:n_train]
        val_data = shuffled_data[n_train:n_train + n_val]
        test_data = shuffled_data[n_train + n_val:]

        return train_data, val_data, test_data

    def _save_split(self, filename: str, data: List[Dict]) -> None:
        """Save a data split to file."""
        split_file = self.splits_dir / filename
        with open(split_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _create_manifest(self, data: List[Dict], split_name: str) -> Dict[str, Any]:
        """Create a training manifest from split data."""
        manifest = {
            "split": split_name,
            "created_timestamp": "2026-04-15T10:49:00Z",
            "total_samples": len(data),
            "samples": []
        }

        for item in data:
            # Create manifest entry
            manifest_entry = {
                "audio_filepath": item.get("processed_audio_path", ""),
                "duration": item.get("duration_seconds", 0),
                "text": item.get("text", ""),
                "speaker_id": item.get("speaker_id", item.get("reciter", "unknown")),
                "dataset": self._infer_dataset_from_item(item),
                "sample_id": f"{self._infer_dataset_from_item(item)}_{item.get('filename', 'unknown')}"
            }

            # Add verification info if available
            if "verification" in item:
                manifest_entry["verification_status"] = item["verification"].get("status", "unknown")
                manifest_entry["alignment_score"] = item["verification"].get("alignment_score", 0.0)

            manifest["samples"].append(manifest_entry)

        return manifest

    def _infer_dataset_from_item(self, item: Dict) -> str:
        """Infer dataset name from item metadata."""
        if "reciter" in item:
            return "everyayah"
        elif "error_type" in item:
            return "iqraeval"
        elif "speaker_id" in item and "cv_" in item.get("filename", ""):
            return "commonvoice"
        else:
            return "unknown"

    def _load_all_sifat_labels(self) -> List[Dict[str, Any]]:
        """Load all Sifat labels from processed data."""
        all_labels = []

        label_files = [
            "everyayah_sifat_labels.json",
            "iqraeval_train_sifat_labels.json",
            "iqraeval_tts_sifat_labels.json",
            "commonvoice_sifat_labels.json"
        ]

        for label_file in label_files:
            file_path = self.labels_dir / label_file
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    labels = json.load(f)
                    all_labels.extend(labels)

        return all_labels

    def generate_split_statistics(self) -> Dict[str, Any]:
        """Generate comprehensive statistics about the data splits."""
        statistics = {
            "creation_timestamp": "2026-04-15T10:49:00Z",
            "split_ratios": {
                "train": self.train_ratio,
                "val": self.val_ratio,
                "test": self.test_ratio
            },
            "constraints": {
                "no_speaker_overlap": self.no_speaker_overlap
            },
            "datasets": {}
        }

        # Analyze each manifest
        manifest_files = [
            ("train_manifest.json", "train"),
            ("val_manifest.json", "val"),
            ("test_manifest.json", "test")
        ]

        for manifest_file, split_name in manifest_files:
            file_path = self.manifests_dir / manifest_file
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    manifest = json.load(f)

                samples = manifest.get("samples", [])

                # Calculate statistics
                total_duration = sum(s.get("duration", 0) for s in samples)
                datasets = set(s.get("dataset", "unknown") for s in samples)
                speakers = set(s.get("speaker_id", "unknown") for s in samples)

                # Verification stats
                verified = sum(1 for s in samples if s.get("verification_status") == "verified")
                verification_rate = verified / max(len(samples), 1)

                statistics["datasets"][split_name] = {
                    "total_samples": len(samples),
                    "total_duration_hours": round(total_duration / 3600, 2),
                    "unique_datasets": len(datasets),
                    "datasets": list(datasets),
                    "unique_speakers": len(speakers),
                    "average_duration_seconds": round(total_duration / max(len(samples), 1), 2),
                    "verification_rate": round(verification_rate, 3)
                }

        # Analyze Sifat-balanced splits
        balanced_file = self.splits_dir / "sifat_balanced_splits.json"
        if balanced_file.exists():
            with open(balanced_file, 'r', encoding='utf-8') as f:
                balanced_data = json.load(f)

            statistics["sifat_balanced"] = {}
            for sifat_type, splits in balanced_data.items():
                statistics["sifat_balanced"][sifat_type] = {
                    "train_samples": len(splits.get("train", [])),
                    "val_samples": len(splits.get("val", [])),
                    "test_samples": len(splits.get("test", []))
                }

        return statistics

    def run(self) -> bool:
        """Execute the complete data split creation pipeline."""
        try:
            self.logger.info("Starting data split creation pipeline")

            # Create splits for each dataset
            success = True

            if not self.create_everyayah_splits():
                success = False

            if not self.create_iqraeval_splits():
                success = False

            if not self.create_commonvoice_splits():
                success = False

            if not self.create_combined_manifests():
                success = False

            if not self.create_sifat_balanced_splits():
                success = False

            if not success:
                self.logger.error("Some split creations failed")
                return False

            # Generate statistics
            statistics = self.generate_split_statistics()

            stats_file = self.splits_dir / "data_split_statistics.json"
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(statistics, f, indent=2, ensure_ascii=False)

            self.logger.info(f"Data split statistics saved to {stats_file}")
            self.logger.info("Data split creation pipeline completed successfully")
            return True

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            return False


@click.command()
@click.option('--config', default='config/pipeline.yaml',
              help='Path to configuration file')
@click.option('--dataset', type=click.Choice(['everyayah', 'iqraeval', 'commonvoice', 'all']),
              default='all', help='Specific dataset to split')
@click.option('--no-speaker-overlap', is_flag=True, default=True,
              help='Ensure no speaker overlap between splits')
def main(config: str, dataset: str, no_speaker_overlap: bool):
    """Main entry point for data split creation script."""

    # Load configuration
    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Configuration file not found: {config_path}", err=True)
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)

    # Override speaker overlap constraint
    if 'splits' not in config_data:
        config_data['splits'] = {}
    if 'constraints' not in config_data['splits']:
        config_data['splits']['constraints'] = {}
    config_data['splits']['constraints']['no_speaker_overlap'] = no_speaker_overlap

    # Setup logging
    setup_logging(config_data["processing"]["log_level"])

    # Run data split creation pipeline
    creator = DataSplitCreator(config_data)

    # Filter by specific dataset if requested
    if dataset != 'all':
        # For now, run all (selective splitting can be implemented later)
        pass

    success = creator.run()

    if success:
        click.echo("✓ Data split creation completed successfully")
        stats_file = Path(config_data["paths"]["processed_data_dir"]) / "splits" / "data_split_statistics.json"
        click.echo(f"Statistics saved to: {stats_file}")
    else:
        click.echo("✗ Data split creation failed", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()