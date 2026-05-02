"""
Sifat Decoder for Tartel Inference Engine

Handles Multi-Level CTC decoding for Tajweed Sifat (attributes) prediction.
"""

import logging
from typing import Dict, List, Any, Tuple, Optional
import torch
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


class SifatDecoder:
    """
    Decoder for Tajweed Sifat (attributes) using Multi-Level CTC heads.

    Handles 10 different Sifat dimensions for comprehensive Tajweed analysis.
    """

    SIFAT_NAMES = [
        "ikhfa",           # Nasalization in specific positions
        "idgham",          # Assimilation of similar consonants
        "iqlab",           # Transformation of noon to meem
        "idgham_bighunnah", # Assimilation without nasalization
        "idgham_bilaghunnah", # Assimilation with nasalization
        "qalqalah",        # Echoing sound for certain letters
        "tafkheem",        # Heavy pronunciation
        "tarqeeq",         # Light pronunciation
        "ghunnah",         # Nasal sound for noon and meem
        "madd"             # Prolongation of vowels
    ]

    def __init__(self, config):
        self.config = config
        self.num_sifat = len(self.SIFAT_NAMES)

        # Sifat-specific thresholds
        self.sifat_thresholds = {
            name: 0.5 for name in self.SIFAT_NAMES
        }

        # Override with config if available
        if hasattr(config, 'sifat_thresholds'):
            self.sifat_thresholds.update(config.sifat_thresholds)

        logger.info(f"SifatDecoder initialized for {self.num_sifat} Sifat dimensions")

    def decode(self, sifat_logits: torch.Tensor) -> Dict[str, List[float]]:
        """
        Decode Sifat logits to predictions.

        Args:
            sifat_logits: Sifat logits [time, sifat_dims, 2] or [batch, time, sifat_dims, 2]

        Returns:
            Dictionary mapping Sifat names to confidence scores over time
        """
        if sifat_logits.dim() == 4:  # Batch mode
            # Process first batch only for now
            sifat_logits = sifat_logits[0]

        # sifat_logits shape: [time, sifat_dims, 2]
        time_steps, num_sifat, num_classes = sifat_logits.shape

        if num_classes != 2:
            raise ValueError(f"Expected 2 classes for binary Sifat, got {num_classes}")

        if num_sifat != self.num_sifat:
            logger.warning(f"Expected {self.num_sifat} Sifat dimensions, got {num_sifat}")

        # Apply softmax to get probabilities
        probs = F.softmax(sifat_logits, dim=-1)  # [time, sifat_dims, 2]

        # Extract probability of positive class (index 1)
        positive_probs = probs[:, :, 1]  # [time, sifat_dims]

        # Convert to dictionary
        sifat_predictions = {}
        for i, sifat_name in enumerate(self.SIFAT_NAMES):
            if i < positive_probs.size(1):
                # Apply threshold and get confidence scores
                confidences = positive_probs[:, i].cpu().numpy()
                sifat_predictions[sifat_name] = confidences.tolist()
            else:
                # Pad with zeros if fewer dimensions than expected
                sifat_predictions[sifat_name] = [0.0] * time_steps

        return sifat_predictions

    def get_active_sifat(self, sifat_predictions: Dict[str, List[float]],
                        threshold: Optional[float] = None) -> Dict[str, List[Tuple[int, float]]]:
        """
        Get time ranges where each Sifat is active.

        Args:
            sifat_predictions: Sifat predictions from decode()
            threshold: Confidence threshold (uses default if None)

        Returns:
            Dictionary mapping Sifat names to list of (start_time, confidence) tuples
        """
        active_sifat = {}

        for sifat_name, confidences in sifat_predictions.items():
            thresh = threshold or self.sifat_thresholds.get(sifat_name, 0.5)

            active_ranges = []
            current_range = None

            for t, conf in enumerate(confidences):
                if conf >= thresh:
                    if current_range is None:
                        # Start new range
                        current_range = [t, conf]
                    else:
                        # Extend current range
                        current_range[1] = max(current_range[1], conf)
                else:
                    if current_range is not None:
                        # End current range
                        active_ranges.append((current_range[0], current_range[1]))
                        current_range = None

            # Close final range
            if current_range is not None:
                active_ranges.append((current_range[0], current_range[1]))

            active_sifat[sifat_name] = active_ranges

        return active_sifat

    def get_sifat_at_position(self, sifat_predictions: Dict[str, List[float]],
                            time_position: int) -> Dict[str, float]:
        """
        Get Sifat confidences at a specific time position.

        Args:
            sifat_predictions: Sifat predictions from decode()
            time_position: Time step to query

        Returns:
            Dictionary mapping Sifat names to confidence at position
        """
        sifat_at_pos = {}

        for sifat_name, confidences in sifat_predictions.items():
            if time_position < len(confidences):
                sifat_at_pos[sifat_name] = confidences[time_position]
            else:
                sifat_at_pos[sifat_name] = 0.0

        return sifat_at_pos

    def get_dominant_sifat(self, sifat_predictions: Dict[str, List[float]],
                          time_window: Optional[Tuple[int, int]] = None) -> List[Tuple[str, float]]:
        """
        Get the most dominant Sifat in a time window.

        Args:
            sifat_predictions: Sifat predictions from decode()
            time_window: (start, end) time range, or None for entire sequence

        Returns:
            List of (sifat_name, avg_confidence) tuples, sorted by confidence
        """
        if time_window:
            start, end = time_window
        else:
            # Use entire sequence
            start, end = 0, max(len(conf) for conf in sifat_predictions.values())

        dominant_sifat = []

        for sifat_name, confidences in sifat_predictions.items():
            # Get confidences in window
            window_conf = confidences[start:min(end, len(confidences))]

            if window_conf:
                avg_conf = np.mean(window_conf)
                dominant_sifat.append((sifat_name, avg_conf))
            else:
                dominant_sifat.append((sifat_name, 0.0))

        # Sort by confidence (highest first)
        dominant_sifat.sort(key=lambda x: x[1], reverse=True)

        return dominant_sifat

    def validate_sifat_consistency(self, sifat_predictions: Dict[str, List[float]]) -> List[str]:
        """
        Validate Sifat predictions for consistency rules.

        Args:
            sifat_predictions: Sifat predictions from decode()

        Returns:
            List of validation warnings/errors
        """
        warnings = []

        # Check for mutually exclusive Sifat
        ikhfa_conf = np.array(sifat_predictions.get("ikhfa", []))
        idgham_conf = np.array(sifat_predictions.get("idgham", []))

        # Ikhfa and Idgham shouldn't occur at the same time
        overlap = np.logical_and(ikhfa_conf > 0.5, idgham_conf > 0.5)
        if np.any(overlap):
            warnings.append("Ikhfa and Idgham detected simultaneously")

        # Check for Tafkheem/Tarqeeq mutual exclusivity
        tafkheem_conf = np.array(sifat_predictions.get("tafkheem", []))
        tarqeeq_conf = np.array(sifat_predictions.get("tarqeeq", []))

        heavy_light_overlap = np.logical_and(tafkheem_conf > 0.5, tarqeeq_conf > 0.5)
        if np.any(heavy_light_overlap):
            warnings.append("Tafkheem and Tarqeeq detected simultaneously")

        # Check for Ghunnah duration consistency
        ghunnah_conf = np.array(sifat_predictions.get("ghunnah", []))
        active_ghunnah = ghunnah_conf > 0.5

        if np.any(active_ghunnah):
            # Ghunnah should have minimum duration
            # This is a simplified check
            active_regions = self._get_active_regions(active_ghunnah)
            for start, end in active_regions:
                duration = end - start
                if duration < 5:  # Minimum frames for Ghunnah
                    warnings.append(f"Ghunnah duration too short at position {start}")

        return warnings

    def _get_active_regions(self, binary_mask: np.ndarray) -> List[Tuple[int, int]]:
        """Get contiguous active regions from binary mask."""
        regions = []
        in_region = False
        start = 0

        for i, active in enumerate(binary_mask):
            if active and not in_region:
                # Start new region
                start = i
                in_region = True
            elif not active and in_region:
                # End region
                regions.append((start, i))
                in_region = False

        # Close final region
        if in_region:
            regions.append((start, len(binary_mask)))

        return regions

    def get_sifat_statistics(self, sifat_predictions: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Get statistics about Sifat predictions.

        Args:
            sifat_predictions: Sifat predictions from decode()

        Returns:
            Dictionary with Sifat statistics
        """
        stats = {}

        for sifat_name, confidences in sifat_predictions.items():
            conf_array = np.array(confidences)

            stats[sifat_name] = {
                "mean_confidence": float(np.mean(conf_array)),
                "max_confidence": float(np.max(conf_array)),
                "active_frames": int(np.sum(conf_array > 0.5)),
                "total_frames": len(confidences),
                "active_ratio": float(np.mean(conf_array > 0.5))
            }

        return stats