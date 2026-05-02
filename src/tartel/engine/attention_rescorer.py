"""
Attention Rescorer for Tartel Inference Engine

Uses transformer decoder for hypothesis rescoring to improve accuracy.
"""

import logging
from typing import List, Tuple, Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


class AttentionRescorer:
    """
    Attention-based rescorer that uses a transformer decoder to rescore
    CTC hypotheses and improve accuracy.
    """

    def __init__(self, model: nn.Module, config):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device

        # Get decoder from model if available
        self.decoder = getattr(model, 'decoder', None)

        if self.decoder is None:
            logger.warning("No attention decoder found in model, rescoring disabled")
        else:
            logger.info("AttentionRescorer initialized with transformer decoder")

    def rescore(self, phoneme_hypotheses: List[str],
                encoder_outputs: Dict[str, torch.Tensor]) -> Tuple[List[str], List[float]]:
        """
        Rescore phoneme hypotheses using attention decoder.

        Args:
            phoneme_hypotheses: List of phoneme strings from CTC decoder
            encoder_outputs: Encoder outputs dictionary

        Returns:
            Tuple of (rescored_phonemes, updated_confidences)
        """
        if self.decoder is None or not phoneme_hypotheses:
            return phoneme_hypotheses, [1.0] * len(phoneme_hypotheses)

        try:
            # Convert phonemes to token IDs
            token_ids = self._phonemes_to_ids(phoneme_hypotheses)

            # Get encoder outputs
            encoded_features = encoder_outputs.get("encoded_features")
            if encoded_features is None:
                logger.warning("No encoded features for rescoring")
                return phoneme_hypotheses, [1.0] * len(phoneme_hypotheses)

            # Rescore hypothesis
            rescored_ids, score = self._rescore_hypothesis(token_ids, encoded_features)

            # Convert back to phonemes
            rescored_phonemes = self._ids_to_phonemes(rescored_ids)

            # Calculate confidence based on score
            confidence = float(torch.sigmoid(score))

            return rescored_phonemes, [confidence] * len(rescored_phonemes)

        except Exception as e:
            logger.error(f"Rescoring failed: {e}")
            return phoneme_hypotheses, [1.0] * len(phoneme_hypotheses)

    def _phonemes_to_ids(self, phonemes: List[str]) -> torch.Tensor:
        """Convert phoneme strings to token IDs."""
        # This is a simplified mapping - in practice would use vocab
        token_ids = []
        for phoneme in phonemes:
            # Extract number from "phoneme_X" format
            try:
                if phoneme.startswith("phoneme_"):
                    token_id = int(phoneme.split("_")[1])
                else:
                    token_id = 1  # Default token
                token_ids.append(token_id)
            except (ValueError, IndexError):
                token_ids.append(1)  # Default token

        return torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)

    def _ids_to_phonemes(self, token_ids: torch.Tensor) -> List[str]:
        """Convert token IDs back to phoneme strings."""
        phonemes = []
        for token_id in token_ids.squeeze(0).cpu().numpy():
            phonemes.append(f"phoneme_{token_id}")
        return phonemes

    def _rescore_hypothesis(self, token_ids: torch.Tensor,
                           encoded_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rescore a single hypothesis using the attention decoder.

        Args:
            token_ids: Token IDs [batch, seq_len]
            encoded_features: Encoder features [batch, time, hidden]

        Returns:
            Tuple of (rescored_ids, score)
        """
        batch_size = token_ids.size(0)

        # Create decoder input (shift right for teacher forcing)
        decoder_input = torch.cat([
            torch.full((batch_size, 1), 0, device=self.device),  # <sos> token
            token_ids[:, :-1]
        ], dim=1)

        # Create padding mask for decoder input
        decoder_padding_mask = (decoder_input != 0)  # Assume 0 is pad token

        # Forward pass through decoder
        with torch.no_grad():
            decoder_outputs = self.decoder(
                tgt=decoder_input,
                memory=encoded_features,
                tgt_key_padding_mask=~decoder_padding_mask
            )

        # Get logits for next token prediction
        next_token_logits = decoder_outputs[:, :-1]  # Remove last prediction

        # Calculate score as average log probability of correct tokens
        target_tokens = token_ids[:, 1:]  # Remove <sos>

        # Gather log probabilities for target tokens
        log_probs = F.log_softmax(next_token_logits, dim=-1)
        target_log_probs = log_probs.gather(2, target_tokens.unsqueeze(-1)).squeeze(-1)

        # Mask out padding
        target_mask = (target_tokens != 0)
        valid_log_probs = target_log_probs * target_mask.float()

        # Average score
        score = valid_log_probs.sum() / target_mask.float().sum().clamp(min=1)

        return token_ids, score

    def rescore_multiple_hypotheses(self, hypotheses: List[List[str]],
                                   encoder_outputs: Dict[str, torch.Tensor],
                                   num_candidates: int = 5) -> List[Tuple[List[str], float]]:
        """
        Rescore multiple hypotheses and return top candidates.

        Args:
            hypotheses: List of phoneme hypothesis lists
            encoder_outputs: Encoder outputs dictionary
            num_candidates: Number of top candidates to return

        Returns:
            List of (hypothesis, score) tuples, sorted by score
        """
        if self.decoder is None:
            # Return hypotheses with default scores
            return [(hyp, 1.0) for hyp in hypotheses[:num_candidates]]

        scored_hypotheses = []

        for hypothesis in hypotheses:
            try:
                rescored_hyp, score = self.rescore(hypothesis, encoder_outputs)
                scored_hypotheses.append((rescored_hyp, float(score)))
            except Exception as e:
                logger.error(f"Failed to rescore hypothesis: {e}")
                scored_hypotheses.append((hypothesis, 0.0))

        # Sort by score (highest first)
        scored_hypotheses.sort(key=lambda x: x[1], reverse=True)

        return scored_hypotheses[:num_candidates]


class LengthPenaltyRescorer:
    """Simple length penalty rescorer for CTC hypotheses."""

    def __init__(self, length_penalty: float = 0.1):
        self.length_penalty = length_penalty

    def rescore(self, phoneme_hypotheses: List[str],
                encoder_outputs: Dict[str, torch.Tensor]) -> Tuple[List[str], List[float]]:
        """
        Apply length penalty to hypotheses.

        Args:
            phoneme_hypotheses: List of phoneme strings
            encoder_outputs: Encoder outputs (unused)

        Returns:
            Tuple of (phonemes, confidence_scores)
        """
        # Length penalty: prefer longer hypotheses
        length_score = len(phoneme_hypotheses) * self.length_penalty

        # Normalize to [0, 1] range
        confidence = min(1.0, max(0.0, length_score))

        return phoneme_hypotheses, [confidence] * len(phoneme_hypotheses)


class CombinedRescorer:
    """Combines multiple rescoring strategies."""

    def __init__(self, attention_rescorer: Optional[AttentionRescorer] = None,
                 length_penalty: float = 0.1):
        self.attention_rescorer = attention_rescorer
        self.length_rescorer = LengthPenaltyRescorer(length_penalty)

    def rescore(self, phoneme_hypotheses: List[str],
                encoder_outputs: Dict[str, torch.Tensor]) -> Tuple[List[str], List[float]]:
        """
        Apply combined rescoring.

        Args:
            phoneme_hypotheses: List of phoneme strings
            encoder_outputs: Encoder outputs

        Returns:
            Tuple of (rescored_phonemes, combined_confidence)
        """
        # Apply attention rescoring first
        if self.attention_rescorer:
            phonemes, attn_conf = self.attention_rescorer.rescore(phoneme_hypotheses, encoder_outputs)
        else:
            phonemes, attn_conf = phoneme_hypotheses, [1.0] * len(phoneme_hypotheses)

        # Apply length penalty
        _, length_conf = self.length_rescorer.rescore(phonemes, encoder_outputs)

        # Combine confidences
        combined_conf = []
        for a, l in zip(attn_conf, length_conf):
            combined_conf.append((a + l) / 2)  # Simple average

        return phonemes, combined_conf