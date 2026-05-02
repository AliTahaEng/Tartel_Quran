"""
Tartel Quran Model Architecture

Wav2Vec2-BERT with Multi-Level CTC heads for Tajweed rule detection.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
import torch
import torch.nn as nn

# Try to import transformers, fallback to mock if not available
try:
    from transformers import Wav2Vec2Model, Wav2Vec2Config
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: Transformers not available, using mock Wav2Vec2Model")

    class Wav2Vec2Model(nn.Module):
        """Mock Wav2Vec2Model for development."""
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.hidden_size = 768
            # Simple mock layers
            self.feature_extractor = nn.Conv1d(1, 512, 16, stride=5)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(512, 8, batch_first=True),
                num_layers=6
            )
            self.projector = nn.Linear(512, 768)

        def forward(self, input_values, attention_mask=None):
            # Mock forward pass
            x = self.feature_extractor(input_values.unsqueeze(1))
            x = x.transpose(1, 2)  # [batch, time, features]
            x = self.encoder(x)
            x = self.projector(x)
            return type('Output', (), {'last_hidden_state': x})()

    class Wav2Vec2Config:
        """Mock config."""
        def __init__(self):
            self.hidden_size = 768


from .config import ModelConfig


logger = logging.getLogger(__name__)


class MultiLevelCTCHead(nn.Module):
    """Multi-level CTC head for phoneme and Sifat prediction."""

    def __init__(
        self,
        input_size: int,
        phoneme_vocab_size: int,
        sifat_dimensions: int,
        dropout: float = 0.1
    ):
        super().__init__()

        # Phoneme CTC head
        self.phoneme_head = nn.Sequential(
            nn.Linear(input_size, input_size // 2),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Linear(input_size // 2, phoneme_vocab_size)
        )

        # Sifat CTC heads (one per dimension)
        self.sifat_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_size, input_size // 2),
                nn.Dropout(dropout),
                nn.ReLU(),
                nn.Linear(input_size // 2, 2)  # Binary classification for each Sifat
            ) for _ in range(sifat_dimensions)
        ])

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through CTC heads.

        Args:
            hidden_states: Encoder output [batch, time, hidden]

        Returns:
            phoneme_logits: [batch, time, vocab_size]
            sifat_logits: [batch, time, sifat_dims, 2]
        """
        # Phoneme prediction
        phoneme_logits = self.phoneme_head(hidden_states)

        # Sifat predictions
        sifat_logits = []
        for head in self.sifat_heads:
            logits = head(hidden_states)  # [batch, time, 2]
            sifat_logits.append(logits)

        sifat_logits = torch.stack(sifat_logits, dim=2)  # [batch, time, sifat_dims, 2]

        return phoneme_logits, sifat_logits


class AttentionDecoder(nn.Module):
    """Attention-based decoder for sequence generation."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.pos_encoding = nn.Parameter(torch.randn(1, 1000, hidden_size))

        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)

        self.output_projection = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through decoder.

        Args:
            tgt: Target sequence [batch, tgt_len]
            memory: Encoder output [batch, src_len, hidden]
            tgt_mask: Target mask [tgt_len, tgt_len]

        Returns:
            Output logits [batch, tgt_len, vocab_size]
        """
        # Embed target sequence
        tgt_embed = self.embedding(tgt)  # [batch, tgt_len, hidden]

        # Add positional encoding
        seq_len = tgt_embed.size(1)
        tgt_embed = tgt_embed + self.pos_encoding[:, :seq_len, :]

        # Create causal mask if not provided
        if tgt_mask is None:
            tgt_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
            tgt_mask = tgt_mask.to(tgt.device)

        # Decode
        output = self.decoder(
            tgt=tgt_embed,
            memory=memory,
            tgt_mask=tgt_mask
        )

        # Project to vocabulary
        logits = self.output_projection(output)

        return logits


class LanguageModel(nn.Module):
    """Simple n-gram language model for regularization."""

    def __init__(self, vocab_size: int, order: int = 5):
        super().__init__()
        self.order = order
        self.vocab_size = vocab_size

        # N-gram counts (simplified - in practice use proper LM)
        self.ngram_counts = nn.Parameter(torch.ones(order, vocab_size, vocab_size))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """Compute language model score for sequence."""
        # Simplified scoring - return uniform probability
        batch_size, seq_len = sequence.size()
        return torch.ones(batch_size, seq_len, self.vocab_size) / self.vocab_size


class TartelModel(nn.Module):
    """Complete Tartel Quran model with Wav2Vec2-BERT encoder and Multi-Level CTC heads."""

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        # Load Wav2Vec2-BERT encoder
        if TRANSFORMERS_AVAILABLE:
            self.encoder = Wav2Vec2Model.from_pretrained(config.encoder)
        else:
            logger.warning("Using mock Wav2Vec2Model for development")
            mock_config = Wav2Vec2Config()
            self.encoder = Wav2Vec2Model(mock_config)

        # Freeze encoder if needed (unfreeze for fine-tuning)
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Get encoder output size
        if hasattr(self.encoder.config, 'hidden_size'):
            hidden_size = self.encoder.config.hidden_size
        else:
            hidden_size = self.encoder.hidden_size

        # Multi-level CTC heads
        self.ctc_heads = MultiLevelCTCHead(
            input_size=hidden_size,
            phoneme_vocab_size=config.ctc_heads["phoneme"]["vocab_size"],
            sifat_dimensions=config.ctc_heads["sifat"]["dimensions"]
        )

        # Attention decoder (optional)
        if config.attention_decoder:
            self.decoder = AttentionDecoder(
                vocab_size=config.ctc_heads["phoneme"]["vocab_size"],
                hidden_size=config.attention_decoder["hidden_size"],
                num_layers=config.attention_decoder["num_layers"],
                num_heads=config.attention_decoder["num_heads"],
                dropout=config.attention_decoder["dropout"]
            )
        else:
            self.decoder = None

        # Language model (optional)
        if config.language_model:
            self.lm = LanguageModel(
                vocab_size=config.ctc_heads["phoneme"]["vocab_size"],
                order=config.language_model["order"]
            )
        else:
            self.lm = None

        logger.info(f"Initialized TartelModel with {self.count_parameters()} parameters")

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_encoder(self):
        """Freeze encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        logger.info("Encoder frozen")

    def unfreeze_encoder(self):
        """Unfreeze encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        logger.info("Encoder unfrozen")

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        phoneme_targets: Optional[torch.Tensor] = None,
        phoneme_lengths: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            waveforms: Audio waveforms [batch, time]
            waveform_lengths: Valid lengths [batch]
            phoneme_targets: Target phoneme sequences [batch, tgt_len] (optional)
            phoneme_lengths: Target lengths [batch] (optional)

        Returns:
            Dictionary with model outputs
        """
        batch_size = waveforms.size(0)

        # Encoder forward pass
        encoder_outputs = self.encoder(
            input_values=waveforms,
            attention_mask=(waveform_lengths > 0).long()
        )

        hidden_states = encoder_outputs.last_hidden_state  # [batch, time, hidden]

        # CTC heads
        phoneme_logits, sifat_logits = self.ctc_heads(hidden_states)

        outputs = {
            "phoneme_logits": phoneme_logits,  # [batch, time, vocab_size]
            "sifat_logits": sifat_logits,      # [batch, time, sifat_dims, 2]
            "encoder_outputs": hidden_states,  # [batch, time, hidden]
            "waveform_lengths": waveform_lengths
        }

        # Attention decoder (if targets provided)
        if self.decoder is not None and phoneme_targets is not None:
            # Create decoder input (shift targets right for teacher forcing)
            decoder_input = torch.cat([
                torch.full((batch_size, 1), self.decoder.embedding.num_embeddings - 2, device=phoneme_targets.device),  # <sos>
                phoneme_targets[:, :-1]
            ], dim=1)

            decoder_outputs = self.decoder(
                tgt=decoder_input,
                memory=hidden_states
            )

            outputs["decoder_logits"] = decoder_outputs

        # Language model (if available)
        if self.lm is not None and phoneme_targets is not None:
            lm_scores = self.lm(phoneme_targets)
            outputs["lm_scores"] = lm_scores

        return outputs

    def get_ctc_logits(self) -> torch.Tensor:
        """Get phoneme CTC logits for CTC loss."""
        return self.ctc_heads.phoneme_head

    def get_sifat_logits(self) -> List[torch.Tensor]:
        """Get Sifat CTC logits for CTC loss."""
        return self.ctc_heads.sifat_heads


def create_model(config: ModelConfig) -> TartelModel:
    """Factory function to create Tartel model."""
    return TartelModel(config)


def load_checkpoint(model: TartelModel, checkpoint_path: str) -> TartelModel:
    """Load model checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # Load state dict
    model.load_state_dict(state_dict, strict=False)

    logger.info(f"Loaded checkpoint from {checkpoint_path}")
    return model