"""
Tartel Quran Inference Engine

Real-time inference engine for Tajweed rule detection and corrective feedback.
"""

import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
import torch
import numpy as np
from dataclasses import dataclass
import threading
import queue
import time


logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference engine."""
    model_path: str
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    chunk_size_ms: int = 80  # Audio chunk size in milliseconds
    stride_ms: int = 40      # Overlap between chunks
    sample_rate: int = 16000
    beam_size: int = 10
    max_context_length: int = 1000
    confidence_threshold: float = 0.7
    enable_streaming: bool = True
    enable_vad: bool = True
    enable_denoising: bool = False


@dataclass
class InferenceResult:
    """Result from inference processing."""
    phonemes: List[str]
    phoneme_confidences: List[float]
    sifat_predictions: Dict[str, List[float]]
    word_timestamps: List[Tuple[float, float, str]]
    errors: List[Dict[str, Any]]
    processing_time_ms: float
    confidence_score: float


class TartelInferenceEngine:
    """
    Real-time inference engine for Tartel Quran.

    Processes streaming audio and provides Tajweed rule analysis
    with corrective feedback.
    """

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.device = torch.device(config.device)

        # Initialize components
        self.model = None
        self.audio_preprocessor = None
        self.streaming_encoder = None
        self.ctc_decoder = None
        self.sifat_decoder = None
        self.attention_rescorer = None
        self.analysis_pipeline = None

        # Processing state
        self.audio_buffer = []
        self.processing_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.is_processing = False
        self.processing_thread = None

        # Load model
        self._load_model()

        # Initialize components
        self._initialize_components()

        logger.info(f"TartelInferenceEngine initialized on {self.device}")

    def _load_model(self):
        """Load the trained Tartel model."""
        try:
            # Load configuration
            config_path = Path(self.config.model_path).parent / "config.yaml"
            if config_path.exists():
                from ..training.config import load_config
                train_config = load_config(str(config_path))
            else:
                # Fallback to default config
                from ..training.config import TartelTrainingConfig
                train_config = TartelTrainingConfig()

            # Create model
            from ..training.model import create_model
            self.model = create_model(train_config.model)

            # Load checkpoint
            self.model = load_checkpoint(self.model, self.config.model_path)
            self.model.to(self.device)
            self.model.eval()

            logger.info(f"Model loaded from {self.config.model_path}")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _initialize_components(self):
        """Initialize all inference components."""
        # Import here to avoid circular imports
        from .audio_preprocessor import AudioPreprocessor
        from .streaming_encoder import StreamingEncoder
        from .ctc_decoder import CTCDecoder
        from .sifat_decoder import SifatDecoder
        from .attention_rescorer import AttentionRescorer
        from .analysis_pipeline import AnalysisPipeline

        # Initialize components
        self.audio_preprocessor = AudioPreprocessor(self.config)
        self.streaming_encoder = StreamingEncoder(self.model, self.config)
        self.ctc_decoder = CTCDecoder(self.config)
        self.sifat_decoder = SifatDecoder(self.config)
        self.attention_rescorer = AttentionRescorer(self.model, self.config)
        self.analysis_pipeline = AnalysisPipeline(self.config)

        logger.info("All inference components initialized")

    def start_processing(self):
        """Start the processing thread."""
        if self.processing_thread is None:
            self.is_processing = True
            self.processing_thread = threading.Thread(target=self._processing_loop)
            self.processing_thread.daemon = True
            self.processing_thread.start()
            logger.info("Processing thread started")

    def stop_processing(self):
        """Stop the processing thread."""
        self.is_processing = False
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
            self.processing_thread = None
        logger.info("Processing thread stopped")

    def process_audio_chunk(self, audio_chunk: np.ndarray) -> Optional[InferenceResult]:
        """
        Process a chunk of audio data.

        Args:
            audio_chunk: Audio data as numpy array (16kHz, mono)

        Returns:
            InferenceResult if processing is complete, None otherwise
        """
        if not self.is_processing:
            return None

        # Add to processing queue
        self.processing_queue.put(audio_chunk)

        # Try to get result (non-blocking)
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None

    def process_audio_file(self, audio_path: str) -> InferenceResult:
        """
        Process a complete audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Complete inference result
        """
        start_time = time.time()

        # Load and preprocess audio
        audio_data = self.audio_preprocessor.load_audio(audio_path)
        processed_audio = self.audio_preprocessor.preprocess(audio_data)

        # Encode audio
        encoder_outputs = self.streaming_encoder.process_complete_audio(processed_audio)

        # Decode phonemes
        phonemes, phoneme_confidences = self.ctc_decoder.decode(encoder_outputs["phoneme_logits"])

        # Decode Sifat
        sifat_predictions = self.sifat_decoder.decode(encoder_outputs["sifat_logits"])

        # Rescore with attention if available
        if self.attention_rescorer:
            phonemes, phoneme_confidences = self.attention_rescorer.rescore(
                phonemes, encoder_outputs
            )

        # Run analysis pipeline
        analysis_result = self.analysis_pipeline.analyze(
            phonemes, sifat_predictions, encoder_outputs
        )

        # Combine results
        result = InferenceResult(
            phonemes=phonemes,
            phoneme_confidences=phoneme_confidences,
            sifat_predictions=sifat_predictions,
            word_timestamps=analysis_result.get("word_timestamps", []),
            errors=analysis_result.get("errors", []),
            processing_time_ms=(time.time() - start_time) * 1000,
            confidence_score=np.mean(phoneme_confidences) if phoneme_confidences else 0.0
        )

        return result

    def _processing_loop(self):
        """Main processing loop for streaming inference."""
        logger.info("Starting processing loop")

        while self.is_processing:
            try:
                # Get audio chunk from queue
                audio_chunk = self.processing_queue.get(timeout=0.1)

                # Process chunk
                result = self._process_chunk(audio_chunk)

                # Put result in output queue
                if result:
                    self.result_queue.put(result)

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                continue

        logger.info("Processing loop ended")

    def _process_chunk(self, audio_chunk: np.ndarray) -> Optional[InferenceResult]:
        """Process a single audio chunk."""
        try:
            # Preprocess audio chunk
            processed_chunk = self.audio_preprocessor.preprocess_chunk(audio_chunk)

            # Add to buffer
            self.audio_buffer.append(processed_chunk)

            # Maintain buffer size
            max_buffer_size = int(self.config.max_context_length / self.config.chunk_size_ms * 2)
            if len(self.audio_buffer) > max_buffer_size:
                self.audio_buffer = self.audio_buffer[-max_buffer_size:]

            # Check if we have enough context for inference
            if len(self.audio_buffer) < 5:  # Minimum context
                return None

            # Concatenate buffer for processing
            context_audio = np.concatenate(self.audio_buffer)

            # Encode
            encoder_outputs = self.streaming_encoder.process_chunk(context_audio)

            # Only return results if we have high confidence or silence detected
            phoneme_logits = encoder_outputs.get("phoneme_logits")
            if phoneme_logits is None:
                return None

            # Quick confidence check
            max_probs = torch.softmax(phoneme_logits, dim=-1).max(dim=-1).values
            avg_confidence = max_probs.mean().item()

            if avg_confidence < self.config.confidence_threshold:
                return None

            # Decode phonemes
            phonemes, phoneme_confidences = self.ctc_decoder.decode(phoneme_logits)

            # Decode Sifat
            sifat_logits = encoder_outputs.get("sifat_logits")
            sifat_predictions = {}
            if sifat_logits is not None:
                sifat_predictions = self.sifat_decoder.decode(sifat_logits)

            # Create result
            result = InferenceResult(
                phonemes=phonemes,
                phoneme_confidences=phoneme_confidences,
                sifat_predictions=sifat_predictions,
                word_timestamps=[],  # Will be filled by analysis pipeline
                errors=[],  # Will be filled by analysis pipeline
                processing_time_ms=0.0,  # Not tracked for streaming
                confidence_score=avg_confidence
            )

            return result

        except Exception as e:
            logger.error(f"Error processing chunk: {e}")
            return None

    def get_status(self) -> Dict[str, Any]:
        """Get engine status information."""
        return {
            "device": str(self.device),
            "model_loaded": self.model is not None,
            "is_processing": self.is_processing,
            "buffer_size": len(self.audio_buffer),
            "queue_size": self.processing_queue.qsize(),
            "config": {
                "chunk_size_ms": self.config.chunk_size_ms,
                "stride_ms": self.config.stride_ms,
                "beam_size": self.config.beam_size,
                "confidence_threshold": self.config.confidence_threshold
            }
        }

    def reset(self):
        """Reset the engine state."""
        self.audio_buffer = []
        # Clear queues
        while not self.processing_queue.empty():
            try:
                self.processing_queue.get_nowait()
            except queue.Empty:
                break
        while not self.result_queue.empty():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break
        logger.info("Engine state reset")