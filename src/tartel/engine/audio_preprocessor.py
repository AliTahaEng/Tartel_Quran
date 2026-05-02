"""
Audio Preprocessor for Tartel Inference Engine

Handles audio loading, preprocessing, VAD, and denoising for real-time inference.
"""

import logging
from typing import Optional, Tuple, List
import numpy as np
import torch
import torchaudio
from scipy import signal
import io

# Optional imports
try:
    import silero_vad
    SILERO_AVAILABLE = True
except ImportError:
    SILERO_AVAILABLE = False

try:
    import rnnoise
    RNNOISE_AVAILABLE = True
except ImportError:
    RNNOISE_AVAILABLE = False


logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """Audio preprocessing for Tartel inference engine."""

    def __init__(self, config):
        self.config = config
        self.sample_rate = config.sample_rate
        self.chunk_size_samples = int(config.chunk_size_ms * self.sample_rate / 1000)
        self.stride_samples = int(config.stride_ms * self.sample_rate / 1000)

        # Initialize VAD if available
        self.vad_model = None
        if config.enable_vad and SILERO_AVAILABLE:
            self.vad_model = self._load_vad_model()
            logger.info("VAD model loaded")
        elif config.enable_vad:
            logger.warning("VAD requested but silero-vad not available")

        # Initialize denoising if available
        self.denoiser = None
        if config.enable_denoising and RNNOISE_AVAILABLE:
            self.denoiser = rnnoise.RNNoise()
            logger.info("RNNoise denoiser loaded")
        elif config.enable_denoising:
            logger.warning("Denoising requested but rnnoise not available")

    def _load_vad_model(self):
        """Load Silero VAD model."""
        try:
            model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False
            )
            get_speech_timestamps = utils[0]
            return model, get_speech_timestamps
        except Exception as e:
            logger.error(f"Failed to load VAD model: {e}")
            return None

    def load_audio(self, audio_path: str) -> np.ndarray:
        """
        Load audio file and convert to standard format.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio data as numpy array (16kHz, mono, float32)
        """
        try:
            # Load audio
            waveform, sample_rate = torchaudio.load(audio_path)

            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # Resample to 16kHz if needed
            if sample_rate != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sample_rate, self.sample_rate)
                waveform = resampler(waveform)

            # Convert to numpy and normalize
            audio_data = waveform.squeeze().numpy().astype(np.float32)

            # Normalize to [-1, 1]
            if audio_data.max() > 1.0 or audio_data.min() < -1.0:
                audio_data = audio_data / max(abs(audio_data.max()), abs(audio_data.min()))

            logger.info(f"Loaded audio: {len(audio_data)} samples, {len(audio_data)/self.sample_rate:.2f}s")
            return audio_data

        except Exception as e:
            logger.error(f"Failed to load audio {audio_path}: {e}")
            raise

    def load_audio_from_bytes(self, audio_bytes: bytes, format: str = "wav") -> np.ndarray:
        """
        Load audio from bytes.

        Args:
            audio_bytes: Audio data as bytes
            format: Audio format ('wav', 'mp3', etc.)

        Returns:
            Audio data as numpy array
        """
        try:
            # Create audio buffer
            audio_buffer = io.BytesIO(audio_bytes)

            # Load with torchaudio
            waveform, sample_rate = torchaudio.load(audio_buffer)

            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # Resample if needed
            if sample_rate != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sample_rate, self.sample_rate)
                waveform = resampler(waveform)

            # Convert to numpy
            audio_data = waveform.squeeze().numpy().astype(np.float32)

            return audio_data

        except Exception as e:
            logger.error(f"Failed to load audio from bytes: {e}")
            raise

    def preprocess(self, audio_data: np.ndarray) -> np.ndarray:
        """
        Preprocess complete audio data.

        Args:
            audio_data: Raw audio data

        Returns:
            Preprocessed audio data
        """
        # Apply VAD to remove silence
        if self.vad_model:
            audio_data = self._apply_vad(audio_data)

        # Apply denoising
        if self.denoiser:
            audio_data = self._apply_denoising(audio_data)

        # Normalize
        audio_data = self._normalize_audio(audio_data)

        return audio_data

    def preprocess_chunk(self, audio_chunk: np.ndarray) -> np.ndarray:
        """
        Preprocess a chunk of audio data.

        Args:
            audio_chunk: Audio chunk

        Returns:
            Preprocessed chunk
        """
        # For chunks, we do minimal processing to maintain real-time performance
        # VAD and denoising are typically applied to complete utterances

        # Normalize
        audio_chunk = self._normalize_audio(audio_chunk)

        return audio_chunk

    def _apply_vad(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply Voice Activity Detection to remove silence."""
        if not self.vad_model:
            return audio_data

        try:
            model, get_speech_timestamps = self.vad_model

            # Convert to tensor
            audio_tensor = torch.from_numpy(audio_data).float()

            # Get speech timestamps
            speech_timestamps = get_speech_timestamps(
                audio_tensor,
                model,
                sampling_rate=self.sample_rate,
                threshold=0.5,
                min_speech_duration_ms=250,
                min_silence_duration_ms=500
            )

            if not speech_timestamps:
                logger.warning("No speech detected in audio")
                return audio_data

            # Extract speech segments
            speech_segments = []
            for timestamp in speech_timestamps:
                start_sample = int(timestamp['start'] * self.sample_rate / 1000)
                end_sample = int(timestamp['end'] * self.sample_rate / 1000)
                speech_segments.append(audio_data[start_sample:end_sample])

            # Concatenate speech segments
            if speech_segments:
                result = np.concatenate(speech_segments)
                logger.info(f"VAD: Reduced audio from {len(audio_data)} to {len(result)} samples")
                return result
            else:
                return audio_data

        except Exception as e:
            logger.error(f"VAD processing failed: {e}")
            return audio_data

    def _apply_denoising(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply noise reduction."""
        if not self.denoiser:
            return audio_data

        try:
            # RNNoise expects 16-bit PCM
            audio_int16 = (audio_data * 32767).astype(np.int16)

            # Process in frames
            frame_size = 480  # RNNoise frame size
            denoised_frames = []

            for i in range(0, len(audio_int16), frame_size):
                frame = audio_int16[i:i+frame_size]
                if len(frame) < frame_size:
                    # Pad last frame
                    frame = np.pad(frame, (0, frame_size - len(frame)), 'constant')

                # Denoise frame
                denoised_frame = self.denoiser.process_frame(frame)
                denoised_frames.append(denoised_frame)

            # Concatenate and convert back to float
            denoised_int16 = np.concatenate(denoised_frames)
            denoised_float = denoised_int16.astype(np.float32) / 32767.0

            logger.info("Applied denoising to audio")
            return denoised_float

        except Exception as e:
            logger.error(f"Denoising failed: {e}")
            return audio_data

    def _normalize_audio(self, audio_data: np.ndarray) -> np.ndarray:
        """Normalize audio to prevent clipping and ensure consistent levels."""
        # Remove DC offset
        audio_data = audio_data - np.mean(audio_data)

        # Normalize to [-1, 1] range
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            audio_data = audio_data / max_val

        return audio_data

    def get_audio_chunks(self, audio_data: np.ndarray) -> List[np.ndarray]:
        """
        Split audio into overlapping chunks for streaming processing.

        Args:
            audio_data: Complete audio data

        Returns:
            List of audio chunks
        """
        chunks = []
        hop_length = self.chunk_size_samples - self.stride_samples

        for start in range(0, len(audio_data) - self.chunk_size_samples + 1, hop_length):
            end = start + self.chunk_size_samples
            chunk = audio_data[start:end]
            chunks.append(chunk)

        # Add last partial chunk if needed
        if len(audio_data) % hop_length != 0:
            start = len(audio_data) - self.chunk_size_samples
            if start > 0:
                chunk = audio_data[start:]
                # Pad if necessary
                if len(chunk) < self.chunk_size_samples:
                    padding = np.zeros(self.chunk_size_samples - len(chunk))
                    chunk = np.concatenate([chunk, padding])
                chunks.append(chunk)

        logger.info(f"Split audio into {len(chunks)} chunks")
        return chunks

    def detect_silence(self, audio_chunk: np.ndarray, threshold: float = 0.01) -> bool:
        """
        Detect if audio chunk contains silence.

        Args:
            audio_chunk: Audio chunk
            threshold: RMS threshold for silence detection

        Returns:
            True if chunk is silent
        """
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        return rms < threshold