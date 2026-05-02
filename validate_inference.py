#!/usr/bin/env python3
"""
Validation script for Tartel Inference Engine

Tests the complete inference pipeline with mock data.
"""

import sys
import os
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_inference_imports():
    """Test that all inference modules can be imported."""
    print("Testing inference engine imports...")

    try:
        from tartel.engine import (
            TartelInferenceEngine, InferenceConfig, InferenceResult,
            AudioPreprocessor, StreamingEncoder, CTCDecoder, SifatDecoder,
            AttentionRescorer, AnalysisPipeline
        )
        print("✓ All inference modules imported successfully")
        return True
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

def test_inference_config():
    """Test inference configuration."""
    print("\nTesting inference configuration...")

    try:
        from tartel.engine import InferenceConfig

        config = InferenceConfig(
            model_path="mock_model.pt",
            device="cpu",
            chunk_size_ms=80,
            beam_size=5
        )

        assert config.chunk_size_ms == 80
        assert config.beam_size == 5
        print("✓ InferenceConfig created successfully")
        return True
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return False

def test_audio_preprocessor():
    """Test audio preprocessing."""
    print("\nTesting audio preprocessor...")

    try:
        from tartel.engine import AudioPreprocessor, InferenceConfig

        config = InferenceConfig(model_path="mock_model.pt")
        preprocessor = AudioPreprocessor(config)

        # Test with mock audio
        mock_audio = np.random.randn(16000).astype(np.float32)  # 1 second at 16kHz
        processed = preprocessor.preprocess(mock_audio)

        assert len(processed) > 0
        assert processed.dtype == np.float32
        print("✓ AudioPreprocessor working correctly")
        return True
    except Exception as e:
        print(f"❌ Audio preprocessor test failed: {e}")
        return False

def test_ctc_decoder():
    """Test CTC decoder."""
    print("\nTesting CTC decoder...")

    try:
        from tartel.engine import CTCDecoder, InferenceConfig
        import torch

        config = InferenceConfig(model_path="mock_model.pt")
        decoder = CTCDecoder(config)

        # Create mock logits
        batch_size, time_steps, vocab_size = 1, 50, 68
        logits = torch.randn(batch_size, time_steps, vocab_size)

        phonemes, confidences = decoder.decode(logits)

        assert isinstance(phonemes, list)
        assert isinstance(confidences, list)
        assert len(phonemes) == len(confidences)
        print("✓ CTCDecoder working correctly")
        return True
    except Exception as e:
        print(f"❌ CTC decoder test failed: {e}")
        return False

def test_sifat_decoder():
    """Test Sifat decoder."""
    print("\nTesting Sifat decoder...")

    try:
        from tartel.engine import SifatDecoder, InferenceConfig
        import torch

        config = InferenceConfig(model_path="mock_model.pt")
        decoder = SifatDecoder(config)

        # Create mock Sifat logits
        time_steps, sifat_dims, classes = 50, 10, 2
        sifat_logits = torch.randn(time_steps, sifat_dims, classes)

        predictions = decoder.decode(sifat_logits)

        assert isinstance(predictions, dict)
        assert len(predictions) == 10  # 10 Sifat dimensions
        assert all(isinstance(v, list) for v in predictions.values())
        print("✓ SifatDecoder working correctly")
        return True
    except Exception as e:
        print(f"❌ Sifat decoder test failed: {e}")
        return False

def test_analysis_pipeline():
    """Test analysis pipeline."""
    print("\nTesting analysis pipeline...")

    try:
        from tartel.engine import AnalysisPipeline, InferenceConfig, WordAlignment
        import torch

        config = InferenceConfig(model_path="mock_model.pt")
        pipeline = AnalysisPipeline(config)

        # Create mock inputs
        phonemes = ["phoneme_1", "phoneme_2", "phoneme_3"]
        sifat_predictions = {
            "ikhfa": [0.1, 0.8, 0.2],
            "idgham": [0.9, 0.1, 0.3],
            "madd": [0.0, 0.0, 0.0]
        }
        encoder_outputs = {
            "phoneme_logits": torch.randn(10, 68),
            "sifat_logits": torch.randn(10, 10, 2)
        }

        results = pipeline.analyze(phonemes, sifat_predictions, encoder_outputs)

        assert isinstance(results, dict)
        assert "word_alignments" in results
        assert "errors" in results
        print("✓ AnalysisPipeline working correctly")
        return True
    except Exception as e:
        print(f"❌ Analysis pipeline test failed: {e}")
        return False

def test_mock_inference_engine():
    """Test inference engine with mock model."""
    print("\nTesting mock inference engine...")

    try:
        from tartel.engine import TartelInferenceEngine, InferenceConfig
        from tartel.training.model import TartelModel
        from tartel.training.config import ModelConfig, TartelTrainingConfig
        import torch
        import queue

        # Create mock model
        model_config = ModelConfig()
        mock_model = TartelModel(model_config)

        # Create config
        config = InferenceConfig(
            model_path="",  # Not used for mock
            device="cpu"
        )

        # Manually set model for testing
        engine = TartelInferenceEngine.__new__(TartelInferenceEngine)
        engine.config = config
        engine.device = torch.device("cpu")
        engine.model = mock_model
        engine.is_processing = False
        engine.audio_buffer = []  # Initialize missing attributes
        engine.processing_queue = queue.Queue()
        engine.result_queue = queue.Queue()
        engine.processing_thread = None

        # Initialize components
        engine._initialize_components()

        # Test status
        status = engine.get_status()
        assert isinstance(status, dict)
        assert "model_loaded" in status

        print("✓ Mock inference engine working correctly")
        return True
    except Exception as e:
        print(f"❌ Mock inference engine test failed: {e}")
        return False

def main():
    """Run all validation tests."""
    print("🔍 Validating Tartel Inference Engine")
    print("=" * 50)

    # Change to project root
    os.chdir(Path(__file__).parent)

    tests = [
        test_inference_imports,
        test_inference_config,
        test_audio_preprocessor,
        test_ctc_decoder,
        test_sifat_decoder,
        test_analysis_pipeline,
        test_mock_inference_engine
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1

    print("\n" + "=" * 50)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All inference engine tests passed!")
        print("\n🚀 Ready for SP4: Backend API Implementation")
        return 0
    else:
        print("❌ Some tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())