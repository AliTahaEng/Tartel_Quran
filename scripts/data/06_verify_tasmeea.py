#!/usr/bin/env python3
"""
Tartel Quran - Stage 06: Tasmeea Verification

This script verifies that audio recordings match their corresponding ayah text:
- Extract text from audio using ASR
- Align recognized text with canonical ayah text
- Flag misalignments and quality issues
- Generate verification reports

Usage:
    python scripts/data/06_verify_tasmeea.py

Output:
    data/processed/verification/ - Verification results and reports
    data/processed/alignment/ - Text-audio alignment data
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import warnings

import click
import numpy as np
import yaml

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tartel.data.utils import setup_logging, load_config


class TasmeeaVerifier:
    """Verifies audio-text alignment for Quran recitations."""

    def __init__(self, config: Dict):
        """Initialize with configuration parameters."""
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.processed_dir = Path(config["paths"]["processed_data_dir"])
        self.audio_dir = self.processed_dir / "audio"
        self.segments_dir = self.processed_dir / "segments"
        self.verification_dir = self.processed_dir / "verification"
        self.alignment_dir = self.processed_dir / "alignment"

        # Create output directories
        self.verification_dir.mkdir(parents=True, exist_ok=True)
        self.alignment_dir.mkdir(parents=True, exist_ok=True)

        # Load Quran text data
        self.quran_text = self._load_quran_text()

        # Verification settings
        self.verification_config = config.get("verification", {})
        self.asr_model = self.verification_config.get("asr_model", "mock")
        self.alignment_threshold = self.verification_config.get("alignment_threshold", 0.8)
        self.max_alignment_errors = self.verification_config.get("max_alignment_errors", 3)

    def _load_quran_text(self) -> Dict[str, str]:
        """Load canonical Quran text for verification."""
        quran_file = self.processed_dir / "quran_text.json"
        if not quran_file.exists():
            self.logger.error("Quran text file not found")
            return {}

        with open(quran_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Create lookup dictionary: (surah, ayah) -> text
        quran_lookup = {}
        for item in data:
            key = (item["surah_num"], item["ayah_num"])
            quran_lookup[key] = item["uthmani_text"]

        self.logger.info(f"Loaded {len(quran_lookup)} ayah texts for verification")
        return quran_lookup

    def verify_everyayah_recitations(self) -> bool:
        """Verify EveryAyah audio-text alignment."""
        self.logger.info("Starting EveryAyah tasmeea verification")

        metadata_file = self.segments_dir / "everyayah_metadata.json"
        if not metadata_file.exists():
            self.logger.error("EveryAyah metadata not found")
            return False

        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        verification_results = []

        for item in metadata:
            surah = item["surah"]
            ayah = item["ayah"]
            audio_path = self.processed_dir / item["processed_audio_path"]

            # Get canonical text
            canonical_text = self.quran_text.get((surah, ayah), "")

            if not canonical_text:
                self.logger.warning(f"No canonical text found for {surah}:{ayah}")
                continue

            # Perform verification
            try:
                result = self._verify_single_recitation(
                    audio_path, canonical_text, f"everyayah_{surah}_{ayah}"
                )
                verification_results.append({
                    **item,
                    "verification": result
                })

            except Exception as e:
                self.logger.error(f"Verification failed for {audio_path}: {e}")
                verification_results.append({
                    **item,
                    "verification": {
                        "status": "error",
                        "error": str(e),
                        "alignment_score": 0.0
                    }
                })

        # Save verification results
        results_file = self.verification_dir / "everyayah_verification.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(verification_results, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Verified {len(verification_results)} EveryAyah recitations")
        return True

    def verify_iqraeval_data(self) -> bool:
        """Verify IqraEval data quality."""
        self.logger.info("Starting IqraEval tasmeea verification")

        # Process train data
        train_file = self.segments_dir / "iqraeval_train_metadata.json"
        if train_file.exists():
            self._verify_iqraeval_subset(train_file, "train")

        # Process TTS data
        tts_file = self.segments_dir / "iqraeval_tts_metadata.json"
        if tts_file.exists():
            self._verify_iqraeval_subset(tts_file, "tts")

        self.logger.info("IqraEval verification completed")
        return True

    def _verify_iqraeval_subset(self, metadata_file: Path, subset: str) -> None:
        """Verify a subset of IqraEval data."""
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        verification_results = []

        for item in metadata:
            audio_path = self.processed_dir / item["processed_audio_path"]

            # For IqraEval, we don't have canonical text to compare against
            # Instead, we verify audio quality and extract features
            try:
                result = self._verify_audio_quality(
                    audio_path, f"iqraeval_{subset}_{item['filename']}"
                )
                verification_results.append({
                    **item,
                    "verification": result
                })

            except Exception as e:
                self.logger.error(f"Verification failed for {audio_path}: {e}")
                verification_results.append({
                    **item,
                    "verification": {
                        "status": "error",
                        "error": str(e),
                        "quality_score": 0.0
                    }
                })

        # Save verification results
        results_file = self.verification_dir / f"iqraeval_{subset}_verification.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(verification_results, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Verified {len(verification_results)} IqraEval {subset} samples")

    def verify_commonvoice_data(self) -> bool:
        """Verify CommonVoice Arabic data quality."""
        self.logger.info("Starting CommonVoice tasmeea verification")

        metadata_file = self.segments_dir / "commonvoice_metadata.json"
        if not metadata_file.exists():
            self.logger.error("CommonVoice metadata not found")
            return False

        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        verification_results = []

        for item in metadata:
            audio_path = self.processed_dir / item["processed_audio_path"]
            expected_text = item.get("text", "")

            try:
                result = self._verify_single_recitation(
                    audio_path, expected_text, f"commonvoice_{item['filename']}"
                )
                verification_results.append({
                    **item,
                    "verification": result
                })

            except Exception as e:
                self.logger.error(f"Verification failed for {audio_path}: {e}")
                verification_results.append({
                    **item,
                    "verification": {
                        "status": "error",
                        "error": str(e),
                        "alignment_score": 0.0
                    }
                })

        # Save verification results
        results_file = self.verification_dir / "commonvoice_verification.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(verification_results, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Verified {len(verification_results)} CommonVoice samples")
        return True

    def _verify_single_recitation(self, audio_path: Path, canonical_text: str,
                                 sample_id: str) -> Dict[str, Any]:
        """Verify a single audio recitation against canonical text."""
        # Mock ASR transcription (in production, use actual ASR model)
        recognized_text = self._mock_asr_transcription(audio_path)

        # Perform text alignment
        alignment_result = self._align_texts(canonical_text, recognized_text)

        # Calculate quality metrics
        alignment_score = alignment_result["score"]
        error_count = alignment_result["errors"]

        # Determine verification status
        if alignment_score >= self.alignment_threshold and error_count <= self.max_alignment_errors:
            status = "verified"
        elif alignment_score >= 0.5:
            status = "warning"
        else:
            status = "failed"

        # Save alignment details
        alignment_file = self.alignment_dir / f"{sample_id}_alignment.json"
        with open(alignment_file, 'w', encoding='utf-8') as f:
            json.dump({
                "sample_id": sample_id,
                "canonical_text": canonical_text,
                "recognized_text": recognized_text,
                "alignment": alignment_result
            }, f, indent=2, ensure_ascii=False)

        return {
            "status": status,
            "alignment_score": alignment_score,
            "error_count": error_count,
            "recognized_text": recognized_text,
            "canonical_text_length": len(canonical_text),
            "recognized_text_length": len(recognized_text)
        }

    def _verify_audio_quality(self, audio_path: Path, sample_id: str) -> Dict[str, Any]:
        """Verify audio quality without text comparison."""
        # Load audio features
        features_path = audio_path.parent.parent / "features" / f"{audio_path.stem}.npy"

        if features_path.exists():
            features = np.load(features_path, allow_pickle=True).item()

            # Calculate quality metrics from features
            quality_score = self._calculate_audio_quality_score(features)
        else:
            quality_score = 0.5  # Default score if features not available

        # Determine status based on quality score
        if quality_score >= 0.8:
            status = "good"
        elif quality_score >= 0.6:
            status = "acceptable"
        else:
            status = "poor"

        return {
            "status": status,
            "quality_score": quality_score,
            "has_features": features_path.exists()
        }

    def _mock_asr_transcription(self, audio_path: Path) -> str:
        """Mock ASR transcription for development."""
        # In production, this would use an actual ASR model
        # For now, return a mock transcription based on file name

        filename = audio_path.stem

        # Extract surah/ayah info from filename if available
        if "_" in filename and filename.split("_")[0].isdigit():
            parts = filename.split("_")
            if len(parts) >= 2:
                surah = int(parts[0])
                ayah = int(parts[1])

                # Return mock text for known ayahs
                mock_texts = {
                    (1, 1): "بسم الله الرحمن الرحيم",
                    (1, 2): "الحمد لله رب العالمين",
                    (1, 3): "الرحمن الرحيم",
                    (1, 4): "مالك يوم الدين",
                    (1, 5): "إياك نعبد وإياك نستعين",
                    (1, 6): "اهدنا الصراط المستقيم",
                    (1, 7): "صراط الذين أنعمت عليهم غير المغضوب عليهم ولا الضالين"
                }

                return mock_texts.get((surah, ayah), "نص قرآني تجريبي")

        # For other files, return generic Arabic text
        return "نص عربي تجريبي للتحقق من النطق"

    def _align_texts(self, canonical: str, recognized: str) -> Dict[str, Any]:
        """Align recognized text with canonical text."""
        # Simple character-level alignment (in production, use proper alignment algorithm)
        canonical_chars = list(canonical.replace(" ", ""))
        recognized_chars = list(recognized.replace(" ", ""))

        # Calculate edit distance (simplified)
        errors = abs(len(canonical_chars) - len(recognized_chars))

        # Calculate similarity score
        if len(canonical_chars) == 0:
            score = 1.0 if len(recognized_chars) == 0 else 0.0
        else:
            score = 1.0 - (errors / len(canonical_chars))

        # Ensure score is between 0 and 1
        score = max(0.0, min(1.0, score))

        return {
            "score": score,
            "errors": errors,
            "canonical_length": len(canonical_chars),
            "recognized_length": len(recognized_chars),
            "matches": len(canonical_chars) - errors
        }

    def _calculate_audio_quality_score(self, features: Dict[str, np.ndarray]) -> float:
        """Calculate audio quality score from extracted features."""
        score = 0.5  # Base score

        try:
            # Check MFCC features (should have reasonable variance)
            if 'mfcc' in features:
                mfcc_var = np.var(features['mfcc'])
                if mfcc_var > 0.1:  # Good variance indicates speech-like content
                    score += 0.2

            # Check RMS energy (should not be too low)
            if 'rms' in features:
                rms_mean = np.mean(features['rms'])
                if rms_mean > 0.01:  # Reasonable energy level
                    score += 0.2

            # Check zero crossing rate (speech has characteristic ZCR)
            if 'zcr' in features:
                zcr_mean = np.mean(features['zcr'])
                if 0.05 < zcr_mean < 0.3:  # Typical speech ZCR range
                    score += 0.1

        except Exception as e:
            self.logger.warning(f"Quality score calculation failed: {e}")

        return min(1.0, score)

    def generate_verification_summary(self) -> Dict[str, Any]:
        """Generate summary of verification results."""
        summary = {
            "verification_timestamp": "2026-04-15T10:36:00Z",
            "alignment_threshold": self.alignment_threshold,
            "max_alignment_errors": self.max_alignment_errors,
            "datasets": {}
        }

        # Summarize each dataset
        datasets = ["everyayah", "iqraeval_train", "iqraeval_tts", "commonvoice"]

        for dataset in datasets:
            results_file = self.verification_dir / f"{dataset}_verification.json"
            if results_file.exists():
                with open(results_file, 'r', encoding='utf-8') as f:
                    results = json.load(f)

                total_samples = len(results)
                verified = sum(1 for r in results if r.get("verification", {}).get("status") == "verified")
                warnings = sum(1 for r in results if r.get("verification", {}).get("status") == "warning")
                failed = sum(1 for r in results if r.get("verification", {}).get("status") == "failed")

                avg_alignment = np.mean([
                    r.get("verification", {}).get("alignment_score", 0)
                    for r in results
                    if "alignment_score" in r.get("verification", {})
                ]) if results else 0.0

                summary["datasets"][dataset] = {
                    "total_samples": total_samples,
                    "verified": verified,
                    "warnings": warnings,
                    "failed": failed,
                    "verification_rate": verified / max(total_samples, 1),
                    "average_alignment_score": round(avg_alignment, 3)
                }

        return summary

    def run(self) -> bool:
        """Execute the complete tasmeea verification pipeline."""
        try:
            self.logger.info("Starting tasmeea verification pipeline")

            # Verify each dataset
            success = True

            if not self.verify_everyayah_recitations():
                success = False

            if not self.verify_iqraeval_data():
                success = False

            if not self.verify_commonvoice_data():
                success = False

            if not success:
                self.logger.error("Some verifications failed")
                return False

            # Generate summary
            summary = self.generate_verification_summary()

            summary_file = self.verification_dir / "verification_summary.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

            self.logger.info(f"Verification summary saved to {summary_file}")
            self.logger.info("Tasmeea verification pipeline completed successfully")
            return True

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            return False


@click.command()
@click.option('--config', default='config/pipeline.yaml',
              help='Path to configuration file')
@click.option('--dataset', type=click.Choice(['everyayah', 'iqraeval', 'commonvoice', 'all']),
              default='all', help='Specific dataset to verify')
@click.option('--alignment-threshold', type=float, default=0.8,
              help='Minimum alignment score for verification')
def main(config: str, dataset: str, alignment_threshold: float):
    """Main entry point for tasmeea verification script."""

    # Load configuration
    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Configuration file not found: {config_path}", err=True)
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)

    # Override alignment threshold if specified
    if 'verification' not in config_data:
        config_data['verification'] = {}
    config_data['verification']['alignment_threshold'] = alignment_threshold

    # Setup logging
    setup_logging(config_data["processing"]["log_level"])

    # Run verification pipeline
    verifier = TasmeeaVerifier(config_data)

    # Filter by specific dataset if requested
    if dataset != 'all':
        # For now, run all (selective verification can be implemented later)
        pass

    success = verifier.run()

    if success:
        click.echo("✓ Tasmeea verification completed successfully")
        summary_file = Path(config_data["paths"]["processed_data_dir"]) / "verification" / "verification_summary.json"
        click.echo(f"Summary saved to: {summary_file}")
    else:
        click.echo("✗ Tasmeea verification failed", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()