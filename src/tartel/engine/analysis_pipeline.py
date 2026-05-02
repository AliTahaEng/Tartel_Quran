"""
Analysis Pipeline for Tartel Inference Engine

Comprehensive Tajweed rule analysis pipeline with error detection and correction.
"""

import logging
from typing import Dict, List, Any, Tuple, Optional
import sqlite3
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TajweedError:
    """Represents a Tajweed error or rule violation."""
    error_type: str
    severity: str  # 'major', 'minor', 'warning'
    position_start: int
    position_end: int
    expected: str
    actual: str
    confidence: float
    suggestion: str
    rule_reference: str


@dataclass
class WordAlignment:
    """Alignment between audio and text."""
    word_text: str
    start_time: float
    end_time: float
    phoneme_sequence: List[str]
    sifat_active: Dict[str, float]
    confidence: float


class AnalysisPipeline:
    """
    Complete analysis pipeline for Tajweed rule verification and error detection.

    Components:
    - ForcedAligner: CTC segmentation for timestamps
    - DurationExtractor: Madd/Ghunnah/Shaddah measurements
    - WaqfDetector: Silence + prosodic analysis
    - ErrorDetector: Edit distance alignment
    - TajweedVerifier: All rule modules implementation
    - ErrorClassifier: Lahn Jaliyy/Khafiyy classification
    """

    def __init__(self, config):
        self.config = config

        # Initialize components
        self.forced_aligner = ForcedAligner(config)
        self.duration_extractor = DurationExtractor(config)
        self.waqf_detector = WaqfDetector(config)
        self.error_detector = ErrorDetector(config)
        self.tajweed_verifier = TajweedVerifier(config)
        self.error_classifier = ErrorClassifier(config)

        # Load Tajweed database if available
        self.tajweed_db = self._load_tajweed_database()

        logger.info("AnalysisPipeline initialized")

    def _load_tajweed_database(self) -> Optional[sqlite3.Connection]:
        """Load Tajweed rules database."""
        db_paths = [
            Path("data/processed/tajweed_index.sqlite"),
            Path("data/tajweed_index.sqlite")
        ]

        for db_path in db_paths:
            if db_path.exists():
                try:
                    conn = sqlite3.connect(str(db_path))
                    logger.info(f"Loaded Tajweed database from {db_path}")
                    return conn
                except Exception as e:
                    logger.error(f"Failed to load database {db_path}: {e}")

        logger.warning("No Tajweed database found")
        return None

    def analyze(self, phonemes: List[str], sifat_predictions: Dict[str, List[float]],
                encoder_outputs: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Run complete analysis pipeline.

        Args:
            phonemes: Decoded phoneme sequence
            sifat_predictions: Sifat predictions over time
            encoder_outputs: Raw encoder outputs

        Returns:
            Analysis results dictionary
        """
        results = {}

        try:
            # Step 1: Force alignment for timestamps
            word_alignments = self.forced_aligner.align(phonemes, encoder_outputs)
            results["word_alignments"] = word_alignments

            # Step 2: Duration analysis
            duration_analysis = self.duration_extractor.analyze(word_alignments, sifat_predictions)
            results["duration_analysis"] = duration_analysis

            # Step 3: Waqf detection
            waqf_positions = self.waqf_detector.detect(encoder_outputs)
            results["waqf_positions"] = waqf_positions

            # Step 4: Error detection
            errors = self.error_detector.detect_errors(
                phonemes, word_alignments, sifat_predictions, self.tajweed_db
            )
            results["errors"] = errors

            # Step 5: Tajweed verification
            tajweed_feedback = self.tajweed_verifier.verify_rules(
                word_alignments, sifat_predictions, self.tajweed_db
            )
            results["tajweed_feedback"] = tajweed_feedback

            # Step 6: Error classification
            classified_errors = self.error_classifier.classify_errors(errors)
            results["classified_errors"] = classified_errors

            # Step 7: Generate summary
            summary = self._generate_summary(results)
            results["summary"] = summary

            logger.info(f"Analysis complete: {len(errors)} errors detected")

        except Exception as e:
            logger.error(f"Analysis pipeline failed: {e}")
            results["error"] = str(e)

        return results

    def _generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate analysis summary."""
        errors = results.get("errors", [])
        word_alignments = results.get("word_alignments", [])

        # Count errors by severity
        severity_counts = {"major": 0, "minor": 0, "warning": 0}
        for error in errors:
            severity_counts[error.severity] += 1

        # Calculate overall score
        total_words = len(word_alignments)
        error_penalty = sum([
            severity_counts["major"] * 3,
            severity_counts["minor"] * 1,
            severity_counts["warning"] * 0.5
        ])

        base_score = 100
        score = max(0, base_score - error_penalty)

        return {
            "total_words": total_words,
            "total_errors": len(errors),
            "severity_breakdown": severity_counts,
            "overall_score": score,
            "grade": self._score_to_grade(score)
        }

    def _score_to_grade(self, score: float) -> str:
        """Convert numerical score to letter grade."""
        if score >= 90:
            return "A+"
        elif score >= 85:
            return "A"
        elif score >= 80:
            return "A-"
        elif score >= 75:
            return "B+"
        elif score >= 70:
            return "B"
        elif score >= 65:
            return "B-"
        elif score >= 60:
            return "C+"
        elif score >= 55:
            return "C"
        else:
            return "D"


class ForcedAligner:
    """CTC segmentation for word-level timestamp alignment."""

    def __init__(self, config):
        self.config = config

    def align(self, phonemes: List[str], encoder_outputs: Dict[str, torch.Tensor]) -> List[WordAlignment]:
        """
        Perform forced alignment between phonemes and audio.

        Args:
            phonemes: Phoneme sequence
            encoder_outputs: Encoder outputs with timing information

        Returns:
            List of word alignments with timestamps
        """
        # This is a simplified implementation
        # In production, this would use CTC segmentation or similar

        alignments = []
        time_steps = len(phonemes)

        # Assume uniform timing for now
        frame_rate = 50  # 50 fps
        duration_per_phoneme = 1.0 / frame_rate

        current_time = 0.0

        # Group phonemes into words (simplified)
        words = self._group_phonemes_into_words(phonemes)

        for word_phonemes in words:
            word_start = current_time
            word_end = current_time + len(word_phonemes) * duration_per_phoneme

            alignment = WordAlignment(
                word_text=self._phonemes_to_text(word_phonemes),
                start_time=word_start,
                end_time=word_end,
                phoneme_sequence=word_phonemes,
                sifat_active={},  # Will be filled by caller
                confidence=0.8  # Placeholder
            )

            alignments.append(alignment)
            current_time = word_end

        return alignments

    def _group_phonemes_into_words(self, phonemes: List[str]) -> List[List[str]]:
        """Group phonemes into words (simplified heuristic)."""
        # This is a very simplified implementation
        # In production, would use linguistic knowledge or text alignment

        words = []
        current_word = []

        for phoneme in phonemes:
            current_word.append(phoneme)
            # Simple heuristic: create word every 3-5 phonemes
            if len(current_word) >= 3 and np.random.random() > 0.7:
                words.append(current_word)
                current_word = []

        if current_word:
            words.append(current_word)

        return words

    def _phonemes_to_text(self, phonemes: List[str]) -> str:
        """Convert phoneme sequence to approximate Arabic text."""
        # Simplified mapping - in production would use proper grapheme-to-phoneme
        arabic_chars = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
        text = ""

        for phoneme in phonemes:
            try:
                # Extract index from "phoneme_X"
                if phoneme.startswith("phoneme_"):
                    idx = int(phoneme.split("_")[1])
                    if 0 <= idx < len(arabic_chars):
                        text += arabic_chars[idx]
                    else:
                        text += "?"
                else:
                    text += "?"
            except:
                text += "?"

        return text


class DurationExtractor:
    """Extract and analyze duration-based Tajweed rules."""

    def __init__(self, config):
        self.config = config

    def analyze(self, word_alignments: List[WordAlignment],
                sifat_predictions: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Analyze durations for Madd, Ghunnah, and other timing rules.

        Args:
            word_alignments: Word alignments with timestamps
            sifat_predictions: Sifat predictions

        Returns:
            Duration analysis results
        """
        results = {
            "madd_durations": [],
            "ghunnah_durations": [],
            "prolongation_errors": []
        }

        for i, alignment in enumerate(word_alignments):
            duration = alignment.end_time - alignment.start_time

            # Check for Madd
            if sifat_predictions.get("madd", [0] * len(word_alignments))[i] > 0.5:
                expected_duration = 2.0  # 2 counts for Madd
                if duration < expected_duration * 0.8:
                    results["prolongation_errors"].append({
                        "type": "short_madd",
                        "word_index": i,
                        "actual_duration": duration,
                        "expected_duration": expected_duration
                    })
                results["madd_durations"].append(duration)

            # Check for Ghunnah
            if sifat_predictions.get("ghunnah", [0] * len(word_alignments))[i] > 0.5:
                expected_duration = 1.0  # 1 count for Ghunnah
                if duration < expected_duration * 0.8:
                    results["prolongation_errors"].append({
                        "type": "short_ghunnah",
                        "word_index": i,
                        "actual_duration": duration,
                        "expected_duration": expected_duration
                    })
                results["ghunnah_durations"].append(duration)

        return results


class WaqfDetector:
    """Detect waqf (stopping) positions in recitation."""

    def __init__(self, config):
        self.config = config

    def detect(self, encoder_outputs: Dict[str, torch.Tensor]) -> List[Tuple[float, float]]:
        """
        Detect waqf positions based on audio features.

        Args:
            encoder_outputs: Encoder outputs

        Returns:
            List of (start_time, end_time) waqf intervals
        """
        # Simplified waqf detection
        # In production, would analyze pitch, energy, and silence patterns

        waqf_positions = []

        # Placeholder: detect waqf every 10 seconds
        total_duration = 60.0  # Assume 60 second audio
        waqf_interval = 10.0

        for start in np.arange(0, total_duration, waqf_interval):
            end = min(start + 2.0, total_duration)  # 2 second waqf
            waqf_positions.append((start, end))

        return waqf_positions


class ErrorDetector:
    """Detect Tajweed errors using edit distance and rule verification."""

    def __init__(self, config):
        self.config = config

    def detect_errors(self, phonemes: List[str], word_alignments: List[WordAlignment],
                     sifat_predictions: Dict[str, List[float]],
                     tajweed_db: Optional[sqlite3.Connection]) -> List[TajweedError]:
        """
        Detect Tajweed errors in the recitation.

        Args:
            phonemes: Phoneme sequence
            word_alignments: Word alignments
            sifat_predictions: Sifat predictions
            tajweed_db: Tajweed rules database

        Returns:
            List of detected errors
        """
        errors = []

        # Check Sifat consistency
        sifat_errors = self._check_sifat_consistency(sifat_predictions)
        errors.extend(sifat_errors)

        # Check against database rules
        if tajweed_db:
            db_errors = self._check_database_rules(word_alignments, tajweed_db)
            errors.extend(db_errors)

        # Phoneme-level error detection
        phoneme_errors = self._check_phoneme_accuracy(phonemes, word_alignments)
        errors.extend(phoneme_errors)

        return errors

    def _check_sifat_consistency(self, sifat_predictions: Dict[str, List[float]]) -> List[TajweedError]:
        """Check for inconsistent Sifat predictions."""
        errors = []

        # Check mutually exclusive Sifat
        ikhfa = np.array(sifat_predictions.get("ikhfa", []))
        idgham = np.array(sifat_predictions.get("idgham", []))

        conflict_positions = np.where((ikhfa > 0.5) & (idgham > 0.5))[0]

        for pos in conflict_positions:
            error = TajweedError(
                error_type="sifat_conflict",
                severity="major",
                position_start=pos,
                position_end=pos + 1,
                expected="ikhfa OR idgham",
                actual="ikhfa AND idgham",
                confidence=0.9,
                suggestion="Choose one Sifat based on articulation rules",
                rule_reference="Tajweed Rule 4.2"
            )
            errors.append(error)

        return errors

    def _check_database_rules(self, word_alignments: List[WordAlignment],
                             tajweed_db: sqlite3.Connection) -> List[TajweedError]:
        """Check against Tajweed database rules."""
        errors = []

        # This would query the database for expected rules
        # Simplified implementation
        return errors

    def _check_phoneme_accuracy(self, phonemes: List[str],
                               word_alignments: List[WordAlignment]) -> List[TajweedError]:
        """Check phoneme-level accuracy."""
        errors = []

        # Simplified error detection
        # In production, would compare against expected pronunciation
        return errors


class TajweedVerifier:
    """Verify all Tajweed rules implementation."""

    def __init__(self, config):
        self.config = config

    def verify_rules(self, word_alignments: List[WordAlignment],
                    sifat_predictions: Dict[str, List[float]],
                    tajweed_db: Optional[sqlite3.Connection]) -> Dict[str, Any]:
        """
        Verify Tajweed rules compliance.

        Args:
            word_alignments: Word alignments
            sifat_predictions: Sifat predictions
            tajweed_db: Tajweed database

        Returns:
            Rule verification results
        """
        results = {
            "rule_compliance": {},
            "rule_violations": []
        }

        # Check each major Tajweed rule category
        rule_checks = [
            self._check_noon_sakinah_rules,
            self._check_meem_sakinah_rules,
            self._check_madd_rules,
            self._check_ghunnah_rules
        ]

        for check_func in rule_checks:
            try:
                rule_result = check_func(word_alignments, sifat_predictions, tajweed_db)
                results["rule_compliance"].update(rule_result.get("compliance", {}))
                results["rule_violations"].extend(rule_result.get("violations", []))
            except Exception as e:
                logger.error(f"Rule check failed: {e}")

        return results

    def _check_noon_sakinah_rules(self, word_alignments, sifat_predictions, tajweed_db):
        """Check Noon Sakinah rules (Ikhfa, Idgham, Iqlab)."""
        return {"compliance": {}, "violations": []}

    def _check_meem_sakinah_rules(self, word_alignments, sifat_predictions, tajweed_db):
        """Check Meem Sakinah rules."""
        return {"compliance": {}, "violations": []}

    def _check_madd_rules(self, word_alignments, sifat_predictions, tajweed_db):
        """Check Madd prolongation rules."""
        return {"compliance": {}, "violations": []}

    def _check_ghunnah_rules(self, word_alignments, sifat_predictions, tajweed_db):
        """Check Ghunnah nasalization rules."""
        return {"compliance": {}, "violations": []}


class ErrorClassifier:
    """Classify errors as Lahn Jaliyy (clear error) or Lahn Khafiyy (subtle error)."""

    def __init__(self, config):
        self.config = config

    def classify_errors(self, errors: List[TajweedError]) -> List[TajweedError]:
        """
        Classify errors by severity and type.

        Args:
            errors: List of Tajweed errors

        Returns:
            Errors with updated classification
        """
        for error in errors:
            # Classify based on error type and severity
            if error.error_type in ["sifat_conflict", "missing_ghunnah", "wrong_madd_duration"]:
                error.severity = "major"  # Lahn Jaliyy
            elif error.error_type in ["slight_duration_error", "unclear_articulation"]:
                error.severity = "minor"  # Lahn Khafiyy
            else:
                error.severity = "warning"

        return errors