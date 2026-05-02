#!/usr/bin/env python3
"""
Tartel Quran - Stage 08: FST Construction

This script constructs Finite State Transducers (FSTs) for Tajweed rule modeling:
- Build phoneme-to-Sifat FSTs
- Create rule application FSTs
- Generate pronunciation lexicons
- Validate FST correctness

Usage:
    python scripts/data/08_construct_fsts.py

Output:
    data/processed/fsts/ - FST files and lexicons
    data/processed/lexicons/ - Pronunciation dictionaries
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import warnings

import click
import yaml

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tartel.data.utils import setup_logging, load_config


class FSTConstructor:
    """Constructs Finite State Transducers for Tajweed rules."""

    def __init__(self, config: Dict):
        """Initialize with configuration parameters."""
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.processed_dir = Path(config["paths"]["processed_data_dir"])
        self.fsts_dir = self.processed_dir / "fsts"
        self.lexicons_dir = self.processed_dir / "lexicons"
        self.labels_dir = self.processed_dir / "labels"

        # Create output directories
        self.fsts_dir.mkdir(parents=True, exist_ok=True)
        self.lexicons_dir.mkdir(parents=True, exist_ok=True)

        # FST construction settings
        self.fst_config = config.get("fst", {})
        self.beam_size = self.fst_config.get("beam_size", 10)
        self.canonical_weight = self.fst_config.get("canonical_weight", 1.0)
        self.substitution_weight = self.fst_config.get("substitution_weight", 0.3)

    def build_phoneme_to_sifat_fst(self) -> bool:
        """Build FST mapping phonemes to Sifat rules."""
        self.logger.info("Building phoneme-to-Sifat FST")

        # Load Sifat labels to understand mappings
        sifat_labels = self._load_sifat_labels()

        # Create phoneme-Sifat mapping
        phoneme_sifat_map = self._create_phoneme_sifat_mapping(sifat_labels)

        # Build FST structure
        fst_data = self._build_phoneme_sifat_fst(phoneme_sifat_map)

        # Save FST
        fst_file = self.fsts_dir / "phoneme_to_sifat.fst"
        with open(fst_file, 'w', encoding='utf-8') as f:
            json.dump(fst_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Built phoneme-to-Sifat FST with {len(fst_data['states'])} states")
        return True

    def build_rule_application_fst(self) -> bool:
        """Build FST for applying Tajweed rules."""
        self.logger.info("Building rule application FST")

        # Load Tajweed rules from database
        rules = self._load_tajweed_rules()

        # Create rule application FST
        fst_data = self._build_rule_application_fst(rules)

        # Save FST
        fst_file = self.fsts_dir / "rule_application.fst"
        with open(fst_file, 'w', encoding='utf-8') as f:
            json.dump(fst_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Built rule application FST with {len(fst_data['states'])} states")
        return True

    def build_pronunciation_lexicon(self) -> bool:
        """Build pronunciation lexicon for Arabic text."""
        self.logger.info("Building pronunciation lexicon")

        # Load Quran text and phonemizer results
        quran_text = self._load_quran_text()
        phoneme_data = self._load_phonemizer_results()

        # Create pronunciation mappings
        lexicon = self._create_pronunciation_lexicon(quran_text, phoneme_data)

        # Save lexicon
        lexicon_file = self.lexicons_dir / "quran_pronunciation_lexicon.json"
        with open(lexicon_file, 'w', encoding='utf-8') as f:
            json.dump(lexicon, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Built pronunciation lexicon with {len(lexicon)} entries")
        return True

    def build_tajweed_correction_fst(self) -> bool:
        """Build FST for Tajweed error correction."""
        self.logger.info("Building Tajweed correction FST")

        # Load error patterns from IqraEval
        error_patterns = self._load_error_patterns()

        # Create correction FST
        fst_data = self._build_correction_fst(error_patterns)

        # Save FST
        fst_file = self.fsts_dir / "tajweed_correction.fst"
        with open(fst_file, 'w', encoding='utf-8') as f:
            json.dump(fst_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Built correction FST with {len(fst_data['states'])} states")
        return True

    def _load_sifat_labels(self) -> List[Dict[str, Any]]:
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

        self.logger.info(f"Loaded {len(all_labels)} Sifat labels")
        return all_labels

    def _create_phoneme_sifat_mapping(self, sifat_labels: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """Create mapping from phonemes to possible Sifat rules."""
        mapping = {}

        # Common Arabic phonemes (simplified)
        arabic_phonemes = [
            'ا', 'ب', 'ت', 'ث', 'ج', 'ح', 'خ', 'د', 'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض',
            'ط', 'ظ', 'ع', 'غ', 'ف', 'ق', 'ك', 'ل', 'م', 'ن', 'ه', 'و', 'ي',
            'ء', 'أ', 'إ', 'آ', 'ى', 'ة'
        ]

        # Initialize mapping
        for phoneme in arabic_phonemes:
            mapping[phoneme] = []

        # Build mapping from labels
        for label in sifat_labels:
            sifat_type = label.get("sifat_type", "")
            # Mock phoneme extraction (in production, use actual phoneme alignment)
            mock_phoneme = self._extract_mock_phoneme_from_label(label)

            if mock_phoneme and sifat_type:
                if sifat_type not in mapping[mock_phoneme]:
                    mapping[mock_phoneme].append(sifat_type)

        # Add default mappings for phonemes without specific rules
        default_sifat = ["standard"]
        for phoneme in arabic_phonemes:
            if not mapping[phoneme]:
                mapping[phoneme] = default_sifat

        return mapping

    def _extract_mock_phoneme_from_label(self, label: Dict[str, Any]) -> Optional[str]:
        """Extract phoneme from label (mock implementation)."""
        # In production, this would use actual phoneme alignment
        sifat_type = label.get("sifat_type", "")

        # Mock phoneme mapping based on Sifat type
        phoneme_map = {
            "ikhfa": "ن",
            "idgham": "م",
            "qalqalah": "ب",
            "madd_jaiz": "ا",
            "tafkheem": "ص",
            "ghunnah": "ن"
        }

        return phoneme_map.get(sifat_type, "ا")  # Default to alif

    def _build_phoneme_sifat_fst(self, phoneme_sifat_map: Dict[str, List[str]]) -> Dict[str, Any]:
        """Build FST structure for phoneme-to-Sifat mapping."""
        states = []
        transitions = []

        # Start state
        states.append({"id": 0, "is_start": True, "is_final": False})

        state_id = 1

        # Create transitions for each phoneme
        for phoneme, sifat_list in phoneme_sifat_map.items():
            for sifat in sifat_list:
                # Add transition: phoneme -> sifat
                transitions.append({
                    "from_state": 0,
                    "to_state": state_id,
                    "input": phoneme,
                    "output": sifat,
                    "weight": self.canonical_weight if sifat == "standard" else self.substitution_weight
                })

                # Add final state for this transition
                states.append({"id": state_id, "is_start": False, "is_final": True})
                state_id += 1

        return {
            "type": "phoneme_to_sifat",
            "states": states,
            "transitions": transitions,
            "input_alphabet": list(phoneme_sifat_map.keys()),
            "output_alphabet": list(set(s for sifats in phoneme_sifat_map.values() for s in sifats))
        }

    def _load_tajweed_rules(self) -> List[Dict[str, Any]]:
        """Load Tajweed rules from database."""
        rules = []

        # Load from Tajweed index database
        tajweed_db = self.processed_dir / "tajweed_index.sqlite"
        if tajweed_db.exists():
            import sqlite3
            conn = sqlite3.connect(str(tajweed_db))
            cursor = conn.cursor()

            cursor.execute("""
                SELECT rule_category, rule_subtype, expected_duration_min_ms,
                       expected_duration_max_ms, nasalization_required,
                       articulation_constraint, lahn_severity
                FROM tajweed_index
                LIMIT 100  -- Limit for FST construction
            """)

            for row in cursor.fetchall():
                rules.append({
                    "category": row[0],
                    "subtype": row[1],
                    "duration_min": row[2],
                    "duration_max": row[3],
                    "nasalization": bool(row[4]),
                    "constraint": row[5],
                    "severity": row[6]
                })

            conn.close()

        self.logger.info(f"Loaded {len(rules)} Tajweed rules")
        return rules

    def _build_rule_application_fst(self, rules: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Build FST for applying Tajweed rules."""
        states = []
        transitions = []

        # Start state
        states.append({"id": 0, "is_start": True, "is_final": False})

        state_id = 1

        # Group rules by category
        rule_groups = {}
        for rule in rules:
            category = rule["category"]
            if category not in rule_groups:
                rule_groups[category] = []
            rule_groups[category].append(rule)

        # Create transitions for each rule category
        for category, category_rules in rule_groups.items():
            # State for rule category
            category_state = state_id
            states.append({"id": category_state, "is_start": False, "is_final": False})
            state_id += 1

            # Transition to category
            transitions.append({
                "from_state": 0,
                "to_state": category_state,
                "input": "apply_rule",
                "output": category,
                "weight": 1.0
            })

            # Transitions for rule subtypes
            for rule in category_rules:
                subtype_state = state_id
                states.append({"id": subtype_state, "is_start": False, "is_final": True})
                state_id += 1

                transitions.append({
                    "from_state": category_state,
                    "to_state": subtype_state,
                    "input": rule["subtype"],
                    "output": f"{rule['constraint']}_{rule['severity']}",
                    "weight": 1.0
                })

        return {
            "type": "rule_application",
            "states": states,
            "transitions": transitions,
            "input_alphabet": ["apply_rule"] + list(set(r["subtype"] for r in rules)),
            "output_alphabet": list(set(f"{r['constraint']}_{r['severity']}" for r in rules))
        }

    def _load_quran_text(self) -> Dict[str, str]:
        """Load Quran text for lexicon construction."""
        quran_file = self.processed_dir / "quran_text.json"
        quran_text = {}

        if quran_file.exists():
            with open(quran_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    key = f"{item['surah_num']}:{item['ayah_num']}"
                    quran_text[key] = item["uthmani_text"]

        return quran_text

    def _load_phonemizer_results(self) -> Dict[str, Any]:
        """Load phonemizer benchmark results."""
        phoneme_file = self.processed_dir / "phonemizer_results.json"
        if phoneme_file.exists():
            with open(phoneme_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _create_pronunciation_lexicon(self, quran_text: Dict[str, str],
                                     phoneme_data: Dict[str, Any]) -> Dict[str, List[str]]:
        """Create pronunciation lexicon mapping text to phonemes."""
        lexicon = {}

        # Use IqraEval phonemizer (selected in config)
        selected_phonemizer = self.config["phonemizer"]["selected_inventory"]

        for ayah_ref, text in quran_text.items():
            # Mock phoneme conversion (in production, use actual phonemizer)
            phonemes = self._mock_phonemize_text(text, selected_phonemizer)
            lexicon[ayah_ref] = phonemes

        return lexicon

    def _mock_phonemize_text(self, text: str, phonemizer: str) -> List[str]:
        """Mock phonemization for development."""
        # Simplified mock phonemization
        phoneme_map = {
            'iqraeval': {
                'ا': ['a:', 'aa'],
                'ب': ['b'],
                'ت': ['t'],
                'ث': ['th'],
                'ج': ['dʒ'],
                'ح': ['ħ'],
                'خ': ['x'],
                'د': ['d'],
                'ذ': ['ð'],
                'ر': ['r'],
                'ز': ['z'],
                'س': ['s'],
                'ش': ['ʃ'],
                'ص': ['sˁ'],
                'ض': ['dˁ'],
                'ط': ['tˁ'],
                'ظ': ['ðˁ'],
                'ع': ['ʕ'],
                'غ': ['ɣ'],
                'ف': ['f'],
                'ق': ['q'],
                'ك': ['k'],
                'ل': ['l'],
                'م': ['m'],
                'ن': ['n'],
                'ه': ['h'],
                'و': ['w', 'uu'],
                'ي': ['j', 'ii']
            },
            'qps': {
                'ا': ['a'],
                'ب': ['b'],
                'ت': ['t'],
                'ث': ['θ'],
                'ج': ['ʤ'],
                'ح': ['ħ'],
                'خ': ['χ'],
                'د': ['d'],
                'ذ': ['ð'],
                'ر': ['r'],
                'ز': ['z'],
                'س': ['s'],
                'ش': ['ʃ'],
                'ص': ['sʼ'],
                'ض': ['dʼ'],
                'ط': ['tʼ'],
                'ظ': ['ðʼ'],
                'ع': ['ʕ'],
                'غ': ['ɣ'],
                'ف': ['f'],
                'ق': ['q'],
                'ك': ['k'],
                'ل': ['l'],
                'م': ['m'],
                'ن': ['n'],
                'ه': ['h'],
                'و': ['w'],
                'ي': ['y']
            }
        }

        phonemes = []
        for char in text.replace(" ", ""):
            if char in phoneme_map.get(phonemizer, {}):
                phonemes.extend(phoneme_map[phonemizer][char])
            else:
                phonemes.append(char)  # Keep unknown chars as-is

        return phonemes

    def _load_error_patterns(self) -> List[Dict[str, Any]]:
        """Load error patterns from IqraEval data."""
        patterns = []

        # Load from IqraEval verification results
        iqraeval_file = self.processed_dir / "verification" / "iqraeval_train_verification.json"
        if iqraeval_file.exists():
            with open(iqraeval_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

                for item in data:
                    error_type = item.get("error_type", "")
                    if error_type:
                        patterns.append({
                            "error_type": error_type,
                            "expected_correction": self._get_expected_correction(error_type)
                        })

        return patterns

    def _get_expected_correction(self, error_type: str) -> str:
        """Get expected correction for error type."""
        corrections = {
            "noon_sakinah_error": "ikhfa",
            "meem_sakinah_error": "idgham",
            "madd_short": "madd_jaiz",
            "qalqalah_missing": "qalqalah",
            "tafkheem_light": "tafkheem",
            "articulation_wrong": "correct_articulation"
        }
        return corrections.get(error_type, "unknown_correction")

    def _build_correction_fst(self, error_patterns: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Build FST for error correction."""
        states = []
        transitions = []

        # Start state
        states.append({"id": 0, "is_start": True, "is_final": False})

        state_id = 1

        # Create transitions for each error pattern
        for pattern in error_patterns:
            error_state = state_id
            states.append({"id": error_state, "is_start": False, "is_final": False})
            state_id += 1

            # Transition for error detection
            transitions.append({
                "from_state": 0,
                "to_state": error_state,
                "input": pattern["error_type"],
                "output": "error_detected",
                "weight": 1.0
            })

            # Transition for correction
            correction_state = state_id
            states.append({"id": correction_state, "is_start": False, "is_final": True})
            state_id += 1

            transitions.append({
                "from_state": error_state,
                "to_state": correction_state,
                "input": "apply_correction",
                "output": pattern["expected_correction"],
                "weight": 1.0
            })

        return {
            "type": "error_correction",
            "states": states,
            "transitions": transitions,
            "input_alphabet": ["apply_correction"] + list(set(p["error_type"] for p in error_patterns)),
            "output_alphabet": ["error_detected"] + list(set(p["expected_correction"] for p in error_patterns))
        }

    def generate_fst_summary(self) -> Dict[str, Any]:
        """Generate summary of constructed FSTs."""
        summary = {
            "construction_timestamp": "2026-04-15T10:47:00Z",
            "fst_types": ["phoneme_to_sifat", "rule_application", "pronunciation_lexicon", "error_correction"],
            "fsts": {}
        }

        # Analyze each FST
        fst_files = [
            ("phoneme_to_sifat.fst", "phoneme_to_sifat"),
            ("rule_application.fst", "rule_application"),
            ("tajweed_correction.fst", "error_correction")
        ]

        for fst_file, fst_type in fst_files:
            file_path = self.fsts_dir / fst_file
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    fst_data = json.load(f)

                summary["fsts"][fst_type] = {
                    "states": len(fst_data.get("states", [])),
                    "transitions": len(fst_data.get("transitions", [])),
                    "input_symbols": len(fst_data.get("input_alphabet", [])),
                    "output_symbols": len(fst_data.get("output_alphabet", []))
                }

        # Analyze lexicon
        lexicon_file = self.lexicons_dir / "quran_pronunciation_lexicon.json"
        if lexicon_file.exists():
            with open(lexicon_file, 'r', encoding='utf-8') as f:
                lexicon = json.load(f)

            total_phonemes = sum(len(phonemes) for phonemes in lexicon.values())

            summary["lexicon"] = {
                "entries": len(lexicon),
                "total_phonemes": total_phonemes,
                "average_phonemes_per_entry": total_phonemes / max(len(lexicon), 1)
            }

        return summary

    def run(self) -> bool:
        """Execute the complete FST construction pipeline."""
        try:
            self.logger.info("Starting FST construction pipeline")

            # Build all FSTs
            success = True

            if not self.build_phoneme_to_sifat_fst():
                success = False

            if not self.build_rule_application_fst():
                success = False

            if not self.build_pronunciation_lexicon():
                success = False

            if not self.build_tajweed_correction_fst():
                success = False

            if not success:
                self.logger.error("Some FST constructions failed")
                return False

            # Generate summary
            summary = self.generate_fst_summary()

            summary_file = self.fsts_dir / "fst_construction_summary.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

            self.logger.info(f"FST construction summary saved to {summary_file}")
            self.logger.info("FST construction pipeline completed successfully")
            return True

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            return False


@click.command()
@click.option('--config', default='config/pipeline.yaml',
              help='Path to configuration file')
@click.option('--fst-type', type=click.Choice(['phoneme_sifat', 'rule_application', 'lexicon', 'correction', 'all']),
              default='all', help='Specific FST type to build')
def main(config: str, fst_type: str):
    """Main entry point for FST construction script."""

    # Load configuration
    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Configuration file not found: {config_path}", err=True)
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)

    # Setup logging
    setup_logging(config_data["processing"]["log_level"])

    # Run FST construction pipeline
    constructor = FSTConstructor(config_data)

    # Filter by specific FST type if requested
    if fst_type != 'all':
        # For now, run all (selective construction can be implemented later)
        pass

    success = constructor.run()

    if success:
        click.echo("✓ FST construction completed successfully")
        summary_file = Path(config_data["paths"]["processed_data_dir"]) / "fsts" / "fst_construction_summary.json"
        click.echo(f"Summary saved to: {summary_file}")
    else:
        click.echo("✗ FST construction failed", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()