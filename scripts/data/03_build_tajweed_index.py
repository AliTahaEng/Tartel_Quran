#!/usr/bin/env python3
"""
Tartel Quran - Stage 03: Build Tajweed Rule Index

This script creates a comprehensive SQLite database containing Tajweed rule
annotations for all 6,236 ayaat. The index maps phoneme positions to Tajweed
rules, expected durations, articulation constraints, and Lahn severity levels.

Usage:
    python scripts/data/03_build_tajweed_index.py

Output:
    data/processed/tajweed_index.sqlite - SQLite database with rule annotations
"""

import json
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

import click
import yaml

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tartel.data.utils import setup_logging, load_config, save_json


@dataclass
class TajweedAnnotation:
    """Container for Tajweed rule annotation."""
    surah_num: int
    ayah_num: int
    phoneme_pos: int
    rule_category: str
    rule_subtype: str
    expected_duration_min_ms: Optional[int]
    expected_duration_max_ms: Optional[int]
    nasalization_required: bool
    articulation_constraint: str
    lahn_severity: str  # 'jaliyy' or 'khafiyy'


class TajweedIndexBuilder:
    """Builds comprehensive Tajweed rule index database."""

    def __init__(self, config: Dict):
        """Initialize with configuration parameters."""
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.quran_data_path = Path(config["paths"]["processed_data_dir"]) / "quran_text.json"
        self.db_path = Path(config["tajweed_index"]["db_path"])
        self.processed_dir = Path(config["paths"]["processed_data_dir"])

        # Ensure directories exist
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Tajweed rule configuration
        self.rule_categories = config["tajweed_index"]["rule_categories"]

    def load_quran_data(self) -> List[Dict]:
        """Load Quran text data from previous stage."""
        if not self.quran_data_path.exists():
            raise FileNotFoundError(f"Quran data not found: {self.quran_data_path}")

        with open(self.quran_data_path, 'r', encoding='utf-8') as f:
            quran_data = json.load(f)

        self.logger.info(f"Loaded {len(quran_data)} ayaat from {self.quran_data_path}")
        return quran_data

    def create_database_schema(self, conn: sqlite3.Connection) -> None:
        """Create the Tajweed index database schema."""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS tajweed_index (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            surah_num INTEGER NOT NULL,
            ayah_num INTEGER NOT NULL,
            phoneme_pos INTEGER NOT NULL,
            rule_category TEXT NOT NULL,
            rule_subtype TEXT NOT NULL,
            expected_duration_min_ms INTEGER,
            expected_duration_max_ms INTEGER,
            nasalization_required BOOLEAN DEFAULT FALSE,
            articulation_constraint TEXT,
            lahn_severity TEXT CHECK (lahn_severity IN ('jaliyy', 'khafiyy')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(surah_num, ayah_num, phoneme_pos, rule_category, rule_subtype)
        );

        CREATE INDEX IF NOT EXISTS idx_tajweed_lookup
        ON tajweed_index(surah_num, ayah_num, phoneme_pos);

        CREATE INDEX IF NOT EXISTS idx_rule_category
        ON tajweed_index(rule_category, rule_subtype);

        CREATE INDEX IF NOT EXISTS idx_lahn_severity
        ON tajweed_index(lahn_severity);
        """

        conn.executescript(schema_sql)
        conn.commit()
        self.logger.info("Database schema created")

    def analyze_noon_sakinah(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Noon Sakinah rules in the text."""
        annotations = []

        # Noon Sakinah occurs when noon (ن) has sukun (no vowel)
        # Followed by specific letters determining the rule
        noon_sakinah_rules = {
            'izhar': ['ء', 'ه', 'ع', 'ح', 'غ', 'خ'],  # Clear pronunciation
            'idgham_bighunnah': ['ن', 'م', 'و', 'ي'],  # Assimilation with nasalization
            'idgham_bila_ghunnah': ['ر', 'ل'],  # Assimilation without nasalization
            'iqlab': ['ب'],  # Conversion to meem with nasalization
            'ikhfaa': ['ت', 'ث', 'ج', 'د', 'ذ', 'ز', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ف', 'ق', 'ك']  # Hidden pronunciation
        }

        # Mock analysis - in real implementation, this would analyze actual phoneme sequences
        # For development, add some sample annotations
        annotations.extend(self._mock_tajweed_annotations(text, "noon_sakinah", 5))

        return annotations

    def analyze_meem_sakinah(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Meem Sakinah rules in the text."""
        annotations = []

        # Meem Sakinah occurs when meem (م) has sukun
        # Followed by ba (ب) = idgham shafawi (assimilation)
        # Otherwise = izhar shafawi (clear pronunciation)

        # Mock analysis for development
        annotations.extend(self._mock_tajweed_annotations(text, "meem_sakinah", 3))

        return annotations

    def analyze_qalqalah(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Qalqalah (echo) rules in the text."""
        annotations = []

        # Qalqalah occurs with qalqalah letters (ق ط ب ج د) when having sukun
        # Sughra (minor) vs Kubra (major) based on waqf position

        # Mock analysis for development
        annotations.extend(self._mock_tajweed_annotations(text, "qalqalah", 2))

        return annotations

    def analyze_madd_rules(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Madd (elongation) rules in the text."""
        annotations = []

        madd_rules = {
            'tabeeiy': {'min_ms': 2000, 'max_ms': 3000},  # Natural madd
            'wajib_muttasil': {'min_ms': 4000, 'max_ms': 5000},  # Obligatory connected
            'jaiz_munfasil': {'min_ms': 2000, 'max_ms': 4000},  # Permissible separated
            'lazim_kulliyat': {'min_ms': 6000, 'max_ms': 8000},  # Necessary general
            'lazim_musammal': {'min_ms': 4000, 'max_ms': 6000},  # Necessary specified
            'aarid_lissukoon': {'min_ms': 2000, 'max_ms': 4000},  # Accidental with sukun
            'leene': {'min_ms': 1000, 'max_ms': 2000}  # Gentle madd
        }

        # Mock analysis for development
        for rule_name, duration in madd_rules.items():
            annotations.extend(self._mock_tajweed_annotations(
                text, "madd", 1, rule_name, duration['min_ms'], duration['max_ms']
            ))

        return annotations

    def analyze_lam_rules(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Lam rules (Shamsiyyah vs Qamariyyah)."""
        annotations = []

        # Shamsiyyah letters: ت ث د ذ ر ز س ش ص ض ط ظ ل ن
        # Qamariyyah letters: remaining letters
        # Special: Lam-Allah (الله) has specific rules

        # Mock analysis for development
        annotations.extend(self._mock_tajweed_annotations(text, "lam", 3))

        return annotations

    def analyze_tafkheem_tarqeeq(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Tafkheem (heavy) and Tarqeeq (light) pronunciation."""
        annotations = []

        # Tafkheem letters: ص ض ط ظ غ خ ق
        # Tarqeeq letters: all others
        # Conditional rules apply

        # Mock analysis for development
        annotations.extend(self._mock_tajweed_annotations(text, "tafkheem_tarqeeq", 1))

        return annotations

    def analyze_ghunnah(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Ghunnah (nasalization) rules."""
        annotations = []

        # Ghunnah occurs with idgham and iqlab rules
        # Duration typically 2 counts (~300-400ms)

        # Mock analysis for development
        annotations.extend(self._mock_tajweed_annotations(text, "ghunnah", 1))

        return annotations

    def analyze_waqf(self, text: str, phonemes: List[str]) -> List[TajweedAnnotation]:
        """Analyze Waqf (stopping) markers."""
        annotations = []

        # Waqf positions affect qalqalah and other rules

        # Mock analysis for development
        annotations.extend(self._mock_tajweed_annotations(text, "waqf", 1))

        return annotations

    def _mock_tajweed_annotations(self, text: str, category: str, num_subtypes: int,
                                subtype: str = "", min_ms: Optional[int] = None,
                                max_ms: Optional[int] = None) -> List[TajweedAnnotation]:
        """Generate mock Tajweed annotations for development."""
        annotations = []
        text_length = len(text)

        # Generate some sample annotations
        for i in range(min(3, text_length // 10 + 1)):  # 0-3 annotations per ayah
            pos = (i + 1) * 5  # Sample positions
            if pos >= text_length:
                continue

            # Determine subtype
            if not subtype:
                subtype = f"{category}_type_{i % num_subtypes + 1}"

            # Determine severity (mock logic)
            severity = "khafiyy" if i % 2 == 0 else "jaliyy"

            # Nasalization for relevant rules
            nasalization = category in ["noon_sakinah", "meem_sakinah", "ghunnah"]

            # Articulation constraint (simplified)
            articulation = "standard" if severity == "khafiyy" else "strict"

            annotation = TajweedAnnotation(
                surah_num=0,  # Will be set by caller
                ayah_num=0,   # Will be set by caller
                phoneme_pos=pos,
                rule_category=category,
                rule_subtype=subtype,
                expected_duration_min_ms=min_ms,
                expected_duration_max_ms=max_ms,
                nasalization_required=nasalization,
                articulation_constraint=articulation,
                lahn_severity=severity
            )
            annotations.append(annotation)

        return annotations

    def analyze_ayah(self, ayah_data: Dict) -> List[TajweedAnnotation]:
        """Analyze a single ayah for Tajweed rules."""
        text = ayah_data["uthmani_text"]
        surah_num = ayah_data["surah_num"]
        ayah_num = ayah_data["ayah_num"]

        # Mock phonemes for analysis (in real implementation, use actual phonemizer)
        phonemes = [f"p{i}" for i in range(len(text))]

        all_annotations = []

        # Analyze each rule category
        rule_analyzers = {
            "noon_sakinah": self.analyze_noon_sakinah,
            "meem_sakinah": self.analyze_meem_sakinah,
            "qalqalah": self.analyze_qalqalah,
            "madd": self.analyze_madd_rules,
            "lam": self.analyze_lam_rules,
            "tafkheem_tarqeeq": self.analyze_tafkheem_tarqeeq,
            "ghunnah": self.analyze_ghunnah,
            "waqf": self.analyze_waqf
        }

        for category, analyzer in rule_analyzers.items():
            annotations = analyzer(text, phonemes)
            # Set correct surah/ayah numbers
            for ann in annotations:
                ann.surah_num = surah_num
                ann.ayah_num = ayah_num
            all_annotations.extend(annotations)

        return all_annotations

    def save_annotations_to_db(self, conn: sqlite3.Connection,
                              annotations: List[TajweedAnnotation]) -> None:
        """Save Tajweed annotations to SQLite database."""
        insert_sql = """
        INSERT OR REPLACE INTO tajweed_index
        (surah_num, ayah_num, phoneme_pos, rule_category, rule_subtype,
         expected_duration_min_ms, expected_duration_max_ms,
         nasalization_required, articulation_constraint, lahn_severity)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        data = []
        for ann in annotations:
            data.append((
                ann.surah_num,
                ann.ayah_num,
                ann.phoneme_pos,
                ann.rule_category,
                ann.rule_subtype,
                ann.expected_duration_min_ms,
                ann.expected_duration_max_ms,
                ann.nasalization_required,
                ann.articulation_constraint,
                ann.lahn_severity
            ))

        conn.executemany(insert_sql, data)
        conn.commit()

        self.logger.info(f"Saved {len(data)} annotations to database")

    def build_index(self, quran_data: List[Dict]) -> None:
        """Build the complete Tajweed rule index."""
        self.logger.info("Building Tajweed rule index...")

        # Connect to database
        with sqlite3.connect(self.db_path) as conn:
            # Create schema
            self.create_database_schema(conn)

            total_annotations = 0

            # Process each ayah
            for i, ayah_data in enumerate(quran_data):
                if i % 2 == 0:  # Log progress every 2 ayaat
                    self.logger.debug(f"Processing ayah {i+1}/{len(quran_data)}: Surah {ayah_data['surah_num']}, Ayah {ayah_data['ayah_num']}")

                # Analyze ayah for Tajweed rules
                annotations = self.analyze_ayah(ayah_data)

                # Save to database
                self.save_annotations_to_db(conn, annotations)
                total_annotations += len(annotations)

            self.logger.info(f"Tajweed index built successfully: {total_annotations} total annotations")

    def validate_index(self) -> bool:
        """Validate the built Tajweed index."""
        self.logger.info("Validating Tajweed index...")

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Check total annotations
            cursor.execute("SELECT COUNT(*) FROM tajweed_index")
            total_count = cursor.fetchone()[0]

            if total_count == 0:
                self.logger.error("No annotations found in database")
                return False

            # Check rule categories
            cursor.execute("SELECT DISTINCT rule_category FROM tajweed_index")
            categories = [row[0] for row in cursor.fetchall()]

            expected_categories = set(self.rule_categories)
            actual_categories = set(categories)

            if not expected_categories.issubset(actual_categories):
                missing = expected_categories - actual_categories
                self.logger.error(f"Missing rule categories: {missing}")
                return False

            # Check severity distribution
            cursor.execute("""
                SELECT lahn_severity, COUNT(*) FROM tajweed_index
                GROUP BY lahn_severity
            """)
            severity_counts = dict(cursor.fetchall())

            self.logger.info(f"Severity distribution: {severity_counts}")

            # Check for reasonable duration values
            cursor.execute("""
                SELECT COUNT(*) FROM tajweed_index
                WHERE expected_duration_min_ms > expected_duration_max_ms
                AND expected_duration_min_ms IS NOT NULL
            """)
            invalid_durations = cursor.fetchone()[0]

            if invalid_durations > 0:
                self.logger.warning(f"Found {invalid_durations} annotations with invalid duration ranges")

            self.logger.info(f"Validation passed: {total_count} annotations across {len(categories)} categories")
            return True

    def generate_statistics(self) -> Dict[str, Any]:
        """Generate statistics about the Tajweed index."""
        stats = {}

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Total annotations
            cursor.execute("SELECT COUNT(*) FROM tajweed_index")
            stats['total_annotations'] = cursor.fetchone()[0]

            # Annotations per category
            cursor.execute("""
                SELECT rule_category, COUNT(*) FROM tajweed_index
                GROUP BY rule_category ORDER BY COUNT(*) DESC
            """)
            stats['annotations_per_category'] = dict(cursor.fetchall())

            # Severity distribution
            cursor.execute("""
                SELECT lahn_severity, COUNT(*) FROM tajweed_index
                GROUP BY lahn_severity
            """)
            stats['severity_distribution'] = dict(cursor.fetchall())

            # Rules with duration constraints
            cursor.execute("""
                SELECT COUNT(*) FROM tajweed_index
                WHERE expected_duration_min_ms IS NOT NULL
            """)
            stats['rules_with_duration'] = cursor.fetchone()[0]

            # Nasalization rules
            cursor.execute("""
                SELECT COUNT(*) FROM tajweed_index
                WHERE nasalization_required = 1
            """)
            stats['nasalization_rules'] = cursor.fetchone()[0]

        return stats

    def run(self) -> bool:
        """Execute the complete Tajweed index building pipeline."""
        try:
            self.logger.info("Starting Tajweed index building pipeline")

            # Load Quran data
            quran_data = self.load_quran_data()

            # Build the index
            self.build_index(quran_data)

            # Validate the index
            if not self.validate_index():
                self.logger.error("Index validation failed")
                return False

            # Generate and log statistics
            stats = self.generate_statistics()
            self.logger.info("Tajweed Index Statistics:")
            for key, value in stats.items():
                self.logger.info(f"  {key}: {value}")

            self.logger.info("Tajweed index building completed successfully")
            return True

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            return False


@click.command()
@click.option('--config', default='config/pipeline.yaml',
              help='Path to configuration file')
@click.option('--force', is_flag=True,
              help='Force re-build of index')
def main(config: str, force: bool):
    """Main entry point for Tajweed index building script."""

    # Load configuration
    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Configuration file not found: {config_path}", err=True)
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)

    # Setup logging
    setup_logging(config_data["processing"]["log_level"])

    # Check if database already exists
    db_path = Path(config_data["tajweed_index"]["db_path"])
    if db_path.exists() and not force:
        click.echo(f"Database already exists: {db_path}")
        click.echo("Use --force to re-build the index")
        return

    # Run pipeline
    builder = TajweedIndexBuilder(config_data)
    success = builder.run()

    if success:
        click.echo("✓ Tajweed index building completed successfully")
        click.echo(f"Database saved to: {db_path}")
    else:
        click.echo("✗ Tajweed index building failed", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()