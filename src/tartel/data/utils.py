"""
Tartel Quran - Data Processing Utilities

Common utilities and helper functions used across data processing scripts.
Provides logging setup, path validation, and shared functionality.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration for data processing scripts."""

    # Convert string log level to logging constant
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    # Configure logging
    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('logs/pipeline.log', encoding='utf-8')
        ]
    )

    # Suppress noisy loggers
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)


def validate_output_dir(output_path: Path) -> None:
    """Ensure output directory exists, create if necessary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file with validation."""
    import yaml

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config


def save_json(data: Any, output_path: Path, indent: int = 2) -> None:
    """Save data to JSON file with proper encoding."""
    import json

    validate_output_dir(output_path)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(input_path: Path) -> Any:
    """Load data from JSON file."""
    import json

    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def calculate_file_hash(file_path: Path, algorithm: str = 'sha256') -> str:
    """Calculate hash of file for integrity checking."""
    import hashlib

    hash_func = getattr(hashlib, algorithm)()

    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)

    return hash_func.hexdigest()


def download_file(url: str, output_path: Path,
                 chunk_size: int = 8192,
                 timeout: int = 30) -> None:
    """Download file from URL with progress tracking."""
    import requests
    from tqdm import tqdm

    validate_output_dir(output_path)

    response = requests.get(url, stream=True, timeout=timeout)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))

    with open(output_path, 'wb') as f, tqdm(
        desc=output_path.name,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))


def get_quran_metadata() -> Dict[str, Any]:
    """Get Quran structural metadata."""
    return {
        "total_surahs": 114,
        "total_ayaat": 6236,
        "surah_names": {
            1: "Al-Fatihah", 2: "Al-Baqarah", 114: "An-Nas"
        },
        "makki_surahs": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                        29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
                        42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
                        55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
                        68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80,
                        81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93,
                        94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105,
                        106, 107, 108, 109, 110, 111, 112, 113, 114],
        "madani_surahs": []  # All others are Madani
    }


def validate_quran_reference(surah_num: int, ayah_num: int) -> bool:
    """Validate that surah and ayah numbers are within valid ranges."""
    if not (1 <= surah_num <= 114):
        return False

    # Basic ayah count validation for known surahs
    max_ayaat = {
        1: 7, 2: 286, 3: 200, 4: 176, 5: 120, 6: 165, 7: 206, 8: 75,
        9: 129, 10: 109, 11: 123, 12: 111, 13: 43, 14: 52, 15: 99,
        16: 128, 17: 111, 18: 110, 19: 98, 20: 135, 21: 112, 22: 78,
        23: 118, 24: 64, 25: 77, 26: 227, 27: 93, 28: 88, 29: 69,
        30: 60, 31: 34, 32: 30, 33: 73, 34: 54, 35: 45, 36: 83,
        37: 182, 38: 88, 39: 75, 40: 85, 41: 54, 42: 53, 43: 89,
        44: 59, 45: 37, 46: 35, 47: 38, 48: 29, 49: 18, 50: 41,
        51: 30, 52: 49, 53: 62, 54: 55, 55: 78, 56: 96, 57: 29,
        58: 22, 59: 24, 60: 13, 61: 14, 62: 11, 63: 11, 64: 18,
        65: 12, 66: 12, 67: 30, 68: 52, 69: 52, 70: 44, 71: 28,
        72: 28, 73: 20, 74: 56, 75: 40, 76: 31, 77: 50, 78: 40,
        79: 46, 80: 42, 81: 29, 82: 19, 83: 36, 84: 25, 85: 22,
        86: 17, 87: 19, 88: 26, 89: 30, 90: 20, 91: 15, 92: 21,
        93: 11, 94: 8, 95: 8, 96: 19, 97: 5, 98: 8, 99: 8,
        100: 11, 101: 11, 102: 8, 103: 3, 104: 9, 105: 5,
        106: 4, 107: 7, 108: 3, 109: 6, 110: 3, 111: 5,
        112: 4, 113: 5, 114: 6
    }

    return ayah_num <= max_ayaat.get(surah_num, 300)  # Conservative upper bound