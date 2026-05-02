"""
Tartel Quran - AI-Powered Tajweed Teaching System

A real-time AI system that replicates the corrective function of a human Qari
during Talaqqi sessions, providing feedback across three layers:
1. Word accuracy (right words, right order)
2. Makhaarij (correct articulation points for 29 Arabic consonants)
3. Tajweed rules (Madd timing, Ghunnah nasalization, etc.)

This package contains the core components for data processing, model training,
inference, and web application serving.
"""

__version__ = "0.1.0"
__author__ = "Tartel Quran Team"
__description__ = "AI-powered Tajweed teaching system"

# Import main components for easy access
from . import phonemizer
from . import tajweed
from . import data
from . import fst

__all__ = [
    "phonemizer",
    "tajweed",
    "data",
    "fst",
    "__version__",
    "__author__",
    "__description__",
]