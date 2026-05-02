"""
Tartel Quran API Module

FastAPI backend for real-time Tajweed analysis and corrective feedback.
"""

from .app import create_app, TartelInferenceEngine, InferenceConfig
from .models import (
    AnalysisRequest,
    AnalysisResponse,
    AudioStreamMessage,
    StreamingResult,
    UserAnalysis,
    UserHistory,
    UserStatistics,
    HealthStatus,
    SystemStatus
)
from .websocket_manager import ConnectionManager
from .database import Database

__all__ = [
    "create_app",
    "TartelInferenceEngine",
    "InferenceConfig",
    "AnalysisRequest",
    "AnalysisResponse",
    "AudioStreamMessage",
    "StreamingResult",
    "UserAnalysis",
    "UserHistory",
    "UserStatistics",
    "HealthStatus",
    "SystemStatus",
    "ConnectionManager",
    "Database"
]
