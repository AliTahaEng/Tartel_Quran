"""
Pydantic models for API request/response handling.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime


class AnalysisRequest(BaseModel):
    """Request model for audio analysis."""
    filename: str = Field(..., description="Name of the audio file")
    user_id: Optional[str] = Field(None, description="User identifier")
    session_id: Optional[str] = Field(None, description="Session identifier")


class ErrorDetail(BaseModel):
    """Detail about a detected error."""
    word: str = Field(..., description="Word containing the error")
    error_type: str = Field(..., description="Type of Tajweed error")
    position: float = Field(..., description="Position in audio (seconds)")
    severity: str = Field(..., description="Severity level: low, medium, high")
    suggestion: str = Field(..., description="Corrective feedback")
    confidence: float = Field(..., description="Confidence in error detection")


class AnalysisResponse(BaseModel):
    """Response model for audio analysis."""
    analysis_id: str = Field(..., description="Unique analysis identifier")
    filename: str = Field(..., description="Name of analyzed file")
    duration_seconds: float = Field(..., description="Audio duration in seconds")
    phonemes: List[str] = Field(..., description="Detected phonemes")
    sifat_predictions: Dict[str, List[float]] = Field(
        ..., description="Sifat (characteristics) predictions for each dimension"
    )
    errors: List[Dict[str, Any]] = Field(
        ..., description="Detected Tajweed errors"
    )
    word_timestamps: List[Tuple[float, float, str]] = Field(
        ..., description="Word boundaries with timestamps"
    )
    confidence_score: float = Field(..., description="Overall analysis confidence")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    timestamp: datetime = Field(..., description="Analysis timestamp")


class StreamingResult(BaseModel):
    """Real-time streaming analysis result."""
    timestamp: datetime = Field(..., description="Result timestamp")
    phonemes: List[str] = Field(..., description="Detected phonemes in chunk")
    sifat_predictions: Dict[str, List[float]] = Field(
        ..., description="Sifat predictions"
    )
    errors: List[Dict[str, Any]] = Field(..., description="Errors in chunk")
    confidence_score: float = Field(..., description="Chunk confidence score")


class AudioStreamMessage(BaseModel):
    """Message format for WebSocket audio streaming."""
    type: str = Field(..., description="Message type: audio_chunk, end_stream, ping")
    data: Optional[str] = Field(None, description="Base64-encoded audio data")
    user_id: Optional[str] = Field(None, description="User identifier")
    session_id: Optional[str] = Field(None, description="Session identifier")
    timestamp: Optional[datetime] = Field(None, description="Message timestamp")


class UserAnalysis(BaseModel):
    """Single user analysis record."""
    analysis_id: str
    filename: str
    duration_seconds: float
    timestamp: datetime
    confidence_score: float
    total_errors: int


class UserHistory(BaseModel):
    """User analysis history."""
    user_id: str
    total_analyses: int
    analyses: List[UserAnalysis]


class UserStatistics(BaseModel):
    """Aggregated user statistics."""
    total_analyses: int
    total_duration_hours: float
    average_confidence: float
    most_common_errors: Dict[str, int]
    improvement_trend: Optional[List[float]] = None


class HealthStatus(BaseModel):
    """System health status."""
    status: str = Field(..., description="Health status: healthy, degraded, unhealthy")
    timestamp: datetime
    engine_status: Dict[str, Any]
    database_connected: bool


class SystemStatus(BaseModel):
    """Detailed system status."""
    timestamp: datetime
    inference_engine: Dict[str, Any]
    active_connections: int
