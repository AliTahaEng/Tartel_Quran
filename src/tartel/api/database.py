"""
Database module for storing analysis results and user data.
"""

import logging
import sqlite3
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class Database:
    """SQLite database handler for Tartel analysis results."""

    def __init__(self, db_path: str = None):
        """
        Initialize database.
        
        Args:
            db_path: Path to SQLite database file
        """
        if db_path is None:
            db_path = Path(__file__).parent.parent.parent.parent / "data" / "tartel.db"

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=5)
        self.connection = None

    async def initialize(self):
        """Initialize database tables."""
        def _init():
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # Users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Analyses table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    session_id TEXT,
                    filename TEXT,
                    duration_seconds REAL,
                    phonemes TEXT,
                    sifat_predictions TEXT,
                    errors TEXT,
                    confidence_score REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
            """)

            # Streaming chunks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS streaming_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    user_id TEXT,
                    chunk_index INTEGER,
                    result TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
            """)

            # Error statistics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS error_statistics (
                    stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    error_type TEXT,
                    error_count INTEGER,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    UNIQUE(user_id, error_type)
                )
            """)

            # Create indexes for performance
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_id ON analyses(user_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_session_id ON streaming_chunks(session_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_created_at ON analyses(created_at)
            """)

            conn.commit()
            conn.close()

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, _init)
        logger.info(f"Database initialized at {self.db_path}")

    def _get_connection(self):
        """Get database connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    async def save_analysis(self, data: Dict[str, Any]) -> str:
        """
        Save analysis result to database.
        
        Args:
            data: Analysis data dictionary
            
        Returns:
            Analysis ID
        """
        import uuid
        analysis_id = str(uuid.uuid4())

        def _save():
            conn = self._get_connection()
            cursor = conn.cursor()

            # Ensure user exists
            user_id = data.get("user_id")
            if user_id:
                cursor.execute(
                    "INSERT OR IGNORE INTO users (user_id) VALUES (?)",
                    (user_id,)
                )

            # Save analysis
            cursor.execute("""
                INSERT INTO analyses (
                    analysis_id, user_id, session_id, filename,
                    duration_seconds, phonemes, sifat_predictions, errors, confidence_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                analysis_id,
                user_id,
                data.get("session_id"),
                data.get("filename"),
                data.get("duration_seconds"),
                json.dumps(data.get("phonemes", [])),
                json.dumps(data.get("sifat_predictions", {})),
                json.dumps(data.get("errors", [])),
                data.get("confidence_score", 0.0)
            ))

            # Update error statistics
            for error in data.get("errors", []):
                error_type = error.get("error_type", "unknown")
                cursor.execute("""
                    INSERT INTO error_statistics (user_id, error_type, error_count)
                    VALUES (?, ?, 1)
                    ON CONFLICT(user_id, error_type) DO UPDATE SET
                    error_count = error_count + 1,
                    last_updated = CURRENT_TIMESTAMP
                """, (user_id, error_type))

            conn.commit()
            conn.close()

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, _save)
        return analysis_id

    async def save_streaming_chunk(self, data: Dict[str, Any]):
        """
        Save streaming chunk result.
        
        Args:
            data: Streaming chunk data
        """
        def _save():
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO streaming_chunks (session_id, user_id, chunk_index, result)
                VALUES (?, ?, ?, ?)
            """, (
                data.get("session_id"),
                data.get("user_id"),
                data.get("chunk_index", 0),
                json.dumps(data.get("result", {}))
            ))

            conn.commit()
            conn.close()

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, _save)

    async def get_user_analyses(self, user_id: str, limit: int = 50) -> List[Dict]:
        """
        Get analysis history for a user.
        
        Args:
            user_id: User identifier
            limit: Maximum number of records
            
        Returns:
            List of analysis records
        """
        def _get():
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                SELECT analysis_id, filename, duration_seconds, confidence_score,
                       created_at
                FROM analyses
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, (user_id, limit))

            rows = cursor.fetchall()
            conn.close()

            return [dict(row) for row in rows]

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _get)

    async def get_user_statistics(self, user_id: str) -> Dict[str, Any]:
        """
        Get aggregated statistics for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            Statistics dictionary
        """
        def _get_stats():
            conn = self._get_connection()
            cursor = conn.cursor()

            # Total analyses
            cursor.execute(
                "SELECT COUNT(*) as count FROM analyses WHERE user_id = ?",
                (user_id,)
            )
            total_analyses = cursor.fetchone()["count"]

            # Total duration
            cursor.execute(
                "SELECT SUM(duration_seconds) as total FROM analyses WHERE user_id = ?",
                (user_id,)
            )
            total_duration = cursor.fetchone()["total"] or 0.0

            # Average confidence
            cursor.execute(
                "SELECT AVG(confidence_score) as avg FROM analyses WHERE user_id = ?",
                (user_id,)
            )
            avg_confidence = cursor.fetchone()["avg"] or 0.0

            # Most common errors
            cursor.execute("""
                SELECT error_type, error_count FROM error_statistics
                WHERE user_id = ?
                ORDER BY error_count DESC
                LIMIT 10
            """, (user_id,))

            errors = {row["error_type"]: row["error_count"] for row in cursor.fetchall()}

            conn.close()

            return {
                "total_analyses": total_analyses,
                "total_duration_hours": total_duration / 3600,
                "average_confidence": float(avg_confidence),
                "most_common_errors": errors
            }

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, _get_stats)

    async def close(self):
        """Close database connection."""
        self.executor.shutdown(wait=True)
        logger.info("Database connection closed")
