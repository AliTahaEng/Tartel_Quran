"""
Tartel Quran FastAPI Backend

Real-time REST and WebSocket API for Tajweed analysis and corrective feedback.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pathlib import Path
from typing import Optional
import asyncio
import numpy as np
from datetime import datetime

from tartel.engine import TartelInferenceEngine, InferenceConfig, InferenceResult
from .models import AnalysisRequest, AnalysisResponse, AudioStreamMessage, StreamingResult
from .database import Database
from .websocket_manager import ConnectionManager

logger = logging.getLogger(__name__)

# Global inference engine and database
inference_engine: Optional[TartelInferenceEngine] = None
database: Optional[Database] = None
connection_manager = ConnectionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle - startup and shutdown.
    """
    # Startup
    logger.info("Starting Tartel API server...")
    global inference_engine, database

    try:
        # Initialize database
        database = Database()
        await database.initialize()
        logger.info("Database initialized")

        # Initialize inference engine
        model_path = Path(__file__).parent.parent.parent.parent / "models" / "tartel_model.pt"
        if not model_path.exists():
            logger.warning(f"Model not found at {model_path}, using development mode")
            model_path = "mock_model.pt"

        config = InferenceConfig(
            model_path=str(model_path),
            enable_streaming=True,
            enable_vad=True
        )
        inference_engine = TartelInferenceEngine(config)
        logger.info("Inference engine initialized")

    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down Tartel API server...")
    try:
        if inference_engine:
            inference_engine.stop_processing()
        if database:
            await database.close()
        logger.info("Services shut down successfully")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Tartel Quran API",
        description="Real-time Tajweed analysis and corrective feedback system",
        version="1.0.0",
        lifespan=lifespan
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Health check endpoint
    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        if not inference_engine or not database:
            raise HTTPException(status_code=503, detail="Services not initialized")

        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "engine_status": inference_engine.get_status(),
            "database_connected": True
        }

    # Status endpoint
    @app.get("/api/v1/status")
    async def get_status():
        """Get detailed system status."""
        if not inference_engine:
            raise HTTPException(status_code=503, detail="Inference engine not initialized")

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "inference_engine": inference_engine.get_status(),
            "active_connections": connection_manager.get_active_connections()
        }

    # Analyze audio file endpoint
    @app.post("/api/v1/analyze", response_model=AnalysisResponse)
    async def analyze_audio(
        file: UploadFile = File(...),
        user_id: Optional[str] = Form(None),
        session_id: Optional[str] = Form(None)
    ):
        """
        Analyze uploaded audio file for Tajweed rules.
        
        Args:
            file: Audio file in WAV or MP3 format
            user_id: Optional user identifier
            session_id: Optional session identifier
            
        Returns:
            AnalysisResponse with detailed Tajweed analysis
        """
        if not inference_engine or not database:
            raise HTTPException(status_code=503, detail="Services not available")

        try:
            # Read uploaded file
            contents = await file.read()
            
            # Convert to numpy array
            import io
            import soundfile as sf
            
            audio, sr = sf.read(io.BytesIO(contents))
            if sr != 16000:
                # Resample to 16kHz
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

            audio = np.array(audio, dtype=np.float32)

            # Preprocess and analyze
            processed_audio = inference_engine.audio_preprocessor.preprocess(audio)

            # Run inference
            result = inference_engine.process_audio_chunk(processed_audio)

            if not result:
                raise ValueError("Inference failed")

            # Storage result in database
            analysis_data = {
                "user_id": user_id,
                "session_id": session_id,
                "filename": file.filename,
                "duration_seconds": len(audio) / 16000,
                "phonemes": result.phonemes,
                "sifat_predictions": result.sifat_predictions,
                "errors": result.errors,
                "confidence_score": result.confidence_score
            }

            analysis_id = await database.save_analysis(analysis_data)

            # Prepare response
            response = AnalysisResponse(
                analysis_id=analysis_id,
                filename=file.filename,
                duration_seconds=float(len(audio) / 16000),
                phonemes=result.phonemes,
                sifat_predictions=result.sifat_predictions,
                errors=result.errors,
                word_timestamps=result.word_timestamps,
                confidence_score=result.confidence_score,
                processing_time_ms=result.processing_time_ms,
                timestamp=datetime.utcnow()
            )

            logger.info(f"Analysis completed: {analysis_id}")
            return response

        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            raise HTTPException(status_code=400, detail=str(e))

    # WebSocket endpoint for real-time streaming
    @app.websocket("/ws/stream")
    async def websocket_stream_endpoint(websocket: WebSocket):
        """
        WebSocket endpoint for real-time audio streaming and analysis.
        
        Expected message format:
        {
            "type": "audio_chunk",
            "data": base64_encoded_audio,
            "user_id": "optional_user_id",
            "session_id": "optional_session_id"
        }
        """
        if not inference_engine or not database:
            await websocket.close(code=1011, reason="Services not available")
            return

        client_id = await connection_manager.connect(websocket)
        logger.info(f"Client {client_id} connected to streaming endpoint")

        try:
            session_id = None
            user_id = None
            audio_buffer = []

            while True:
                # Receive message from client
                data = await websocket.receive_json()

                if data.get("type") == "audio_chunk":
                    try:
                        # Decode audio data
                        import base64
                        audio_bytes = base64.b64decode(data.get("data", ""))
                        audio_chunk = np.frombuffer(audio_bytes, dtype=np.float32)

                        # Store session info
                        if not session_id:
                            session_id = data.get("session_id")
                            user_id = data.get("user_id")

                        # Add to buffer
                        audio_buffer.append(audio_chunk)

                        # Process when buffer reaches threshold (80ms at 16kHz = 1280 samples)
                        total_samples = sum(len(chunk) for chunk in audio_buffer)
                        if total_samples >= 1280:
                            # Concatenate and process
                            combined = np.concatenate(audio_buffer)
                            audio_buffer = [combined[1280:]] if len(combined) > 1280 else []

                            # Run inference
                            result = inference_engine.process_audio_chunk(combined[:1280])

                            if result:
                                # Send result to client
                                response = StreamingResult(
                                    timestamp=datetime.utcnow(),
                                    phonemes=result.phonemes,
                                    sifat_predictions=result.sifat_predictions,
                                    errors=result.errors,
                                    confidence_score=result.confidence_score
                                )

                                await connection_manager.send_personal(client_id, {
                                    "type": "analysis_result",
                                    "data": response.model_dump()
                                })

                                # Log to database
                                await database.save_streaming_chunk({
                                    "session_id": session_id,
                                    "user_id": user_id,
                                    "chunk_index": len(audio_buffer),
                                    "result": result.model_dump() if hasattr(result, 'model_dump') else result.__dict__
                                })

                    except Exception as e:
                        logger.error(f"Error processing audio chunk: {e}")
                        await connection_manager.send_personal(client_id, {
                            "type": "error",
                            "message": str(e)
                        })

                elif data.get("type") == "end_stream":
                    logger.info(f"Client {client_id} ended stream: {session_id}")
                    await connection_manager.send_personal(client_id, {
                        "type": "stream_ended",
                        "session_id": session_id
                    })
                    break

                elif data.get("type") == "ping":
                    await connection_manager.send_personal(client_id, {
                        "type": "pong",
                        "timestamp": datetime.utcnow().isoformat()
                    })

        except WebSocketDisconnect:
            connection_manager.disconnect(client_id)
            logger.info(f"Client {client_id} disconnected")

        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            connection_manager.disconnect(client_id)

    # History endpoint
    @app.get("/api/v1/history/{user_id}")
    async def get_user_history(user_id: str, limit: int = 50):
        """Get analysis history for a user."""
        if not database:
            raise HTTPException(status_code=503, detail="Database not available")

        try:
            history = await database.get_user_analyses(user_id, limit)
            return {
                "user_id": user_id,
                "total_analyses": len(history),
                "analyses": history
            }
        except Exception as e:
            logger.error(f"Failed to retrieve history: {e}")
            raise HTTPException(status_code=500, detail="Failed to retrieve history")

    # Statistics endpoint
    @app.get("/api/v1/statistics/{user_id}")
    async def get_user_statistics(user_id: str):
        """Get aggregated statistics for a user."""
        if not database:
            raise HTTPException(status_code=503, detail="Database not available")

        try:
            stats = await database.get_user_statistics(user_id)
            return {
                "user_id": user_id,
                "statistics": stats
            }
        except Exception as e:
            logger.error(f"Failed to compute statistics: {e}")
            raise HTTPException(status_code=500, detail="Failed to compute statistics")

    return app


def main():
    """Run the FastAPI application."""
    app = create_app()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger.info("Starting Tartel Quran API server")

    # Run with uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        reload=False  # Set to True for development
    )


if __name__ == "__main__":
    main()
