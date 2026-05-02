#!/usr/bin/env python
"""
Example client for Tartel Quran API demonstrating REST and WebSocket usage.
"""

import asyncio
import httpx
import websockets
import json
import base64
import numpy as np
from pathlib import Path
from typing import Optional


class TartelAPIClient:
    """Client for interacting with Tartel Quran API."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize API client.
        
        Args:
            base_url: Base URL of the API server
        """
        self.base_url = base_url
        self.ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://")

    async def health_check(self) -> dict:
        """Check API health status."""
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/health")
            return response.json()

    async def get_status(self) -> dict:
        """Get detailed API status."""
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/api/v1/status")
            return response.json()

    async def analyze_file(
        self,
        file_path: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> dict:
        """
        Analyze an audio file.
        
        Args:
            file_path: Path to audio file
            user_id: Optional user identifier
            session_id: Optional session identifier
            
        Returns:
            Analysis result dictionary
        """
        with open(file_path, "rb") as f:
            files = {"file": (Path(file_path).name, f, "audio/wav")}
            data = {}
            if user_id:
                data["user_id"] = user_id
            if session_id:
                data["session_id"] = session_id

            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.base_url}/api/v1/analyze",
                    files=files,
                    data=data
                )
                return response.json()

    async def get_user_history(self, user_id: str, limit: int = 50) -> dict:
        """
        Get analysis history for a user.
        
        Args:
            user_id: User identifier
            limit: Maximum records to retrieve
            
        Returns:
            User history dictionary
        """
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/api/v1/history/{user_id}",
                params={"limit": limit}
            )
            return response.json()

    async def get_user_statistics(self, user_id: str) -> dict:
        """
        Get aggregated statistics for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            User statistics dictionary
        """
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/api/v1/statistics/{user_id}"
            )
            return response.json()

    async def stream_audio(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None
    ):
        """
        Stream audio to API for real-time analysis.
        
        Args:
            audio_data: Audio samples as numpy array
            sample_rate: Audio sample rate
            user_id: Optional user identifier
            session_id: Optional session identifier
            
        Yields:
            Analysis results as they arrive
        """
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import librosa
            audio_data = librosa.resample(
                audio_data,
                orig_sr=sample_rate,
                target_sr=16000
            )

        # Convert to 16-bit PCM
        audio_data = np.array(audio_data * 32767, dtype=np.int16)
        
        # Connect to WebSocket
        async with websockets.connect(f"{self.ws_url}/ws/stream") as websocket:
            # Send chunks (80ms at 16kHz = 1280 samples)
            chunk_size = 1280
            
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i+chunk_size]
                
                # Encode to base64
                chunk_bytes = chunk.tobytes()
                chunk_b64 = base64.b64encode(chunk_bytes).decode()
                
                # Send message
                message = {
                    "type": "audio_chunk",
                    "data": chunk_b64,
                    "user_id": user_id,
                    "session_id": session_id
                }
                
                await websocket.send(json.dumps(message))
                
                # Receive responses
                try:
                    response = await asyncio.wait_for(
                        websocket.recv(),
                        timeout=2.0
                    )
                    result = json.loads(response)
                    yield result
                except asyncio.TimeoutError:
                    continue

            # End stream
            await websocket.send(json.dumps({"type": "end_stream"}))
            
            # Get final response
            try:
                final = await asyncio.wait_for(
                    websocket.recv(),
                    timeout=1.0
                )
                yield json.loads(final)
            except asyncio.TimeoutError:
                pass


async def example_rest_usage():
    """Example: Using REST endpoints."""
    print("=" * 60)
    print("REST API Usage Examples")
    print("=" * 60)

    client = TartelAPIClient()

    try:
        # Check health
        print("\n1. Checking API health...")
        health = await client.health_check()
        print(f"   Status: {health.get('status')}")

        # Get status
        print("\n2. Getting API status...")
        status = await client.get_status()
        print(f"   Active connections: {status.get('active_connections')}")

        # Get user history (if data exists)
        print("\n3. Getting user history...")
        try:
            history = await client.get_user_history("example_user")
            print(f"   Found {history.get('total_analyses', 0)} analyses")
        except Exception as e:
            print(f"   No history found: {e}")

        # Get statistics
        print("\n4. Getting user statistics...")
        try:
            stats = await client.get_user_statistics("example_user")
            print(f"   Statistics: {stats}")
        except Exception as e:
            print(f"   No statistics available: {e}")

    except Exception as e:
        print(f"Error: {e}")

        print(f"\nNote: Ensure the API server is running:")
        print(f"  python run_api.py")


async def example_streaming_usage():
    """Example: Using WebSocket streaming."""
    print("\n" + "=" * 60)
    print("WebSocket Streaming Usage Example")
    print("=" * 60)

    client = TartelAPIClient()

    try:
        # Create mock audio data (10 seconds at 16kHz)
        print("\n1. Creating mock audio data...")
        duration_seconds = 10
        sample_rate = 16000
        audio_data = np.random.randn(sample_rate * duration_seconds).astype(np.float32)
        print(f"   Created {duration_seconds}s of audio at {sample_rate}Hz")

        # Stream audio
        print("\n2. Streaming audio to API...")
        chunk_count = 0
        result_count = 0

        async for result in client.stream_audio(
            audio_data,
            sample_rate=sample_rate,
            user_id="streaming_user",
            session_id="session_123"
        ):
            result_count += 1
            msg_type = result.get("type")
            
            if msg_type == "analysis_result":
                data = result.get("data", {})
                print(f"   Result {result_count}: {len(data.get('phonemes', []))} phonemes detected")
            elif msg_type == "stream_ended":
                print(f"   Stream ended: {result.get('session_id')}")
            elif msg_type == "error":
                print(f"   Error: {result.get('message')}")

        print(f"\n   Processed {result_count} results from streaming")

    except Exception as e:
        print(f"Error: {e}")
        print(f"\nNote: Ensure the API server is running:")
        print(f"  python run_api.py")


async def main():
    """Run examples."""
    print("\n🎯 Tartel Quran API Client Examples\n")

    # Run examples
    await example_rest_usage()
    await example_streaming_usage()

    print("\n" + "=" * 60)
    print("✅ Examples complete!")
    print("=" * 60)
    print("\nFor more information, see API documentation:")
    print("  - Interactive: http://localhost:8000/docs")
    print("  - ReDoc: http://localhost:8000/redoc")
    print("  - Markdown: docs/sp4_backend_api.md")


if __name__ == "__main__":
    asyncio.run(main())
