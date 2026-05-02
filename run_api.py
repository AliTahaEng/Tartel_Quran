#!/usr/bin/env python
"""
Run the Tartel Quran FastAPI server.

Usage:
    python run_api.py              # Run on default host:port (0.0.0.0:8000)
    python run_api.py --host localhost --port 8080
    python run_api.py --reload     # Run with auto-reload for development
"""

import sys
import argparse
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from tartel.api import create_app
import uvicorn


def main():
    """Run the API server."""
    parser = argparse.ArgumentParser(
        description="Run Tartel Quran API server"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to (default: 8000)"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("🚀 Starting Tartel Quran API Server")
    print("=" * 60)
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Reload: {args.reload}")
    print(f"Workers: {args.workers}")
    print("=" * 60)
    print("\n📚 API Documentation:")
    print(f"  - Swagger UI: http://{args.host}:{args.port}/docs")
    print(f"  - ReDoc: http://{args.host}:{args.port}/redoc")
    print("\n🔌 WebSocket Endpoint:")
    print(f"  - ws://{args.host}:{args.port}/ws/stream")
    print("\n💡 Example REST Endpoints:")
    print(f"  - Health: http://{args.host}:{args.port}/health")
    print(f"  - Status: http://{args.host}:{args.port}/api/v1/status")
    print(f"  - Analyze: POST http://{args.host}:{args.port}/api/v1/analyze")
    print("\n" + "=" * 60 + "\n")

    # Create and run app
    app = create_app()

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
        log_level="info"
    )


if __name__ == "__main__":
    main()
