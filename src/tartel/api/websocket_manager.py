"""
WebSocket connection manager for handling multiple client connections.
"""

import logging
from typing import Dict, List
from fastapi import WebSocket
import uuid

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manage WebSocket connections for real-time streaming."""

    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket) -> str:
        """
        Accept a WebSocket connection and return client ID.
        
        Args:
            websocket: WebSocket connection
            
        Returns:
            Client ID for this connection
        """
        await websocket.accept()
        client_id = str(uuid.uuid4())
        self.active_connections[client_id] = websocket
        logger.info(f"Client {client_id} connected. Active connections: {len(self.active_connections)}")
        return client_id

    def disconnect(self, client_id: str):
        """
        Remove a client connection.
        
        Args:
            client_id: ID of client to disconnect
        """
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info(f"Client {client_id} disconnected. Active connections: {len(self.active_connections)}")

    async def send_personal(self, client_id: str, data: dict):
        """
        Send a message to a specific client.
        
        Args:
            client_id: ID of client to send to
            data: Data to send (will be JSON-encoded)
        """
        if client_id in self.active_connections:
            try:
                await self.active_connections[client_id].send_json(data)
            except Exception as e:
                logger.error(f"Error sending message to {client_id}: {e}")
                self.disconnect(client_id)

    async def broadcast(self, data: dict):
        """
        Send a message to all connected clients.
        
        Args:
            data: Data to send (will be JSON-encoded)
        """
        disconnected_clients = []
        for client_id, connection in self.active_connections.items():
            try:
                await connection.send_json(data)
            except Exception as e:
                logger.error(f"Error broadcasting to {client_id}: {e}")
                disconnected_clients.append(client_id)

        # Clean up disconnected clients
        for client_id in disconnected_clients:
            self.disconnect(client_id)

    async def broadcast_to_group(self, group_id: str, data: dict, exclude_client: str = None):
        """
        Send a message to all clients in a session group.
        
        Args:
            group_id: Session or group identifier
            data: Data to send
            exclude_client: Optional client ID to exclude
        """
        # In a more complete implementation, you'd maintain groups
        # For now, just broadcast to all
        await self.broadcast(data)

    def get_active_connections(self) -> int:
        """
        Get the number of active connections.
        
        Returns:
            Number of active connections
        """
        return len(self.active_connections)

    def get_client_ids(self) -> List[str]:
        """
        Get list of all active client IDs.
        
        Returns:
            List of client IDs
        """
        return list(self.active_connections.keys())
