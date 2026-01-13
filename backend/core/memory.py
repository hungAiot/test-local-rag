"""Redis-backed chat history management with lazy connection."""
import json
from typing import List, Dict, Optional
from datetime import datetime

from .config import config


class ChatMemory:
    """Redis-backed chat history with TTL expiration and lazy connection."""
    
    def __init__(self, redis_url: str = None, ttl: int = None):
        self.redis_url = redis_url or config.redis_url
        self.ttl = ttl or config.chat_history_ttl
        self._client = None
    
    @property
    def client(self):
        """Lazy-loaded Redis client with connection retry."""
        if self._client is None:
            import redis
            try:
                self._client = redis.from_url(
                    self.redis_url, 
                    decode_responses=True,
                    socket_timeout=5,
                    socket_connect_timeout=5,
                    retry_on_timeout=True
                )
                # Test connection
                self._client.ping()
            except redis.ConnectionError:
                # Return a dummy client that doesn't crash
                return DummyRedisClient()
        return self._client
    
    def _get_key(self, session_id: str) -> str:
        """Generate Redis key for a session."""
        return f"chat:history:{session_id}"
    
    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None
    ) -> None:
        """Save a message to chat history.
        
        Args:
            session_id: Unique session identifier
            role: "user" or "assistant"
            content: Message content
            metadata: Optional additional metadata
        """
        try:
            key = self._get_key(session_id)
            
            message = {
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat(),
                "metadata": metadata or {}
            }
            
            self.client.rpush(key, json.dumps(message, ensure_ascii=False))
            self.client.expire(key, self.ttl)
        except Exception:
            pass  # Fail silently if Redis unavailable
    
    def get_history(
        self,
        session_id: str,
        last_n: int = 10
    ) -> List[Dict]:
        """Get recent chat history for a session.
        
        Args:
            session_id: Unique session identifier
            last_n: Number of recent messages to retrieve
            
        Returns:
            List of message dicts with role, content, timestamp
        """
        try:
            key = self._get_key(session_id)
            
            # Get last N messages (negative index = from end)
            messages = self.client.lrange(key, -last_n, -1)
            
            return [json.loads(msg) for msg in messages]
        except Exception:
            return []
    
    def get_formatted_history(
        self,
        session_id: str,
        last_n: int = 10
    ) -> str:
        """Get formatted history string for prompt injection.
        
        Args:
            session_id: Unique session identifier
            last_n: Number of recent messages
            
        Returns:
            Formatted string of conversation history
        """
        history = self.get_history(session_id, last_n)
        
        if not history:
            return "Chưa có lịch sử trò chuyện."
        
        formatted = []
        for msg in history:
            role = "Người dùng" if msg["role"] == "user" else "Trợ lý"
            # Truncate long messages
            content = msg['content'][:500] + "..." if len(msg['content']) > 500 else msg['content']
            formatted.append(f"{role}: {content}")
        
        return "\n".join(formatted)
    
    def clear_history(self, session_id: str) -> bool:
        """Clear all history for a session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            True if deleted successfully
        """
        try:
            key = self._get_key(session_id)
            return self.client.delete(key) > 0
        except Exception:
            return False
    
    def get_session_count(self) -> int:
        """Get number of active chat sessions."""
        try:
            keys = self.client.keys("chat:history:*")
            return len(keys)
        except Exception:
            return 0


class DummyRedisClient:
    """Fallback client when Redis is unavailable."""
    
    def rpush(self, *args, **kwargs): pass
    def expire(self, *args, **kwargs): pass
    def lrange(self, *args, **kwargs): return []
    def delete(self, *args, **kwargs): return 0
    def keys(self, *args, **kwargs): return []
    def ping(self): return True


# Lazy singleton instance
_chat_memory = None


def get_chat_memory() -> ChatMemory:
    """Get or create chat memory singleton."""
    global _chat_memory
    if _chat_memory is None:
        _chat_memory = ChatMemory()
    return _chat_memory


# For backward compatibility
chat_memory = ChatMemory()
