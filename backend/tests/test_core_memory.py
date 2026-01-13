import pytest
import json
from unittest.mock import MagicMock
from core.memory import ChatMemory

class TestChatMemory:
    
    def test_lazy_connection(self, mocker):
        """Test that Redis connection is established lazily."""
        mock_from_url = mocker.patch("redis.from_url")
        
        memory = ChatMemory(redis_url="redis://test:6379")
        
        # Init shouldn't connect yet
        assert memory._client is None
        mock_from_url.assert_not_called()
        
        # First access should connect
        _ = memory.client
        assert memory._client is not None
        mock_from_url.assert_called_once()
        
    def test_save_message(self, mock_redis_client):
        """Test saving a message."""
        memory = ChatMemory(redis_url="redis://test:6379")
        # Force client init with mock
        memory._client = mock_redis_client
        
        memory.save_message("session_1", "user", "Hello")
        
        mock_redis_client.rpush.assert_called_once()
        args = mock_redis_client.rpush.call_args
        assert args[0][0] == "chat:history:session_1"
        
        saved_data = json.loads(args[0][1])
        assert saved_data["role"] == "user"
        assert saved_data["content"] == "Hello"
        
        mock_redis_client.expire.assert_called_once_with("chat:history:session_1", memory.ttl)

    def test_get_history(self, mock_redis_client):
        """Test retrieving history."""
        memory = ChatMemory(redis_url="redis://test:6379")
        memory._client = mock_redis_client
        
        # Mock redis return data
        mock_msg = json.dumps({"role": "user", "content": "Hi", "timestamp": "2023-01-01"})
        mock_redis_client.lrange.return_value = [mock_msg]
        
        history = memory.get_history("session_1", last_n=5)
        
        mock_redis_client.lrange.assert_called_once_with("chat:history:session_1", -5, -1)
        assert len(history) == 1
        assert history[0]["content"] == "Hi"

    def test_formatted_history_empty(self, mock_redis_client):
        """Test formatted history when empty."""
        memory = ChatMemory(redis_url="redis://test:6379")
        memory._client = mock_redis_client
        
        mock_redis_client.lrange.return_value = []
        
        result = memory.get_formatted_history("session_1")
        assert result == "Chưa có lịch sử trò chuyện."

    def test_formatted_history_with_data(self, mock_redis_client):
        """Test formatted history with messages."""
        memory = ChatMemory(redis_url="redis://test:6379")
        memory._client = mock_redis_client
        
        msgs = [
            json.dumps({"role": "user", "content": "Xin chao"}),
            json.dumps({"role": "assistant", "content": "Chao ban"})
        ]
        mock_redis_client.lrange.return_value = msgs
        
        result = memory.get_formatted_history("session_1")
        expected = "Người dùng: Xin chao\nTrợ lý: Chao ban"
        assert result == expected
