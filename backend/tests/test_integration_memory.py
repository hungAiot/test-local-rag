"""
Integration tests for ChatMemory with real Redis.

These tests require a running Redis instance.
Run with: pytest tests/test_integration_memory.py -v -m integration

To skip integration tests: pytest tests/ -v -m "not integration"
"""
import pytest
import time
import os


# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration


def redis_available():
    """Check if Redis is available."""
    try:
        import redis
        client = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
        client.ping()
        return True
    except Exception:
        return False


@pytest.fixture
def memory():
    """Create a ChatMemory instance with test prefix."""
    from core.memory import ChatMemory
    
    mem = ChatMemory(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
        ttl=60  # Short TTL for testing
    )
    return mem


@pytest.fixture
def test_session_id():
    """Generate unique session ID for each test."""
    return f"test_session_{int(time.time() * 1000)}"


@pytest.fixture(autouse=True)
def cleanup(memory, test_session_id):
    """Cleanup test data after each test."""
    yield
    try:
        memory.clear_history(test_session_id)
    except Exception:
        pass


@pytest.mark.skipif(not redis_available(), reason="Redis not available")
class TestChatMemoryIntegration:
    """Integration tests for ChatMemory with real Redis."""

    def test_save_and_get_message(self, memory, test_session_id):
        """Test saving and retrieving a message."""
        memory.save_message(test_session_id, "user", "Xin chào!")
        
        history = memory.get_history(test_session_id, last_n=10)
        
        assert len(history) == 1
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Xin chào!"
        assert "timestamp" in history[0]

    def test_save_multiple_messages(self, memory, test_session_id):
        """Test saving multiple messages preserves order."""
        memory.save_message(test_session_id, "user", "Câu hỏi 1")
        memory.save_message(test_session_id, "assistant", "Trả lời 1")
        memory.save_message(test_session_id, "user", "Câu hỏi 2")
        
        history = memory.get_history(test_session_id, last_n=10)
        
        assert len(history) == 3
        assert history[0]["content"] == "Câu hỏi 1"
        assert history[1]["content"] == "Trả lời 1"
        assert history[2]["content"] == "Câu hỏi 2"

    def test_get_history_with_limit(self, memory, test_session_id):
        """Test get_history respects last_n limit."""
        for i in range(10):
            memory.save_message(test_session_id, "user", f"Message {i}")
        
        history = memory.get_history(test_session_id, last_n=3)
        
        assert len(history) == 3
        # Should be the LAST 3 messages
        assert history[0]["content"] == "Message 7"
        assert history[1]["content"] == "Message 8"
        assert history[2]["content"] == "Message 9"

    def test_formatted_history(self, memory, test_session_id):
        """Test formatted history output."""
        memory.save_message(test_session_id, "user", "Xin chào")
        memory.save_message(test_session_id, "assistant", "Chào bạn!")
        
        formatted = memory.get_formatted_history(test_session_id, last_n=5)
        
        assert "Người dùng: Xin chào" in formatted
        assert "Trợ lý: Chào bạn!" in formatted

    def test_formatted_history_empty(self, memory, test_session_id):
        """Test formatted history when empty."""
        formatted = memory.get_formatted_history(test_session_id)
        
        assert formatted == "Chưa có lịch sử trò chuyện."

    def test_save_message_with_metadata(self, memory, test_session_id):
        """Test saving message with metadata."""
        memory.save_message(
            test_session_id, 
            "assistant", 
            "Câu trả lời",
            metadata={"citations": ["doc.pdf"], "confidence": 0.9}
        )
        
        history = memory.get_history(test_session_id)
        
        assert len(history) == 1
        assert history[0]["metadata"]["citations"] == ["doc.pdf"]
        assert history[0]["metadata"]["confidence"] == 0.9

    def test_clear_history(self, memory, test_session_id):
        """Test clearing chat history."""
        memory.save_message(test_session_id, "user", "Test")
        memory.clear_history(test_session_id)
        
        history = memory.get_history(test_session_id)
        
        assert len(history) == 0

    def test_session_isolation(self, memory):
        """Test that different sessions are isolated."""
        session_1 = f"session_1_{int(time.time() * 1000)}"
        session_2 = f"session_2_{int(time.time() * 1000)}"
        
        try:
            memory.save_message(session_1, "user", "Message in session 1")
            memory.save_message(session_2, "user", "Message in session 2")
            
            history_1 = memory.get_history(session_1)
            history_2 = memory.get_history(session_2)
            
            assert len(history_1) == 1
            assert len(history_2) == 1
            assert history_1[0]["content"] == "Message in session 1"
            assert history_2[0]["content"] == "Message in session 2"
        finally:
            memory.clear_history(session_1)
            memory.clear_history(session_2)

    def test_vietnamese_content(self, memory, test_session_id):
        """Test handling Vietnamese text with diacritics."""
        vietnamese_text = "Thủ tục cấp hộ chiếu phổ thông như thế nào?"
        
        memory.save_message(test_session_id, "user", vietnamese_text)
        
        history = memory.get_history(test_session_id)
        
        assert history[0]["content"] == vietnamese_text

    def test_long_content(self, memory, test_session_id):
        """Test handling long content."""
        long_text = "A" * 10000  # 10KB of text
        
        memory.save_message(test_session_id, "user", long_text)
        
        history = memory.get_history(test_session_id)
        
        assert len(history[0]["content"]) == 10000
