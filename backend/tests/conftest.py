import os
import sys
import pytest
from unittest.mock import MagicMock

# Add backend directory to path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    """Mock environment variables for testing."""
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("QDRANT_COLLECTION", "test_collection")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
    monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b-instruct-q4_K_M")

@pytest.fixture
def mock_redis_client(mocker):
    """Mock Redis client."""
    mock_redis = MagicMock()
    mocker.patch("redis.from_url", return_value=mock_redis)
    return mock_redis

@pytest.fixture
def mock_qdrant_client(mocker):
    """Mock Qdrant client."""
    mock_qdrant = MagicMock()
    mocker.patch("qdrant_client.QdrantClient", return_value=mock_qdrant)
    return mock_qdrant

@pytest.fixture
def mock_llm(mocker):
    """Mock LLM instance."""
    mock_llm_instance = MagicMock()
    mocker.patch("core.llm.get_llm", return_value=mock_llm_instance)
    mocker.patch("core.llm.get_fast_llm", return_value=mock_llm_instance)
    return mock_llm_instance
