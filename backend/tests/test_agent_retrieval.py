"""
Test suite for retrieval node functions.

Tests retrieve_websearch and error handling.
Note: Vectorstore retrieval tests require integration testing due to module-level
singleton complexity. The websearch tests validate the retrieval logic flow.
"""
import pytest
import sys
import httpx
from unittest.mock import MagicMock, AsyncMock

@pytest.fixture
def mock_httpx_client():
    """Mock the httpx.AsyncClient"""
    mock_client = MagicMock()
    # Ensure __aenter__ returns self
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.get = AsyncMock()
    return mock_client


class TestRetrieval:
    """Tests for retrieval node functions."""

    @pytest.fixture(autouse=True)
    def cleanup_modules(self):
        """Clean up imported modules before each test."""
        modules_to_clean = [
            'agent.nodes.retrieval',
            'agent.nodes',
            'agent.graph',
            'agent'
        ]
        original_modules = {}
        for mod in modules_to_clean:
            if mod in sys.modules:
                original_modules[mod] = sys.modules[mod]
                del sys.modules[mod]
        
        yield
        
        for mod, module in original_modules.items():
            sys.modules[mod] = module

    # =================== RETRIEVE VECTORSTORE ERROR TESTS ===================
    
    @pytest.mark.asyncio
    async def test_retrieve_vectorstore_error_handling(self, mocker):
        """Test vectorstore retrieval handles embedding errors gracefully."""
        mocker.patch("core.llm.get_embeddings_cached", side_effect=Exception("Embedding error"))
        
        from agent.nodes.retrieval import retrieve_vectorstore
        
        state = {
            "rewritten_question": "Query",
            "access_level": "public"
        }
        
        result = await retrieve_vectorstore(state)
        
        # Should return error document
        assert len(result["documents"]) == 1
        assert result["documents"][0]["id"] == "error"
        assert "Lỗi tìm kiếm vector" in result["documents"][0]["content"]
        assert "Embedding error" in result["documents"][0]["content"]

    @pytest.mark.asyncio
    async def test_retrieve_vectorstore_default_retry_count(self, mocker):
        """Test vectorstore sets retry_count to 0 if not present."""
        mocker.patch("core.llm.get_embeddings_cached", side_effect=Exception("Error"))
        
        from agent.nodes.retrieval import retrieve_vectorstore
        
        state = {
            "rewritten_question": "Query"
        }
        
        result = await retrieve_vectorstore(state)
        
        assert result["retry_count"] == 0

    # =================== RETRIEVE WEBSEARCH TESTS ===================
    
    @pytest.mark.asyncio
    async def test_retrieve_websearch_success(self, mocker, mock_httpx_client):
        """Test successful web search retrieval."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"title": "Result 1", "content": "Content 1", "url": "http://ex1.com", "engine": "google"},
                {"title": "Result 2", "content": "Content 2", "url": "http://ex2.com", "engine": "bing"}
            ]
        }
        mock_response.raise_for_status = MagicMock()
        
        mock_httpx_client.get.return_value = mock_response
        mocker.patch("httpx.AsyncClient", return_value=mock_httpx_client)
        
        from agent.nodes.retrieval import retrieve_websearch
        
        state = {"rewritten_question": "Giá vàng hôm nay"}
        
        result = await retrieve_websearch(state)
        
        assert len(result["web_results"]) == 2
        assert result["web_results"][0]["title"] == "Result 1"
        assert result["web_results"][0]["url"] == "http://ex1.com"
        mock_httpx_client.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_retrieve_websearch_limits_results(self, mocker, mock_httpx_client):
        """Test web search limits to top 5 results."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [{"title": f"Result {i}", "content": f"Content {i}", "url": f"http://ex{i}.com", "engine": "google"} 
                       for i in range(10)]
        }
        mock_response.raise_for_status = MagicMock()
        
        mock_httpx_client.get.return_value = mock_response
        mocker.patch("httpx.AsyncClient", return_value=mock_httpx_client)
        
        from agent.nodes.retrieval import retrieve_websearch
        
        state = {"rewritten_question": "Query"}
        
        result = await retrieve_websearch(state)
        
        # Should only return 5 results
        assert len(result["web_results"]) == 5

    @pytest.mark.asyncio
    async def test_retrieve_websearch_timeout(self, mocker, mock_httpx_client):
        """Test web search handles timeout gracefully."""
        mock_httpx_client.get.side_effect = httpx.TimeoutException("Timeout")
        mocker.patch("httpx.AsyncClient", return_value=mock_httpx_client)
        
        from agent.nodes.retrieval import retrieve_websearch
        
        state = {"rewritten_question": "Query"}
        
        result = await retrieve_websearch(state)
        
        assert len(result["web_results"]) == 1
        assert result["web_results"][0]["engine"] == "error"
        assert "timeout" in result["web_results"][0]["content"].lower()

    @pytest.mark.asyncio
    async def test_retrieve_websearch_general_error(self, mocker, mock_httpx_client):
        """Test web search handles general errors gracefully."""
        mock_httpx_client.get.side_effect = Exception("Network error")
        mocker.patch("httpx.AsyncClient", return_value=mock_httpx_client)
        
        from agent.nodes.retrieval import retrieve_websearch
        
        state = {"rewritten_question": "Query"}
        
        result = await retrieve_websearch(state)
        
        assert len(result["web_results"]) == 1
        assert result["web_results"][0]["engine"] == "error"
        assert "Network error" in result["web_results"][0]["content"]

    @pytest.mark.asyncio
    async def test_retrieve_websearch_empty_results(self, mocker, mock_httpx_client):
        """Test web search handles empty results."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"results": []}
        mock_response.raise_for_status = MagicMock()
        
        mock_httpx_client.get.return_value = mock_response
        mocker.patch("httpx.AsyncClient", return_value=mock_httpx_client)
        
        from agent.nodes.retrieval import retrieve_websearch
        
        state = {"rewritten_question": "Very obscure query"}
        
        result = await retrieve_websearch(state)
        
        assert result["web_results"] == []

    @pytest.mark.asyncio
    async def test_retrieve_websearch_preserves_retry_count(self, mocker, mock_httpx_client):
        """Test websearch preserves retry_count."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"results": []}
        mock_response.raise_for_status = MagicMock()
        
        mock_httpx_client.get.return_value = mock_response
        mocker.patch("httpx.AsyncClient", return_value=mock_httpx_client)
        
        from agent.nodes.retrieval import retrieve_websearch
        
        state = {
            "rewritten_question": "Query",
            "retry_count": 1
        }
        
        result = await retrieve_websearch(state)
        
        assert result["retry_count"] == 1

    @pytest.mark.asyncio
    async def test_retrieve_websearch_handles_missing_fields(self, mocker, mock_httpx_client):
        """Test web search handles results with missing fields."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"title": "Result", "content": "Content"},  # Missing url and engine
            ]
        }
        mock_response.raise_for_status = MagicMock()
        
        mock_httpx_client.get.return_value = mock_response
        mocker.patch("httpx.AsyncClient", return_value=mock_httpx_client)
        
        from agent.nodes.retrieval import retrieve_websearch
        
        state = {"rewritten_question": "Query"}
        
        result = await retrieve_websearch(state)
        
        assert len(result["web_results"]) == 1
        assert result["web_results"][0]["url"] == ""  # Default empty string
        assert result["web_results"][0]["engine"] == "unknown"  # Default
