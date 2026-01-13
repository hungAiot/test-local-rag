"""
Test suite for agent nodes: router, grader, contextualize.

Uses sys.modules manipulation for proper mocking of module-level imports.
"""
import pytest
import json
import sys
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock


class TestAgentNodes:
    """Tests for agent node functions."""
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM instance."""
        mock = MagicMock()
        mock.invoke = MagicMock()
        mock.ainvoke = AsyncMock()
        return mock

    @pytest.fixture
    def mock_chat_memory(self):
        """Create a mock chat memory."""
        return MagicMock()

    @pytest.fixture(autouse=True)
    def cleanup_modules(self):
        """Clean up imported modules before each test."""
        # Store original modules
        modules_to_clean = [
            'agent.nodes.router',
            'agent.nodes.grader', 
            'agent.nodes.contextualize',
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
        
        # Restore original modules
        for mod, module in original_modules.items():
            sys.modules[mod] = module

    # =================== CONTEXTUALIZE TESTS ===================
    
    @pytest.mark.asyncio
    async def test_contextualize_no_history(self, mocker, mock_llm, mock_chat_memory):
        """Test contextualize when history is empty - should return original question."""
        # Setup mocks BEFORE importing
        mock_chat_memory.get_formatted_history.return_value = "Chưa có lịch sử trò chuyện."
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        # Now import the function (will use mocked dependencies)
        from agent.nodes.contextualize import contextualize
        
        state = {
            "question": "Thu tuc lam ho chieu?",
            "session_id": "sess_1"
        }
        
        result = await contextualize(state)
        
        assert result["rewritten_question"] == state["question"]
        assert result["chat_history"] == "Chưa có lịch sử trò chuyện."
        # LLM should NOT be called when no history
        mock_llm.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_contextualize_with_history(self, mocker, mock_llm, mock_chat_memory):
        """Test contextualize rewrites question when history exists."""
        mock_chat_memory.get_formatted_history.return_value = "Người dùng: Hộ chiếu làm ở đâu?"
        mock_llm.ainvoke.return_value = "Thủ tục làm hộ chiếu như thế nào?"
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.contextualize import contextualize
        
        state = {
            "question": "Thủ tục đó như thế nào?",
            "session_id": "sess_1"
        }
        
        result = await contextualize(state)
        
        mock_llm.ainvoke.assert_called_once()
        assert result["rewritten_question"] == "Thủ tục làm hộ chiếu như thế nào?"

    @pytest.mark.asyncio
    async def test_contextualize_llm_error_fallback(self, mocker, mock_llm, mock_chat_memory):
        """Test contextualize falls back to original question on LLM error."""
        mock_chat_memory.get_formatted_history.return_value = "Some history"
        mock_llm.ainvoke.side_effect = Exception("LLM Error")
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.contextualize import contextualize
        
        state = {
            "question": "Original question",
            "session_id": "sess_1"
        }
        
        result = await contextualize(state)
        
        assert result["rewritten_question"] == state["question"]

    # =================== ROUTER TESTS ===================
    
    @pytest.mark.asyncio
    async def test_router_vectorstore(self, mocker, mock_llm):
        """Test router selects vectorstore for legal/administrative questions."""
        mock_res = json.dumps({"datasource": "vectorstore", "reasoning": "Legal document"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.router import router
        
        state = {"rewritten_question": "Thủ tục hành chính cấp hộ chiếu"}
        
        result = await router(state)
        
        assert result["route"] == "vectorstore"
        assert result["route_reasoning"] == "Legal document"

    @pytest.mark.asyncio
    async def test_router_websearch(self, mocker, mock_llm):
        """Test router selects websearch for current events/news."""
        mock_res = json.dumps({"datasource": "websearch", "reasoning": "Current news"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.router import router
        
        state = {"rewritten_question": "Giá vàng hôm nay"}
        
        result = await router(state)
        
        assert result["route"] == "websearch"
        assert result["route_reasoning"] == "Current news"

    @pytest.mark.asyncio
    async def test_router_hybrid(self, mocker, mock_llm):
        """Test router selects hybrid for questions needing both sources."""
        mock_res = json.dumps({"datasource": "hybrid", "reasoning": "Need both"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.router import router
        
        state = {"rewritten_question": "Quy định thuế nhà ở mới nhất"}
        
        result = await router(state)
        
        assert result["route"] == "hybrid"

    @pytest.mark.asyncio
    async def test_router_invalid_route_defaults_vectorstore(self, mocker, mock_llm):
        """Test router defaults to vectorstore for invalid route values."""
        mock_res = json.dumps({"datasource": "invalid_route", "reasoning": "Test"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.router import router
        
        state = {"rewritten_question": "Test question"}
        
        result = await router(state)
        
        assert result["route"] == "vectorstore"

    @pytest.mark.asyncio
    async def test_router_json_error_defaults_vectorstore(self, mocker, mock_llm):
        """Test router defaults to vectorstore on JSON parse error."""
        mock_llm.ainvoke.return_value = "not valid json at all"
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.router import router
        
        state = {"rewritten_question": "Test question"}
        
        result = await router(state)
        
        assert result["route"] == "vectorstore"

    @pytest.mark.asyncio
    async def test_router_markdown_json_response(self, mocker, mock_llm):
        """Test router handles markdown-wrapped JSON response."""
        mock_res = '```json\n{"datasource": "websearch", "reasoning": "News"}\n```'
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.router import router
        
        state = {"rewritten_question": "Thời tiết hôm nay"}
        
        result = await router(state)
        
        assert result["route"] == "websearch"

    # =================== GRADER TESTS ===================
    
    @pytest.mark.asyncio
    async def test_grader_relevant(self, mocker, mock_llm):
        """Test grader marks documents as relevant."""
        mock_res = json.dumps({"relevant": True, "reasoning": "Good match"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import grader
        
        state = {
            "rewritten_question": "Thủ tục cấp hộ chiếu",
            "documents": [{"content": "Quy trình cấp hộ chiếu...", "metadata": {"source": "doc.pdf"}}],
            "web_results": []
        }
        
        result = await grader(state)
        
        assert result["is_relevant"] is True
        assert result["grader_reasoning"] == "Good match"

    @pytest.mark.asyncio
    async def test_grader_not_relevant(self, mocker, mock_llm):
        """Test grader marks documents as not relevant."""
        mock_res = json.dumps({"relevant": False, "reasoning": "No match"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import grader
        
        state = {
            "rewritten_question": "Giá vàng",
            "documents": [{"content": "Quy trình xây dựng...", "metadata": {}}],
            "web_results": []
        }
        
        result = await grader(state)
        
        assert result["is_relevant"] is False
        assert result["grader_reasoning"] == "No match"

    @pytest.mark.asyncio
    async def test_grader_no_documents(self, mocker, mock_llm):
        """Test grader returns not relevant when no documents found."""
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import grader
        
        state = {
            "rewritten_question": "Question",
            "documents": [],
            "web_results": []
        }
        
        result = await grader(state)
        
        assert result["is_relevant"] is False
        assert result["grader_reasoning"] == "Không tìm thấy tài liệu nào"
        mock_llm.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_grader_with_web_results(self, mocker, mock_llm):
        """Test grader handles web results correctly."""
        mock_res = json.dumps({"relevant": True, "reasoning": "Found price info"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import grader
        
        state = {
            "rewritten_question": "Giá vàng hôm nay",
            "documents": [],
            "web_results": [
                {"url": "http://example.com", "title": "Gold Price", "content": "Gold is $2000", "engine": "google"}
            ]
        }
        
        result = await grader(state)
        
        assert result["is_relevant"] is True

    @pytest.mark.asyncio
    async def test_grader_json_error_defaults_relevant(self, mocker, mock_llm):
        """Test grader defaults to relevant on JSON parse error."""
        mock_llm.ainvoke.return_value = "not valid json"
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import grader
        
        state = {
            "rewritten_question": "Q",
            "documents": [{"content": "Some content", "metadata": {}}],
            "web_results": []
        }
        
        result = await grader(state)
        
        assert result["is_relevant"] is True

    @pytest.mark.asyncio
    async def test_grader_markdown_json_response(self, mocker, mock_llm):
        """Test grader handles markdown-wrapped JSON response."""
        mock_res = '```json\n{"relevant": true, "reasoning": "Matched"}\n```'
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import grader
        
        state = {
            "rewritten_question": "Q",
            "documents": [{"content": "Content", "metadata": {}}],
            "web_results": []
        }
        
        result = await grader(state)
        
        assert result["is_relevant"] is True
        assert result["grader_reasoning"] == "Matched"

    @pytest.mark.asyncio
    async def test_grader_filters_error_web_results(self, mocker, mock_llm):
        """Test grader filters out error web results."""
        mock_res = json.dumps({"relevant": True, "reasoning": "Valid results found"})
        mock_llm.ainvoke.return_value = mock_res
        
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import grader
        
        state = {
            "rewritten_question": "Q",
            "documents": [],
            "web_results": [
                {"url": "http://example.com", "title": "Valid", "content": "Content", "engine": "google"},
                {"url": "", "title": "", "content": "Error", "engine": "error"}
            ]
        }
        
        result = await grader(state)
        
        assert result["is_relevant"] is True

    # =================== CONDITIONAL EDGE TESTS ===================

    def test_get_route_function(self, mocker, mock_llm):
        """Test get_route returns the current route from state."""
        # Non-async function, no changes needed
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.router import get_route
        
        state = {"route": "websearch"}
        result = get_route(state)
        assert result == "websearch"

    def test_should_generate_relevant(self, mocker, mock_llm):
        """Test should_generate returns 'generate' when relevant."""
        # Non-async function
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import should_generate
        
        state = {"is_relevant": True}
        result = should_generate(state)
        assert result == "generate"

    def test_should_generate_llm_fallback(self, mocker, mock_llm):
        """Test should_generate returns 'llm_fallback' when vectorstore has no results on first try."""
        # Non-async function
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import should_generate
        
        # First attempt from vectorstore with no relevant docs -> llm_fallback
        state = {"is_relevant": False, "retry_count": 0, "route": "vectorstore"}
        result = should_generate(state)
        assert result == "llm_fallback"

    def test_should_generate_retry(self, mocker, mock_llm):
        """Test should_generate returns 'retry' after llm_fallback fails or from websearch."""
        # Non-async function
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import should_generate
        
        # After llm_fallback (retry_count=1), should retry
        state = {"is_relevant": False, "retry_count": 1, "route": "vectorstore"}
        result = should_generate(state)
        assert result == "retry"
        
        # Websearch with no results should retry directly (no llm_fallback)
        state = {"is_relevant": False, "retry_count": 0, "route": "websearch"}
        result = should_generate(state)
        assert result == "retry"

    def test_should_generate_no_info(self, mocker, mock_llm):
        """Test should_generate returns 'no_info' when max retries reached."""
        # Non-async function
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import should_generate
        
        state = {"is_relevant": False, "retry_count": 2}
        result = should_generate(state)
        assert result == "no_info"

    def test_increment_retry(self, mocker, mock_llm):
        """Test increment_retry increments counter and expands query."""
        # Non-async function
        mocker.patch("core.llm.get_fast_llm", return_value=mock_llm)
        
        from agent.nodes.grader import increment_retry
        
        state = {
            "retry_count": 0,
            "rewritten_question": "Thủ tục cấp hộ chiếu"
        }
        
        result = increment_retry(state)
        
        assert result["retry_count"] == 1
        assert "quy định pháp luật Việt Nam" in result["rewritten_question"]
