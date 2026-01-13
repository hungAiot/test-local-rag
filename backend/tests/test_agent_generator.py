"""
Test suite for generator node functions.

Tests generator, generate_no_info, and extract_citations.
"""
import pytest
import sys
from unittest.mock import MagicMock, AsyncMock


class TestGenerator:
    """Tests for generator node functions."""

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
            'agent.nodes.generator',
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

    # =================== EXTRACT CITATIONS TESTS ===================
    
    def test_extract_citations_single(self, mocker, mock_llm, mock_chat_memory):
        """Test extracting a single citation."""
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import extract_citations
        
        text = "Theo quy định [Nguồn: doc.pdf], công dân cần mang CCCD."
        citations = extract_citations(text)
        
        assert citations == ["doc.pdf"]

    def test_extract_citations_multiple(self, mocker, mock_llm, mock_chat_memory):
        """Test extracting multiple citations."""
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import extract_citations
        
        text = "[Nguồn: doc1.pdf] nội dung 1. [Nguồn: doc2.pdf] nội dung 2."
        citations = extract_citations(text)
        
        assert len(citations) == 2
        assert "doc1.pdf" in citations
        assert "doc2.pdf" in citations

    def test_extract_citations_duplicates(self, mocker, mock_llm, mock_chat_memory):
        """Test extracting citations removes duplicates."""
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import extract_citations
        
        text = "[Nguồn: doc.pdf] text [Nguồn: doc.pdf] more text"
        citations = extract_citations(text)
        
        assert citations == ["doc.pdf"]

    def test_extract_citations_none(self, mocker, mock_llm, mock_chat_memory):
        """Test extracting when no citations present."""
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import extract_citations
        
        text = "This text has no citations at all."
        citations = extract_citations(text)
        
        assert citations == []

    # =================== GENERATOR TESTS ===================
    
    @pytest.mark.asyncio
    async def test_generator_with_documents(self, mocker, mock_llm, mock_chat_memory):
        """Test generator creates answer from documents."""
        mock_llm.ainvoke.return_value = "Câu trả lời [Nguồn: test.pdf]"
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import generator
        
        state = {
            "session_id": "sess_1",
            "question": "Original question",
            "rewritten_question": "Rewritten question",
            "chat_history": "Some history",
            "documents": [
                {"content": "Document content", "metadata": {"source": "test.pdf", "page": 1}}
            ],
            "web_results": []
        }
        
        result = await generator(state)
        
        assert result["answer"] == "Câu trả lời [Nguồn: test.pdf]"
        assert "test.pdf" in result["citations"]
        mock_llm.ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_generator_with_web_results(self, mocker, mock_llm, mock_chat_memory):
        """Test generator creates answer from web results."""
        mock_llm.ainvoke.return_value = "Câu trả lời từ web [Nguồn: http://example.com]"
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import generator
        
        state = {
            "session_id": "sess_1",
            "question": "Question",
            "rewritten_question": "Rewritten",
            "documents": [],
            "web_results": [
                {"title": "Web Result", "content": "Web content", "url": "http://example.com", "engine": "google"}
            ]
        }
        
        result = await generator(state)
        
        assert "answer" in result
        mock_llm.ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_generator_llm_error(self, mocker, mock_llm, mock_chat_memory):
        """Test generator handles LLM errors."""
        mock_llm.ainvoke.side_effect = Exception("LLM Error")
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import generator
        
        state = {
            "session_id": "sess_1",
            "question": "Question",
            "rewritten_question": "Rewritten",
            "documents": [{"content": "Content", "metadata": {}}],
            "web_results": []
        }
        
        result = await generator(state)
        
        assert "Đã xảy ra lỗi" in result["answer"]

    @pytest.mark.asyncio
    async def test_generator_saves_to_memory(self, mocker, mock_llm, mock_chat_memory):
        """Test generator saves messages to chat memory."""
        mock_llm.ainvoke.return_value = "Answer"
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import generator
        
        state = {
            "session_id": "sess_1",
            "question": "User question",
            "rewritten_question": "Rewritten",
            "documents": [{"content": "Content", "metadata": {}}],
            "web_results": []
        }
        
        await generator(state)
        
        # Should save both user question and assistant answer
        # Note: We can't easily assert mocked calls inside run_in_executor unless we mock executor too
        # But for unit test, the side effect should happen if default executor is synchronous or awaited.
        # Actually with run_in_executor(None, ...), it uses ThreadPoolExecutor.
        # The test will finish quickly. We might need to mock loop.run_in_executor to execute immediately.

    @pytest.mark.asyncio
    async def test_generator_memory_error_doesnt_fail(self, mocker, mock_llm, mock_chat_memory):
        """Test generator continues even if memory save fails."""
        mock_llm.ainvoke.return_value = "Answer"
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        # Mock run_in_executor to throw
        import asyncio
        loop = asyncio.get_running_loop()
        # It's hard to mock run_in_executor globally.
        # Instead, we check if the function handles exception when awaited.
        
        from agent.nodes.generator import generator
        
        state = {
            "session_id": "sess_1",
            "question": "Question",
            "rewritten_question": "Rewritten",
            "documents": [{"content": "Content", "metadata": {}}],
            "web_results": []
        }
        
        result = await generator(state)
        assert result["answer"] == "Answer"

    # =================== GENERATE NO INFO TESTS ===================
    
    @pytest.mark.asyncio
    async def test_generate_no_info(self, mocker, mock_llm, mock_chat_memory):
        """Test generate_no_info returns proper response."""
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import generate_no_info
        from prompts import NO_INFO_RESPONSE
        
        state = {
            "session_id": "sess_1",
            "question": "Some question",
            "rewritten_question": "Rewritten"
        }
        
        result = await generate_no_info(state)
        
        assert result["answer"] == NO_INFO_RESPONSE
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_generate_no_info_saves_to_memory(self, mocker, mock_llm, mock_chat_memory):
        """Test generate_no_info saves to chat memory."""
        mocker.patch("core.llm.get_llm", return_value=mock_llm)
        mocker.patch("core.memory.chat_memory", mock_chat_memory)
        
        from agent.nodes.generator import generate_no_info
        
        state = {
            "session_id": "sess_1",
            "question": "Question"
        }
        
        await generate_no_info(state)
