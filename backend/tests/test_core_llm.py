"""
Test suite for LLM module functions.

Tests LLM singletons, embeddings, caching, and reset functions.
"""
import pytest
from unittest.mock import MagicMock, patch


class TestLLMModule:
    """Tests for LLM utility functions."""

    @pytest.fixture(autouse=True)
    def reset_singletons(self):
        """Reset global singletons before each test."""
        import core.llm as llm_module
        llm_module._llm_instance = None
        llm_module._fast_llm_instance = None
        llm_module._bge_model = None
        llm_module._embedding_cache.clear()
        yield
        # Cleanup after test
        llm_module._llm_instance = None
        llm_module._fast_llm_instance = None
        llm_module._bge_model = None
        llm_module._embedding_cache.clear()

    # =================== GET LLM TESTS ===================
    
    def test_get_llm_singleton(self, mocker):
        """Test get_llm returns singleton instance."""
        mock_ollama = MagicMock()
        mocker.patch("core.llm.OllamaLLM", return_value=mock_ollama)
        
        from core.llm import get_llm
        
        llm1 = get_llm()
        llm2 = get_llm()
        
        assert llm1 is llm2  # Same instance

    def test_get_llm_configuration(self, mocker):
        """Test get_llm uses correct configuration."""
        mock_ollama_cls = mocker.patch("core.llm.OllamaLLM")
        
        from core.llm import get_llm
        
        get_llm()
        
        # Check it was called with expected parameters
        call_kwargs = mock_ollama_cls.call_args[1]
        assert call_kwargs["temperature"] == 0.1
        assert call_kwargs["num_ctx"] == 4096
        assert call_kwargs["num_predict"] == 1024

    # =================== GET FAST LLM TESTS ===================
    
    def test_get_fast_llm_singleton(self, mocker):
        """Test get_fast_llm returns singleton instance."""
        mock_ollama = MagicMock()
        mocker.patch("core.llm.OllamaLLM", return_value=mock_ollama)
        
        from core.llm import get_fast_llm
        
        llm1 = get_fast_llm()
        llm2 = get_fast_llm()
        
        assert llm1 is llm2

    def test_get_fast_llm_configuration(self, mocker):
        """Test get_fast_llm uses deterministic settings."""
        mock_ollama_cls = mocker.patch("core.llm.OllamaLLM")
        
        from core.llm import get_fast_llm
        
        get_fast_llm()
        
        call_kwargs = mock_ollama_cls.call_args[1]
        assert call_kwargs["temperature"] == 0  # Deterministic
        assert call_kwargs["num_ctx"] == 2048  # Smaller context
        assert call_kwargs["num_predict"] == 256  # Shorter output

    # =================== RESET LLM INSTANCES TESTS ===================
    
    def test_reset_llm_instances(self, mocker):
        """Test reset_llm_instances clears all singletons."""
        mock_ollama = MagicMock()
        mocker.patch("core.llm.OllamaLLM", return_value=mock_ollama)
        
        from core.llm import get_llm, get_fast_llm, reset_llm_instances
        import core.llm as llm_module
        
        # Create instances
        get_llm()
        get_fast_llm()
        
        assert llm_module._llm_instance is not None
        assert llm_module._fast_llm_instance is not None
        
        # Reset
        reset_llm_instances()
        
        assert llm_module._llm_instance is None
        assert llm_module._fast_llm_instance is None
        assert llm_module._bge_model is None

    # =================== GET BGE MODEL TESTS ===================
    
    def test_get_bge_model_singleton(self, mocker):
        """Test get_bge_model returns singleton instance."""
        mock_bge = MagicMock()
        # Mock the import inside the function
        mock_flag_embedding = MagicMock()
        mock_flag_embedding.BGEM3FlagModel = MagicMock(return_value=mock_bge)
        
        with patch.dict('sys.modules', {'FlagEmbedding': mock_flag_embedding}):
            from core.llm import get_bge_model
            import core.llm as llm_module
            llm_module._bge_model = None  # Reset
            
            model1 = get_bge_model()
            model2 = get_bge_model()
            
            assert model1 is model2

    def test_get_bge_model_uses_fp16(self, mocker):
        """Test get_bge_model enables FP16 for performance."""
        mock_bge = MagicMock()
        mock_flag_embedding = MagicMock()
        mock_bge_cls = MagicMock(return_value=mock_bge)
        mock_flag_embedding.BGEM3FlagModel = mock_bge_cls
        
        with patch.dict('sys.modules', {'FlagEmbedding': mock_flag_embedding}):
            from core.llm import get_bge_model
            import core.llm as llm_module
            llm_module._bge_model = None  # Reset
            
            get_bge_model()
            
            call_kwargs = mock_bge_cls.call_args[1]
            assert call_kwargs["use_fp16"] is True

    # =================== GET EMBEDDINGS TESTS ===================
    
    def test_get_embeddings(self, mocker):
        """Test get_embeddings returns dense and sparse vectors."""
        mock_bge = MagicMock()
        mock_dense = MagicMock()
        mock_dense.tolist.return_value = [0.1] * 1024
        mock_output = {
            'dense_vecs': [mock_dense],
            'lexical_weights': [{1: 0.5, 2: 0.3, 3: 0.2}]
        }
        mock_bge.encode.return_value = mock_output
        mocker.patch("core.llm.get_bge_model", return_value=mock_bge)
        
        from core.llm import get_embeddings
        
        dense, sparse = get_embeddings("Test text")
        
        assert len(dense) == 1024
        assert "indices" in sparse
        assert "values" in sparse
        mock_bge.encode.assert_called_once()

    def test_get_embeddings_sparse_format(self, mocker):
        """Test get_embeddings returns correct sparse format for Qdrant."""
        mock_bge = MagicMock()
        mock_dense = MagicMock()
        mock_dense.tolist.return_value = [0.1] * 1024
        mock_output = {
            'dense_vecs': [mock_dense],
            'lexical_weights': [{100: 0.8, 200: 0.5}]
        }
        mock_bge.encode.return_value = mock_output
        mocker.patch("core.llm.get_bge_model", return_value=mock_bge)
        
        from core.llm import get_embeddings
        
        _, sparse = get_embeddings("Text")
        
        assert sparse["indices"] == [100, 200]
        assert sparse["values"] == [0.8, 0.5]

    # =================== GET BATCH EMBEDDINGS TESTS ===================
    
    def test_get_batch_embeddings_empty(self):
        """Test get_batch_embeddings with empty list."""
        from core.llm import get_batch_embeddings
        
        dense_list, sparse_list = get_batch_embeddings([])
        
        assert dense_list == []
        assert sparse_list == []

    def test_get_batch_embeddings_multiple(self, mocker):
        """Test get_batch_embeddings with multiple texts."""
        mock_bge = MagicMock()
        mock_dense1 = MagicMock()
        mock_dense1.tolist.return_value = [0.1] * 1024
        mock_dense2 = MagicMock()
        mock_dense2.tolist.return_value = [0.2] * 1024
        
        mock_output = {
            'dense_vecs': [mock_dense1, mock_dense2],
            'lexical_weights': [{1: 0.5}, {2: 0.6}]
        }
        mock_bge.encode.return_value = mock_output
        mocker.patch("core.llm.get_bge_model", return_value=mock_bge)
        
        from core.llm import get_batch_embeddings
        
        dense_list, sparse_list = get_batch_embeddings(["Text 1", "Text 2"])
        
        assert len(dense_list) == 2
        assert len(sparse_list) == 2
        # Check batch_size parameter
        mock_bge.encode.assert_called_once()
        call_kwargs = mock_bge.encode.call_args[1]
        assert call_kwargs["batch_size"] == 32

    # =================== GET EMBEDDINGS CACHED TESTS ===================
    
    def test_get_embeddings_cached(self, mocker):
        """Test get_embeddings_cached returns cached result."""
        mock_bge = MagicMock()
        mock_dense = MagicMock()
        mock_dense.tolist.return_value = [0.1] * 1024
        mock_output = {
            'dense_vecs': [mock_dense],
            'lexical_weights': [{1: 0.5}]
        }
        mock_bge.encode.return_value = mock_output
        mocker.patch("core.llm.get_bge_model", return_value=mock_bge)
        
        from core.llm import get_embeddings_cached
        import core.llm as llm_module
        llm_module._embedding_cache.clear()
        
        # First call - should compute
        result1 = get_embeddings_cached("Test query")
        # Second call - should use cache
        result2 = get_embeddings_cached("Test query")
        
        # Should only encode once
        assert mock_bge.encode.call_count == 1
        assert result1 == result2

    def test_get_embeddings_cached_case_insensitive(self, mocker):
        """Test cache key is case insensitive."""
        mock_bge = MagicMock()
        mock_dense = MagicMock()
        mock_dense.tolist.return_value = [0.1] * 1024
        mock_output = {
            'dense_vecs': [mock_dense],
            'lexical_weights': [{1: 0.5}]
        }
        mock_bge.encode.return_value = mock_output
        mocker.patch("core.llm.get_bge_model", return_value=mock_bge)
        
        from core.llm import get_embeddings_cached
        import core.llm as llm_module
        llm_module._embedding_cache.clear()
        
        get_embeddings_cached("TEST QUERY")
        get_embeddings_cached("test query")
        
        # Should only compute once due to case-insensitive key
        assert mock_bge.encode.call_count == 1

    def test_get_embeddings_cached_eviction(self, mocker):
        """Test cache evicts oldest entry when full."""
        mock_bge = MagicMock()
        mock_dense = MagicMock()
        mock_dense.tolist.return_value = [0.1] * 1024
        mock_output = {
            'dense_vecs': [mock_dense],
            'lexical_weights': [{1: 0.5}]
        }
        mock_bge.encode.return_value = mock_output
        mocker.patch("core.llm.get_bge_model", return_value=mock_bge)
        
        import core.llm as llm_module
        from core.llm import get_embeddings_cached
        llm_module._embedding_cache.clear()
        
        # Fill cache to max
        for i in range(llm_module.MAX_CACHE_SIZE + 5):
            get_embeddings_cached(f"Query {i}")
        
        # Cache should not exceed max size
        assert len(llm_module._embedding_cache) <= llm_module.MAX_CACHE_SIZE
