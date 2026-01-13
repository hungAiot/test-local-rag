import pytest
from unittest.mock import MagicMock, ANY
from langchain_core.documents import Document
from core.vector_store import HybridVectorStore

class TestHybridVectorStore:
    
    def test_lazy_connection(self, mocker):
        """Test Qdrant lazy connection."""
        mock_qdrant_cls = mocker.patch("qdrant_client.QdrantClient")
        
        store = HybridVectorStore(url="http://test:6333")
        
        assert store._client is None
        mock_qdrant_cls.assert_not_called()
        
        # Access client should trigger init
        _ = store.client
        assert store._client is not None
        mock_qdrant_cls.assert_called_once()
        
    def test_add_documents_batching(self, mock_qdrant_client):
        """Test adding documents is batched."""
        store = HybridVectorStore()
        store._client = mock_qdrant_client
        store._collection_ensured = True  # validation bypassed
        
        # Create 150 dummy documents (batch size is 100)
        docs = [Document(page_content=f"doc {i}") for i in range(150)]
        dense = [[0.1]*1024 for _ in range(150)]
        sparse = [{"indices": [1], "values": [0.5]} for _ in range(150)]
        
        store.add_documents(docs, dense, sparse)
        
        # Should be called twice (150 / 100 = 2 batches)
        assert mock_qdrant_client.upsert.call_count == 2
        
        # Check first batch size
        call_args_1 = mock_qdrant_client.upsert.call_args_list[0]
        assert len(call_args_1[1]['points']) == 100
        
        # Check second batch size
        call_args_2 = mock_qdrant_client.upsert.call_args_list[1]
        assert len(call_args_2[1]['points']) == 50

    def test_check_duplicate_true(self, mock_qdrant_client):
        """Test duplicate check returns True."""
        store = HybridVectorStore()
        store._client = mock_qdrant_client
        store._collection_ensured = True
        
        # Mock scroll result returning 1 point
        mock_qdrant_client.scroll.return_value = ([MagicMock()], None)
        
        assert store.check_duplicate("hash123") is True
    
    def test_check_duplicate_false(self, mock_qdrant_client):
        """Test duplicate check returns False."""
        store = HybridVectorStore()
        store._client = mock_qdrant_client
        store._collection_ensured = True
        
        # Mock scroll result returning empty list
        mock_qdrant_client.scroll.return_value = ([], None)
        
        assert store.check_duplicate("hash123") is False

    def test_search_hybrid(self, mock_qdrant_client):
        """Test hybrid search call."""
        store = HybridVectorStore()
        store._client = mock_qdrant_client
        store._collection_ensured = True
        
        # Mock points result
        mock_point = MagicMock()
        mock_point.id = "id1"
        mock_point.payload = {"content": "content1", "meta": "data"}
        mock_point.score = 0.9
        
        mock_search_result = MagicMock()
        mock_search_result.points = [mock_point]
        mock_qdrant_client.query_points.return_value = mock_search_result
        
        results = store.search_hybrid(
            dense_vector=[0.1]*1024,
            sparse_vector={"indices": [1], "values": [0.1]},
            top_k=5
        )
        
        mock_qdrant_client.query_points.assert_called_once()
        assert len(results) == 1
        assert results[0]["content"] == "content1"
