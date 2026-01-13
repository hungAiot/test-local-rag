"""
Integration tests for HybridVectorStore with real Qdrant.

These tests require a running Qdrant instance.
Run with: pytest tests/test_integration_vector_store.py -v -m integration

To skip integration tests: pytest tests/ -v -m "not integration"
"""
import pytest
import time
import os
import uuid


# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration


def qdrant_available():
    """Check if Qdrant is available."""
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=5)
        client.get_collections()
        return True
    except Exception:
        return False


@pytest.fixture
def test_collection_name():
    """Generate unique collection name for each test."""
    return f"test_collection_{int(time.time() * 1000)}"


@pytest.fixture
def vector_store(test_collection_name):
    """Create a HybridVectorStore instance with test collection."""
    from core.vector_store import HybridVectorStore
    
    store = HybridVectorStore(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection_name=test_collection_name
    )
    return store


@pytest.fixture(autouse=True)
def cleanup(vector_store, test_collection_name):
    """Cleanup test collection after each test."""
    yield
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
        client.delete_collection(test_collection_name)
    except Exception:
        pass


@pytest.fixture
def sample_documents():
    """Create sample documents for testing."""
    from langchain_core.documents import Document
    
    return [
        Document(
            page_content="Thủ tục cấp hộ chiếu phổ thông tại Việt Nam.",
            metadata={"source": "doc1.pdf", "page": 1, "file_hash": "hash1", "access_level": "public"}
        ),
        Document(
            page_content="Quy trình xin visa du lịch Mỹ năm 2024.",
            metadata={"source": "doc2.pdf", "page": 1, "file_hash": "hash2", "access_level": "public"}
        ),
        Document(
            page_content="Nội quy công ty về nghỉ phép năm.",
            metadata={"source": "internal.pdf", "page": 1, "file_hash": "hash3", "access_level": "internal"}
        ),
    ]


@pytest.fixture
def mock_embeddings():
    """Create mock embeddings (dense + sparse)."""
    # Dense: 1024-dim vectors (random-ish but consistent)
    dense_vecs = [
        [0.1 + i * 0.001 for _ in range(1024)] for i in range(3)
    ]
    
    # Sparse: token indices and weights
    sparse_vecs = [
        {"indices": [100, 200, 300], "values": [0.5, 0.3, 0.2]},
        {"indices": [150, 250, 350], "values": [0.6, 0.2, 0.2]},
        {"indices": [50, 100, 500], "values": [0.4, 0.4, 0.2]},
    ]
    
    return dense_vecs, sparse_vecs


@pytest.mark.skipif(not qdrant_available(), reason="Qdrant not available")
class TestVectorStoreIntegration:
    """Integration tests for HybridVectorStore with real Qdrant."""

    def test_add_documents(self, vector_store, sample_documents, mock_embeddings):
        """Test adding documents to vector store."""
        dense_vecs, sparse_vecs = mock_embeddings
        
        ids = vector_store.add_documents(
            sample_documents,
            dense_vecs,
            sparse_vecs
        )
        
        assert len(ids) == 3
        # IDs should be valid UUIDs
        for id_ in ids:
            uuid.UUID(id_)  # Raises if invalid

    def test_search_hybrid(self, vector_store, sample_documents, mock_embeddings):
        """Test hybrid search."""
        dense_vecs, sparse_vecs = mock_embeddings
        
        # Add documents
        vector_store.add_documents(sample_documents, dense_vecs, sparse_vecs)
        
        # Search (use first document's embedding)
        results = vector_store.search_hybrid(
            dense_vector=dense_vecs[0],
            sparse_vector=sparse_vecs[0],
            top_k=5
        )
        
        assert len(results) >= 1
        assert "content" in results[0]
        assert "score" in results[0]
        assert "metadata" in results[0]

    def test_search_with_access_level_filter(self, vector_store, sample_documents, mock_embeddings):
        """Test search with access level filter."""
        dense_vecs, sparse_vecs = mock_embeddings
        
        vector_store.add_documents(sample_documents, dense_vecs, sparse_vecs)
        
        # Search only internal documents
        results = vector_store.search_hybrid(
            dense_vector=dense_vecs[2],
            sparse_vector=sparse_vecs[2],
            top_k=5,
            access_level="internal"
        )
        
        # Should only find internal document
        assert len(results) >= 1
        for result in results:
            assert result["metadata"].get("access_level") == "internal"

    def test_check_duplicate_exists(self, vector_store, sample_documents, mock_embeddings):
        """Test checking for duplicate file hash."""
        dense_vecs, sparse_vecs = mock_embeddings
        
        vector_store.add_documents(sample_documents, dense_vecs, sparse_vecs)
        
        # Check for existing hash
        assert vector_store.check_duplicate("hash1") is True
        assert vector_store.check_duplicate("hash2") is True

    def test_check_duplicate_not_exists(self, vector_store, sample_documents, mock_embeddings):
        """Test checking for non-existent file hash."""
        dense_vecs, sparse_vecs = mock_embeddings
        
        vector_store.add_documents(sample_documents, dense_vecs, sparse_vecs)
        
        # Check for non-existent hash
        assert vector_store.check_duplicate("nonexistent_hash") is False

    def test_delete_by_hash(self, vector_store, sample_documents, mock_embeddings):
        """Test deleting documents by file hash."""
        dense_vecs, sparse_vecs = mock_embeddings
        
        vector_store.add_documents(sample_documents, dense_vecs, sparse_vecs)
        
        # Delete documents with hash1
        result = vector_store.delete_by_hash("hash1")
        
        assert result is True
        assert vector_store.check_duplicate("hash1") is False
        assert vector_store.check_duplicate("hash2") is True  # Other docs still exist

    def test_get_stats(self, vector_store, sample_documents, mock_embeddings):
        """Test getting collection statistics."""
        dense_vecs, sparse_vecs = mock_embeddings
        
        vector_store.add_documents(sample_documents, dense_vecs, sparse_vecs)
        
        stats = vector_store.get_stats()
        
        # Stats should have correct structure (actual count may vary due to async indexing)
        assert "total_points" in stats
        assert "vectors_count" in stats
        assert "indexed_vectors" in stats

    def test_batch_add_documents(self, vector_store, mock_embeddings):
        """Test adding large batch of documents (tests batching logic)."""
        from langchain_core.documents import Document
        
        # Create 150 documents (more than batch size of 100)
        docs = [
            Document(
                page_content=f"Document content {i}",
                metadata={"source": f"doc{i}.pdf", "file_hash": f"hash_{i}", "access_level": "public"}
            )
            for i in range(150)
        ]
        
        dense_vecs = [[0.1 + i * 0.0001 for _ in range(1024)] for i in range(150)]
        sparse_vecs = [{"indices": [i, i+1], "values": [0.5, 0.5]} for i in range(150)]
        
        ids = vector_store.add_documents(docs, dense_vecs, sparse_vecs)
        
        # Verify all 150 documents were added (IDs returned)
        assert len(ids) == 150
        
        # Verify we can search and find documents
        results = vector_store.search_hybrid(
            dense_vector=dense_vecs[0],
            sparse_vector=sparse_vecs[0],
            top_k=10
        )
        assert len(results) >= 1

    def test_vietnamese_content_search(self, vector_store, mock_embeddings):
        """Test searching Vietnamese content with diacritics."""
        from langchain_core.documents import Document
        
        vietnamese_docs = [
            Document(
                page_content="Quy trình đăng ký kết hôn tại Việt Nam theo quy định mới nhất.",
                metadata={"source": "ketthon.pdf", "file_hash": "vn_hash", "access_level": "public"}
            ),
        ]
        
        dense_vecs = [[0.2 for _ in range(1024)]]
        sparse_vecs = [{"indices": [100, 200], "values": [0.5, 0.5]}]
        
        vector_store.add_documents(vietnamese_docs, dense_vecs, sparse_vecs)
        
        results = vector_store.search_hybrid(
            dense_vector=dense_vecs[0],
            sparse_vector=sparse_vecs[0],
            top_k=1
        )
        
        assert len(results) == 1
        assert "đăng ký kết hôn" in results[0]["content"]

    def test_empty_collection_search(self, vector_store):
        """Test searching empty collection."""
        results = vector_store.search_hybrid(
            dense_vector=[0.1] * 1024,
            sparse_vector={"indices": [1], "values": [0.5]},
            top_k=5
        )
        
        assert results == []

    def test_collection_auto_creation(self, test_collection_name):
        """Test collection is created automatically on first access."""
        from core.vector_store import HybridVectorStore
        from qdrant_client import QdrantClient
        
        store = HybridVectorStore(
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=test_collection_name
        )
        
        # Access client to trigger collection creation
        _ = store.client
        
        # Verify collection exists
        client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
        collections = [c.name for c in client.get_collections().collections]
        
        assert test_collection_name in collections
