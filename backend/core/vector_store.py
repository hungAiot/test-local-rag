"""Qdrant vector store with Hybrid Search (Dense + Sparse) - Lazy Loading."""
import uuid
from typing import List, Optional, Dict, Any

from langchain_core.documents import Document

from .config import config


class HybridVectorStore:
    """Qdrant vector store with hybrid search (dense + sparse vectors).
    
    Uses lazy loading to prevent startup crashes when Qdrant is unavailable.
    """
    
    def __init__(
        self,
        url: str = None,
        collection_name: str = None,
        dense_dim: int = 1024  # BGE-M3 dense dimension
    ):
        self.url = url or config.qdrant_url
        self.collection_name = collection_name or config.qdrant_collection
        self.dense_dim = dense_dim
        self._client = None
        self._collection_ensured = False
    
    @property
    def client(self):
        """Lazy-loaded Qdrant client."""
        if self._client is None:
            from qdrant_client import QdrantClient
            try:
                self._client = QdrantClient(
                    url=self.url,
                    timeout=10
                )
            except Exception as e:
                raise ConnectionError(f"Cannot connect to Qdrant at {self.url}: {e}")
        
        # Ensure collection exists on first access
        if not self._collection_ensured:
            self._ensure_collection()
            self._collection_ensured = True
        
        return self._client
    
    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        from qdrant_client.http import models
        from qdrant_client.http.models import (
            Distance, VectorParams, SparseVectorParams
        )
        
        try:
            collections = self._client.get_collections().collections
            exists = any(c.name == self.collection_name for c in collections)
            
            if not exists:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "dense": VectorParams(
                            size=self.dense_dim,
                            distance=Distance.COSINE
                        )
                    },
                    sparse_vectors_config={
                        "sparse": SparseVectorParams(
                            modifier=models.Modifier.IDF
                        )
                    }
                )
                # Create payload indexes for filtering
                self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="file_hash",
                    field_schema="keyword"
                )
                self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="access_level",
                    field_schema="keyword"
                )
        except Exception as e:
            print(f"Warning: Could not ensure collection: {e}")
    
    def check_duplicate(self, file_hash: str) -> bool:
        """Check if a file with this hash already exists.
        
        Args:
            file_hash: SHA256 hash of file content
            
        Returns:
            True if duplicate exists
        """
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue
        
        try:
            result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="file_hash", match=MatchValue(value=file_hash))]
                ),
                limit=1
            )
            return len(result[0]) > 0
        except Exception:
            return False
    
    def add_documents(
        self,
        documents: List[Document],
        dense_vectors: List[List[float]],
        sparse_vectors: List[Dict[str, Any]]
    ) -> List[str]:
        """Add documents with both dense and sparse vectors.
        
        Args:
            documents: List of LangChain documents
            dense_vectors: Dense embeddings (1024-dim from BGE-M3)
            sparse_vectors: Sparse vectors with indices and values
            
        Returns:
            List of generated point IDs
        """
        from qdrant_client.http.models import PointStruct, SparseVector
        
        points = []
        ids = []
        
        for doc, dense_vec, sparse_vec in zip(documents, dense_vectors, sparse_vectors):
            point_id = str(uuid.uuid4())
            ids.append(point_id)
            
            points.append(PointStruct(
                id=point_id,
                vector={
                    "dense": dense_vec,
                    "sparse": SparseVector(
                        indices=sparse_vec["indices"],
                        values=sparse_vec["values"]
                    )
                },
                payload={
                    "content": doc.page_content,
                    **doc.metadata
                }
            ))
        
        # Batch upsert for better performance
        BATCH_SIZE = 100
        for i in range(0, len(points), BATCH_SIZE):
            batch = points[i:i + BATCH_SIZE]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
        
        return ids
    
    def search_hybrid(
        self,
        dense_vector: List[float],
        sparse_vector: Dict[str, Any],
        top_k: int = None,
        access_level: Optional[str] = None,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3
    ) -> List[Dict[str, Any]]:
        """Hybrid search combining dense and sparse vectors.
        
        Args:
            dense_vector: Query dense embedding
            sparse_vector: Query sparse vector
            top_k: Number of results
            access_level: User's access level (determines which docs they can see)
            dense_weight: Weight for dense search (default 0.7)
            sparse_weight: Weight for sparse search (default 0.3)
            
        Returns:
            List of search results with content and metadata
        """
        from qdrant_client.http import models
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue, SparseVector
        
        top_k = top_k or config.top_k
        
        # Role hierarchy: admin > internal > public
        # Each role can see documents at or below their level
        ROLE_HIERARCHY = {
            "admin": ["public", "internal", "admin"],
            "internal": ["public", "internal"],
            "public": ["public"]
        }
        
        # Build filter based on role hierarchy
        filter_conditions = None
        if access_level:
            allowed_levels = ROLE_HIERARCHY.get(access_level, ["public"])
            filter_conditions = Filter(
                should=[  # OR logic - match any of the allowed levels
                    FieldCondition(key="access_level", match=MatchValue(value=level))
                    for level in allowed_levels
                ]
            )
        
        try:
            # Perform hybrid search using query
            results = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using="dense",
                        limit=top_k * 2
                    ),
                    models.Prefetch(
                        query=SparseVector(
                            indices=sparse_vector["indices"],
                            values=sparse_vector["values"]
                        ),
                        using="sparse",
                        limit=top_k * 2
                    )
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                query_filter=filter_conditions
            )
            
            return [
                {
                    "id": point.id,
                    "content": point.payload.get("content", ""),
                    "score": point.score,
                    "metadata": {
                        k: v for k, v in point.payload.items() if k != "content"
                    }
                }
                for point in results.points
            ]
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def delete_by_hash(self, file_hash: str) -> bool:
        """Delete all documents with a specific file hash.
        
        Args:
            file_hash: SHA256 hash of file to delete
            
        Returns:
            True if deleted successfully
        """
        from qdrant_client.http import models
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue
        
        try:
            result = self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="file_hash", match=MatchValue(value=file_hash))]
                    )
                )
            )
            return result.status == "completed"
        except Exception:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "total_points": info.points_count,
                "vectors_count": info.vectors_count,
                "indexed_vectors": info.indexed_vectors_count
            }
        except Exception:
            return {"total_points": 0, "vectors_count": 0, "indexed_vectors": 0}


# Lazy singleton instance
_vector_store = None


def get_vector_store() -> HybridVectorStore:
    """Get or create vector store singleton."""
    global _vector_store
    if _vector_store is None:
        _vector_store = HybridVectorStore()
    return _vector_store


# For backward compatibility
vector_store = HybridVectorStore()
