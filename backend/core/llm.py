"""Shared LLM and embedding instances for performance."""
from functools import lru_cache
from typing import Tuple, Dict, Any, List
from concurrent.futures import ThreadPoolExecutor

from langchain_ollama import OllamaLLM

from .config import config


# Lazy-loaded singleton instances
_llm_instance = None
_fast_llm_instance = None
_bge_model = None

# Thread pool for parallel embedding
_executor = None


def get_llm() -> OllamaLLM:
    """Get the main LLM instance (singleton).
    
    Uses temperature=0.1 for balanced creativity.
    """
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = OllamaLLM(
            model=config.llm_model,
            base_url=config.ollama_base_url,
            temperature=0.1,
            num_ctx=4096,  # Context window
            num_predict=512,  # Reduced to prevent long outputs 
            stop=["<|im_end|>", "<|im_start|>"],  # Stop tokens for Qwen chat format
        )
    return _llm_instance


def get_fast_llm() -> OllamaLLM:
    """Get a fast LLM instance for quick tasks (singleton).
    
    Uses temperature=0 for deterministic outputs (routing, grading).
    """
    global _fast_llm_instance
    if _fast_llm_instance is None:
        _fast_llm_instance = OllamaLLM(
            model=config.llm_model,
            base_url=config.ollama_base_url,
            temperature=0,
            num_ctx=2048,  # Smaller context for faster processing
            num_predict=256,  # Shorter outputs for routing/grading
        )
    return _fast_llm_instance


def get_bge_model():
    """Lazy load BGE-M3 model (singleton).
    
    Note: First call downloads the model from HuggingFace (~1.5GB).
    """
    global _bge_model
    if _bge_model is None:
        try:
            from FlagEmbedding import BGEM3FlagModel
            _bge_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
        except ImportError:
            raise RuntimeError(
                "FlagEmbedding not installed. Run: pip install FlagEmbedding"
            )
    return _bge_model


def get_embeddings(text: str) -> Tuple[list, Dict[str, Any]]:
    """Get both dense and sparse embeddings from BGE-M3.
    
    Args:
        text: Text to embed
        
    Returns:
        Tuple of (dense_vector, sparse_vector_dict)
    """
    model = get_bge_model()
    output = model.encode(
        [text],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False
    )
    
    dense = output['dense_vecs'][0].tolist()
    
    # Convert sparse to indices/values format for Qdrant
    sparse_dict = output['lexical_weights'][0]
    sparse = {
        "indices": [int(k) for k in sparse_dict.keys()],
        "values": list(sparse_dict.values())
    }
    
    return dense, sparse


def get_batch_embeddings(texts: List[str]) -> Tuple[List[list], List[Dict[str, Any]]]:
    """Get embeddings for multiple texts in one batch (much faster for uploads).
    
    Args:
        texts: List of texts to embed
        
    Returns:
        Tuple of (list of dense vectors, list of sparse vector dicts)
    """
    if not texts:
        return [], []
    
    model = get_bge_model()
    
    # Encode all texts in one batch
    output = model.encode(
        texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
        batch_size=32  # Process 32 texts at a time for memory efficiency
    )
    
    dense_vectors = [vec.tolist() for vec in output['dense_vecs']]
    
    sparse_vectors = []
    for sparse_dict in output['lexical_weights']:
        sparse_vectors.append({
            "indices": [int(k) for k in sparse_dict.keys()],
            "values": list(sparse_dict.values())
        })
    
    return dense_vectors, sparse_vectors


def reset_llm_instances():
    """Reset LLM instances (useful for testing or config changes)."""
    global _llm_instance, _fast_llm_instance, _bge_model
    _llm_instance = None
    _fast_llm_instance = None
    _bge_model = None


# Simple in-memory cache for repeated queries (within same session)
_embedding_cache: Dict[str, Tuple[list, Dict[str, Any]]] = {}
MAX_CACHE_SIZE = 100


def get_embeddings_cached(text: str) -> Tuple[list, Dict[str, Any]]:
    """Get embeddings with simple caching for repeated queries.
    
    Args:
        text: Text to embed
        
    Returns:
        Tuple of (dense_vector, sparse_vector_dict)
    """
    # Normalize key
    cache_key = text.strip().lower()[:500]  # Limit key size
    
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]
    
    result = get_embeddings(text)
    
    # Add to cache (with size limit)
    if len(_embedding_cache) >= MAX_CACHE_SIZE:
        # Remove oldest entry (simple FIFO)
        oldest_key = next(iter(_embedding_cache))
        del _embedding_cache[oldest_key]
    
    _embedding_cache[cache_key] = result
    return result
