"""Retrieval node - fetches from vector store and/or web search."""
from typing import List, Dict, Any

import httpx
import asyncio

from ..state import AgentState

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from core.config import config
from core.vector_store import vector_store
from core.llm import get_embeddings_cached


async def retrieve_vectorstore(state: AgentState) -> dict:
    """Retrieve relevant documents from Qdrant vector store.
    
    Uses hybrid search (dense + sparse) for better accuracy.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state dict with documents
    """
    query = state["rewritten_question"]
    access_level = state.get("access_level", "public")
    
    try:
        # Get hybrid embeddings from shared instance
        # Run in executor to avoid blocking the event loop (embedding generation is CPU heavy)
        loop = asyncio.get_running_loop()
        dense_vec, sparse_vec = await loop.run_in_executor(
            None, 
            get_embeddings_cached, 
            query
        )
        
        # Search with hybrid
        # Wrap sync vector store call in thread to avoid blocking loop if it's sync
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None,
            lambda: vector_store.search_hybrid(
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                top_k=config.top_k,
                access_level=access_level
            )
        )
    except Exception as e:
        results = [{
            "id": "error",
            "content": f"Lỗi tìm kiếm vector: {str(e)}",
            "score": 0,
            "metadata": {"source": "error"}
        }]
    
    return {
        **state,
        "documents": results,
        "retry_count": state.get("retry_count", 0)
    }


async def retrieve_websearch(state: AgentState) -> dict:
    """Retrieve information from SearXNG web search.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state dict with web_results
    """
    query = state["rewritten_question"]
    
    try:
        # Query SearXNG API
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{config.searxng_url}/search",
                params={
                    "q": query,
                    "format": "json",
                    "language": "vi",
                    "categories": "general",
                    "engines": "google,bing,duckduckgo"
                }
            )
            response.raise_for_status()
            
            data = response.json()
            results = data.get("results", [])[:5]  # Top 5 results
            
            web_results = [
                {
                    "title": r.get("title", ""),
                    "content": r.get("content", ""),
                    "url": r.get("url", ""),
                    "engine": r.get("engine", "unknown")
                }
                for r in results
            ]
        
    except httpx.TimeoutException:
        web_results = [{
            "title": "Timeout",
            "content": "Tìm kiếm web bị timeout. Vui lòng thử lại.",
            "url": "",
            "engine": "error"
        }]
    except Exception as e:
        web_results = [{
            "title": "Lỗi tìm kiếm",
            "content": f"Không thể tìm kiếm web: {str(e)}",
            "url": "",
            "engine": "error"
        }]
    
    return {
        **state,
        "web_results": web_results,
        "retry_count": state.get("retry_count", 0)
    }


async def retrieve_hybrid(state: AgentState) -> dict:
    """Retrieve from both vector store and web search.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state dict with both documents and web_results
    """
    # Execute in parallel
    results = await asyncio.gather(
        retrieve_vectorstore(state),
        retrieve_websearch(state)
    )
    
    # Merge results
    vector_state = results[0]
    web_state = results[1]
    
    return {
        **state,
        "documents": vector_state.get("documents", []),
        "web_results": web_state.get("web_results", []),
        "retry_count": state.get("retry_count", 0)
    }
