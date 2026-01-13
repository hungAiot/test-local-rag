"""Grader node - evaluates relevance of retrieved documents."""
import json
from typing import Literal

from ..state import AgentState

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from core.llm import get_fast_llm
from prompts import GRADER_PROMPT


MAX_RETRIES = 2


async def grader(state: AgentState) -> dict:
    """Evaluate if retrieved documents are relevant to the question.
    
    This is the anti-hallucination checkpoint. If documents don't contain
    relevant information, the agent can retry search or admit "don't know".
    
    Args:
        state: Current agent state with documents/web_results
        
    Returns:
        Updated state dict with is_relevant and grader_reasoning
    """
    # Combine documents and web results for grading
    all_docs = []
    
    for doc in state.get("documents", []):
        source = doc.get("metadata", {}).get("source", "Tài liệu nội bộ")
        all_docs.append(f"[Nguồn: {source}]\n{doc['content']}")
    
    for result in state.get("web_results", []):
        if result.get("engine") != "error":
            all_docs.append(f"[Nguồn: {result['url']}]\n{result['title']}: {result['content']}")
    
    if not all_docs:
        return {
            **state,
            "is_relevant": False,
            "grader_reasoning": "Không tìm thấy tài liệu nào"
        }
    
    documents_text = "\n\n---\n\n".join(all_docs[:10])  # Limit to avoid token overflow
    
    llm = get_fast_llm()
    
    prompt = GRADER_PROMPT.format(
        question=state["rewritten_question"],
        documents=documents_text
    )
    
    try:
        response = await llm.ainvoke(prompt)
        response = response.strip()
        
        # Parse JSON response
        if "```" in response:
            response = response.split("```")[1]
            if response.startswith("json"):
                response = response[4:]
        
        result = json.loads(response)
        is_relevant = result.get("relevant", False)
        reasoning = result.get("reasoning", "")
        
    except (json.JSONDecodeError, KeyError, Exception):
        # Default to relevant if parsing fails (let generator decide)
        is_relevant = True
        reasoning = "Không thể phân tích, cho phép tiếp tục"
    
    return {
        **state,
        "is_relevant": is_relevant,
        "grader_reasoning": reasoning
    }


def should_generate(state: AgentState) -> Literal["generate", "retry", "llm_fallback", "no_info"]:
    """Conditional edge function for LangGraph.
    
    Returns:
        - "generate": Documents are relevant, proceed to answer
        - "llm_fallback": No docs found, try LLM knowledge with confidence check
        - "retry": Not relevant but retries available, search again
        - "no_info": Not relevant and max retries reached, admit don't know
    """
    if state["is_relevant"]:
        return "generate"
    
    retry_count = state.get("retry_count", 0)
    original_route = state.get("route", "vectorstore")
    
    # If vectorstore had no results and this is first attempt, try LLM fallback
    if retry_count == 0 and original_route == "vectorstore":
        return "llm_fallback"
    
    if retry_count < MAX_RETRIES:
        return "retry"
    
    return "no_info"



def increment_retry(state: AgentState) -> dict:
    """Increment retry counter and expand query for better results.
    
    Uses query expansion to try different search terms.
    
    Args:
        state: Current agent state
        
    Returns:
        State dict with incremented retry_count and possibly expanded query
    """
    retry_count = state.get("retry_count", 0) + 1
    
    # Simple query expansion: add context hints
    original_query = state["rewritten_question"]
    
    if retry_count == 1:
        # First retry: add Vietnamese legal context
        expanded_query = f"{original_query} quy định pháp luật Việt Nam"
    else:
        # Second retry: simplify query
        words = original_query.split()
        expanded_query = " ".join(words[:min(len(words), 5)])  # Use first 5 words
    
    return {
        **state,
        "retry_count": retry_count,
        "rewritten_question": expanded_query
    }
