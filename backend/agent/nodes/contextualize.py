"""Contextualize node - rewrites query using chat history."""
from ..state import AgentState

import sys
import os
# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from core.config import config
from core.memory import chat_memory
from core.llm import get_fast_llm
from prompts import CONTEXTUALIZE_PROMPT


async def contextualize(state: AgentState) -> dict:
    """Rewrite the question to be self-contained using chat history.
    
    Handles pronouns like "nó", "cái đó", "văn bản trên" by replacing
    them with actual nouns from conversation context.
    
    Args:
        state: Current agent state with question and session_id
        
    Returns:
        Updated state dict with rewritten_question and chat_history
    """
    # Get chat history from Redis (sync call)
    import asyncio
    
    try:
        # Wrap sync call in executor
        loop = asyncio.get_running_loop()
        chat_history = await loop.run_in_executor(
            None,
            lambda: chat_memory.get_formatted_history(
                session_id=state["session_id"],
                last_n=5
            )
        )
    except Exception:
        chat_history = "Chưa có lịch sử trò chuyện."
    
    # If no history, no need to rewrite
    if chat_history == "Chưa có lịch sử trò chuyện.":
        return {
            **state,
            "chat_history": chat_history,
            "rewritten_question": state["question"]
        }
    
    # Use shared LLM instance
    llm = get_fast_llm()
    
    prompt = CONTEXTUALIZE_PROMPT.format(
        chat_history=chat_history,
        question=state["question"]
    )
    
    try:
        rewritten = await llm.ainvoke(prompt)
        rewritten = rewritten.strip()
    except Exception:
        # Fallback to original question if LLM fails
        rewritten = state["question"]
    
    return {
        **state,
        "chat_history": chat_history,
        "rewritten_question": rewritten
    }
