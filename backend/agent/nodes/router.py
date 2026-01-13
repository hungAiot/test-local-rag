"""Router node - semantic LLM-based routing decision."""
import json
from typing import Literal

from ..state import AgentState

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from core.llm import get_fast_llm
from prompts import ROUTER_PROMPT


async def router(state: AgentState) -> dict:
    """Route the question to appropriate data source(s) using semantic understanding.
    
    The LLM analyzes the question semantically (not keyword-based) to decide:
    - vectorstore: Legal documents, regulations, internal policies
    - websearch: News, current events, prices, weather
    - hybrid: Needs both legal docs AND current information
    
    Args:
        state: Current agent state with rewritten_question
        
    Returns:
        Updated state dict with route and route_reasoning
    """
    llm = get_fast_llm()
    
    prompt = ROUTER_PROMPT.format(question=state["rewritten_question"])
    
    try:
        response = await llm.ainvoke(prompt)
        response = response.strip()
        
        # Parse JSON response
        # Handle potential markdown code blocks
        if "```" in response:
            response = response.split("```")[1]
            if response.startswith("json"):
                response = response[4:]
        
        result = json.loads(response)
        route = result.get("datasource", "vectorstore")
        reasoning = result.get("reasoning", "")
        
        # Validate route
        if route not in ["vectorstore", "websearch", "hybrid"]:
            route = "vectorstore"
            
    except (json.JSONDecodeError, KeyError, Exception):
        # Default to vectorstore if parsing fails
        route = "vectorstore"
        reasoning = "Không thể phân tích, mặc định dùng vectorstore"
    
    return {
        **state,
        "route": route,
        "route_reasoning": reasoning
    }


def get_route(state: AgentState) -> Literal["vectorstore", "websearch", "hybrid"]:
    """Conditional edge function for LangGraph.
    
    Returns:
        The route decision for graph traversal
    """
    return state["route"]
