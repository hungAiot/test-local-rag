"""Agent state definition for LangGraph."""
from typing import TypedDict, List, Optional, Literal


class AgentState(TypedDict):
    """State that flows through the LangGraph agent.
    
    This state is passed between nodes and updated as the agent processes.
    """
    
    # Input
    question: str
    session_id: str
    access_level: str  # "public", "internal", "admin"
    
    # Contextualization
    chat_history: str
    rewritten_question: str
    
    # Routing
    route: Literal["vectorstore", "websearch", "hybrid"]
    route_reasoning: str
    
    # Retrieval
    documents: List[dict]  # Retrieved docs with content, score, metadata
    web_results: List[dict]  # Web search results
    
    # Grading
    is_relevant: bool
    grader_reasoning: str
    retry_count: int
    
    # Generation
    answer: str
    citations: List[str]
