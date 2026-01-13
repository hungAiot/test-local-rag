"""LangGraph state machine for the Agentic RAG system."""
from langgraph.graph import StateGraph, END

from .state import AgentState
from .nodes import (
    contextualize,
    router,
    get_route,
    retrieve_vectorstore,
    retrieve_websearch,
    retrieve_hybrid,
    grader,
    should_generate,
    increment_retry,
    generator,
    generate_no_info,
    generate_llm_fallback
)


def create_agent_graph() -> StateGraph:
    """Create the LangGraph agent workflow.
    
    Flow:
    1. contextualize: Rewrite question using chat history
    2. router: Decide which data source(s) to use
    3. retrieval: Fetch from vectorstore/websearch/both
    4. grader: Check if documents are relevant
    5. generator: Generate answer (or retry/no_info)
    
    Returns:
        Compiled StateGraph ready for invocation
    """
    # Initialize graph with state schema
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("contextualize", contextualize)
    workflow.add_node("router", router)
    workflow.add_node("retrieve_vectorstore", retrieve_vectorstore)
    workflow.add_node("retrieve_websearch", retrieve_websearch)
    workflow.add_node("retrieve_hybrid", retrieve_hybrid)
    workflow.add_node("grader", grader)
    workflow.add_node("generator", generator)
    workflow.add_node("generate_no_info", generate_no_info)
    workflow.add_node("generate_llm_fallback", generate_llm_fallback)
    workflow.add_node("increment_retry", increment_retry)
    
    # Set entry point
    workflow.set_entry_point("contextualize")
    
    # Define edges
    workflow.add_edge("contextualize", "router")
    
    # Conditional routing based on router decision
    workflow.add_conditional_edges(
        "router",
        get_route,
        {
            "vectorstore": "retrieve_vectorstore",
            "websearch": "retrieve_websearch",
            "hybrid": "retrieve_hybrid"
        }
    )
    
    # All retrieval paths lead to grader
    workflow.add_edge("retrieve_vectorstore", "grader")
    workflow.add_edge("retrieve_websearch", "grader")
    workflow.add_edge("retrieve_hybrid", "grader")
    
    # Conditional edges after grading
    workflow.add_conditional_edges(
        "grader",
        should_generate,
        {
            "generate": "generator",
            "retry": "increment_retry",
            "llm_fallback": "generate_llm_fallback",
            "no_info": "generate_no_info"
        }
    )
    
    # Retry loops back to retrieval (based on original route)
    # For simplicity, retry goes to hybrid for broader coverage
    workflow.add_edge("increment_retry", "retrieve_hybrid")
    
    # End states
    workflow.add_edge("generator", END)
    workflow.add_edge("generate_no_info", END)
    
    # LLM fallback: if confident -> END, if not -> goes back to grader via retry
    # The generate_llm_fallback function handles the logic internally
    # If confident, is_relevant=True means we're done
    # If not confident, retry_count is incremented, and we route back through grader
    workflow.add_conditional_edges(
        "generate_llm_fallback",
        lambda s: "end" if s.get("is_relevant", False) else "retry",
        {
            "end": END,
            "retry": "increment_retry"
        }
    )
    
    return workflow.compile()


# Singleton compiled graph
agent_graph = create_agent_graph()


async def run_agent(
    question: str,
    session_id: str,
    access_level: str = "public"
) -> dict:
    """Run the agent on a question.
    
    Args:
        question: User's question
        session_id: Unique session identifier for chat history
        access_level: Access control level ("public", "internal", "admin")
        
    Returns:
        Dict with answer, citations, route, and other metadata
    """
    initial_state = {
        "question": question,
        "session_id": session_id,
        "access_level": access_level,
        "chat_history": "",
        "rewritten_question": "",
        "route": "vectorstore",
        "route_reasoning": "",
        "documents": [],
        "web_results": [],
        "is_relevant": False,
        "grader_reasoning": "",
        "retry_count": 0,
        "answer": "",
        "citations": []
    }
    
    final_state = await agent_graph.ainvoke(initial_state)
    
    return {
        "answer": final_state["answer"],
        "citations": final_state["citations"],
        "route": final_state["route"],
        "route_reasoning": final_state["route_reasoning"],
        "is_relevant": final_state["is_relevant"],
        "rewritten_question": final_state["rewritten_question"]
    }
