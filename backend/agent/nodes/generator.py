"""Generator node - creates final answer with citations."""
import re
from typing import List
import asyncio
from datetime import datetime

from ..state import AgentState

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import json
from core.llm import get_llm, get_fast_llm
from core.memory import chat_memory
from prompts import ADMIN_PERSONA, GENERATOR_TEMPLATE, NO_INFO_RESPONSE, LLM_CONFIDENCE_PROMPT, LLM_FALLBACK_PROMPT


async def generator(state: AgentState) -> dict:
    """Generate the final answer with mandatory citations.
    
    Uses the admin persona prompt and enforces citation format.
    
    Args:
        state: Current agent state with graded documents
        
    Returns:
        Updated state dict with answer and citations
    """
    # Build context from documents and web results
    context_parts = []
    
    for i, doc in enumerate(state.get("documents", [])[:5], 1):  # Limit to 5
        source = doc.get("metadata", {}).get("source", "Tài liệu nội bộ")
        page = doc.get("metadata", {}).get("page", "")
        page_str = f" - Trang {page}" if page else ""
        context_parts.append(f"[Đoạn {i} - Nguồn: {source}{page_str}]\n{doc['content']}")
    
    offset = len(context_parts)
    for i, result in enumerate(state.get("web_results", [])[:3], 1):  # Limit to 3
        if result.get("engine") != "error":
            context_parts.append(f"[Đoạn {offset + i} - Nguồn: {result['url']}]\n{result['title']}: {result['content']}")
    
    context = "\n\n".join(context_parts) if context_parts else "Không có ngữ cảnh."
    
    # Generate answer using shared LLM
    llm = get_llm()
    
    prompt = GENERATOR_TEMPLATE.format(
        system_prompt=ADMIN_PERSONA,
        current_date=datetime.now().strftime("%d/%m/%Y"),
        chat_history=state.get("chat_history", "Chưa có"),
        context=context,
        question=state["rewritten_question"]
    )
    
    try:
        answer = await llm.ainvoke(prompt)
        answer = answer.strip()
    except Exception as e:
        answer = f"Đã xảy ra lỗi khi xử lý câu hỏi: {str(e)}"
    
    # Extract citations from answer
    citations = extract_citations(answer)
    
    # Save to chat history (with error handling)
    try:
        # Run sync DB operations in thread
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: _save_history(
                state["session_id"],
                state["question"],
                answer,
                {"citations": citations}
            )
        )
    except Exception:
        pass  # Don't fail if Redis is unavailable
    
    return {
        **state,
        "answer": answer,
        "citations": citations
    }


async def generate_no_info(state: AgentState) -> dict:
    """Generate response when no relevant information was found.
    
    Args:
        state: Current agent state
        
    Returns:
        State dict with no_info response
    """
    answer = NO_INFO_RESPONSE
    
    # Save to chat history (with error handling)
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: _save_history(
                state["session_id"],
                state["question"],
                answer
            )
        )
    except Exception:
        pass
    
    return {
        **state,
        "answer": answer,
        "citations": []
    }


def _save_history(session_id: str, user_msg: str, ai_msg: str, metadata: dict = None):
    """Helper to save history synchronously."""
    chat_memory.save_message(
        session_id=session_id,
        role="user",
        content=user_msg
    )
    chat_memory.save_message(
        session_id=session_id,
        role="assistant",
        content=ai_msg,
        metadata=metadata
    )


def extract_citations(text: str) -> List[str]:
    """Extract citations from generated text.
    
    Looks for patterns like [Nguồn: ...] in the text.
    
    Args:
        text: Generated answer text
        
    Returns:
        List of unique citations found
    """
    pattern = r'\[Nguồn:\s*([^\]]+)\]'
    matches = re.findall(pattern, text)
    
    # Remove duplicates while preserving order
    seen = set()
    citations = []
    for match in matches:
        if match not in seen:
            seen.add(match)
            citations.append(match)
    
    return citations


# Confidence threshold for LLM fallback answers
LLM_CONFIDENCE_THRESHOLD = 0.7


async def generate_llm_fallback(state: AgentState) -> dict:
    """Generate answer from LLM knowledge with confidence validation.
    
    This is called when vectorstore has no relevant docs. The LLM will:
    1. Generate an answer from its parametric knowledge
    2. Self-evaluate confidence score
    3. Only return answer if confidence >= threshold
    
    Args:
        state: Current agent state
        
    Returns:
        State dict with answer (if confident) or incremented retry (if not)
    """
    llm = get_llm()
    fast_llm = get_fast_llm()
    question = state["rewritten_question"]
    
    try:
        # Step 1: Generate draft answer from LLM knowledge
        draft_prompt = LLM_FALLBACK_PROMPT.format(question=question)
        draft_answer = await llm.ainvoke(draft_prompt)
        draft_answer = draft_answer.strip()
        
        # Step 2: Grade confidence of the answer
        grade_prompt = LLM_CONFIDENCE_PROMPT.format(
            question=question,
            answer=draft_answer
        )
        grade_result = await fast_llm.ainvoke(grade_prompt)
        grade_result = grade_result.strip()
        
        # Parse confidence score
        if "```" in grade_result:
            grade_result = grade_result.split("```")[1]
            if grade_result.startswith("json"):
                grade_result = grade_result[4:]
        
        grade = json.loads(grade_result)
        confidence = float(grade.get("confidence", 0))
        reasoning = grade.get("reasoning", "")
        
    except (json.JSONDecodeError, KeyError, ValueError, Exception):
        # If grading fails, be conservative and don't use LLM answer
        confidence = 0.5
        reasoning = "Không thể đánh giá độ tin cậy"
        draft_answer = ""
    
    # Step 3: Decide based on confidence
    if confidence >= LLM_CONFIDENCE_THRESHOLD and draft_answer:
        # Add disclaimer to answer
        answer = draft_answer + "\n\n[Lưu ý: Thông tin trên là kiến thức AI tổng hợp, không phải từ tài liệu nội bộ. Độ tin cậy: {:.0%}]".format(confidence)
        
        # Save to chat history
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: _save_history(
                    state["session_id"],
                    state["question"],
                    answer,
                    {"citations": ["Kiến thức AI"], "confidence": confidence}
                )
            )
        except Exception:
            pass
        
        return {
            **state,
            "answer": answer,
            "citations": ["Kiến thức AI tổng hợp"],
            "is_relevant": True  # Mark as relevant so we don't retry
        }
    else:
        # Not confident enough, trigger retry with hybrid search
        return {
            **state,
            "is_relevant": False,
            "retry_count": state.get("retry_count", 0) + 1,
            "grader_reasoning": f"LLM không đủ tin cậy ({confidence:.0%}): {reasoning}"
        }

