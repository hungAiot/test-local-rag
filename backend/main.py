"""FastAPI backend for Agentic RAG system."""
import os
import shutil
import uuid
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core import config, get_file_hash, process_file, vector_store, chat_memory, get_embeddings
from agent import run_agent


app = FastAPI(
    title="Trợ lý Tra cứu Hành chính Agentic",
    description="Self-hosted RAG system with LangGraph agent",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# Request/Response Models
# ============================================

class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    access_level: Optional[str] = "public"


class ChatResponse(BaseModel):
    answer: str
    citations: list
    route: str
    route_reasoning: str
    session_id: str


class UploadResponse(BaseModel):
    status: str
    message: str
    chunks: Optional[int] = None
    file_hash: Optional[str] = None


class DocumentInfo(BaseModel):
    file_hash: str
    source: str
    access_level: str
    chunk_count: int


# ============================================
# API Endpoints
# ============================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "components": {
            "vector_store": "connected",
            "redis": "connected"
        }
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint using the LangGraph agent.
    
    The agent will:
    1. Contextualize the question (resolve pronouns)
    2. Route to appropriate data source (vector/web/both)
    3. Retrieve and grade documents
    4. Generate answer with citations
    """
    # Generate session ID if not provided
    session_id = request.session_id or str(uuid.uuid4())
    
    try:
        result = await run_agent(
            question=request.query,
            session_id=session_id,
            access_level=request.access_level
        )
        
        return ChatResponse(
            answer=result["answer"],
            citations=result["citations"],
            route=result["route"],
            route_reasoning=result["route_reasoning"],
            session_id=session_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    access_level: str = Form(default="public")
):
    """
    Upload and process a document (PDF or DOCX).
    
    Features:
    - Deduplication via SHA256 hash
    - Hybrid embedding (dense + sparse)
    - Metadata storage for filtering
    """
    # Validate file type
    filename = file.filename.lower()
    if not (filename.endswith(".pdf") or filename.endswith(".docx")):
        return UploadResponse(
            status="error",
            message="Chỉ hỗ trợ file PDF và DOCX"
        )
    
    try:
        # Read file content
        content = await file.read()
        file_hash = get_file_hash(content)
        
        # Check for duplicate
        # check_duplicate is fast (IO bound), but good to be safe if connection is slow
        from fastapi.concurrency import run_in_threadpool
        is_duplicate = await run_in_threadpool(vector_store.check_duplicate, file_hash)
        
        if is_duplicate:
            return UploadResponse(
                status="error",
                message="❌ Tài liệu này đã tồn tại trong hệ thống.",
                file_hash=file_hash
            )
        
        # Save to temp file for processing
        os.makedirs(config.upload_dir, exist_ok=True)
        temp_path = os.path.join(config.upload_dir, f"{file_hash}_{file.filename}")
        
        # File IO is blocking, do it in thread
        def save_file():
            with open(temp_path, "wb") as f:
                f.write(content)
        await run_in_threadpool(save_file)
        
        # Process file (CPU bound)
        chunks, metadata = await run_in_threadpool(
            process_file,
            file_path=temp_path,
            file_hash=file_hash,
            source_name=file.filename,
            access_level=access_level
        )

        if not chunks:
            # Cleanup temp file
            await run_in_threadpool(os.remove, temp_path)
            
            return UploadResponse(
                status="error",
                message="⚠️ Không tìm thấy văn bản trong file. Có thể đây là file scan (ảnh)? Hệ thống hiện chưa hỗ trợ OCR."
            )
        
        # Generate embeddings in batch (Heavy CPU bound)
        from core import get_batch_embeddings
        texts = [chunk.page_content for chunk in chunks]
        
        # Chunk the embedding generation to allow other requests to interleave (if needed)
        # But here we just offload the whole batch to thread
        dense_vectors, sparse_vectors = await run_in_threadpool(get_batch_embeddings, texts)
        
        # Add to vector store (Network/IO bound)
        await run_in_threadpool(
            vector_store.add_documents,
            documents=chunks,
            dense_vectors=dense_vectors,
            sparse_vectors=sparse_vectors
        )
        
        # Cleanup temp file
        await run_in_threadpool(os.remove, temp_path)
        
        return UploadResponse(
            status="success",
            message=f"✅ Đã nạp thành công {len(chunks)} đoạn văn!",
            chunks=len(chunks),
            file_hash=file_hash
        )
        
    except Exception as e:
        # Try to cleanup if failed
        if 'temp_path' in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
            
        return UploadResponse(
            status="error",
            message=f"Lỗi xử lý file (Timeout hoặc lỗi hệ thống check logs): {str(e)}"
        )


@app.get("/history/{session_id}")
async def get_chat_history(session_id: str, last_n: int = 10):
    """Get chat history for a session."""
    history = chat_memory.get_history(session_id, last_n)
    return {"session_id": session_id, "messages": history}


@app.delete("/history/{session_id}")
async def clear_chat_history(session_id: str):
    """Clear chat history for a session."""
    success = chat_memory.clear_history(session_id)
    return {"success": success, "session_id": session_id}


@app.get("/documents/stats")
async def get_document_stats():
    """Get vector store statistics."""
    stats = vector_store.get_stats()
    return stats


@app.delete("/documents/{file_hash}")
async def delete_document(file_hash: str):
    """Delete a document by its hash."""
    success = vector_store.delete_by_hash(file_hash)
    if success:
        return {"status": "success", "message": f"Đã xóa tài liệu {file_hash}"}
    return {"status": "error", "message": "Không tìm thấy tài liệu"}


# ============================================
# Startup
# ============================================

@app.on_event("startup")
async def startup_event():
    """Initialize connections on startup."""
    print("🚀 Agentic RAG Backend starting...")
    print(f"   - Ollama: {config.ollama_base_url}")
    print(f"   - Qdrant: {config.qdrant_url}")
    print(f"   - Redis: {config.redis_url}")
    print(f"   - SearXNG: {config.searxng_url}")