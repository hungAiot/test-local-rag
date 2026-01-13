"""Configuration module for the Agentic RAG system."""
import os
from dataclasses import dataclass


@dataclass
class Config:
    """Application configuration loaded from environment variables."""
    
    # Ollama LLM
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    llm_model: str = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct-q4_K_M")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "bge-m3")
    
    # Qdrant Vector DB
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "documents")
    
    # Redis
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379")
    chat_history_ttl: int = int(os.getenv("CHAT_HISTORY_TTL", "86400"))  # 24 hours
    
    # SearXNG
    searxng_url: str = os.getenv("SEARXNG_URL", "http://localhost:8080")
    
    # File processing
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    upload_dir: str = os.getenv("UPLOAD_DIR", "/app/uploads")
    
    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))
    
    # OCR Settings
    ocr_enabled: bool = os.getenv("OCR_ENABLED", "true").lower() == "true"
    ocr_languages: str = os.getenv("OCR_LANGUAGES", "vie+eng")  # Vietnamese + English
    ocr_dpi: int = int(os.getenv("OCR_DPI", "200"))  # DPI for PDF to image conversion
    ocr_min_text_threshold: int = int(os.getenv("OCR_MIN_TEXT_THRESHOLD", "50"))  # Min chars to consider valid


# Singleton config instance
config = Config()
