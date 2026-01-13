"""Core module exports."""
from .config import config
from .file_processor import get_file_hash, load_document, split_documents, process_file
from .vector_store import HybridVectorStore, vector_store
from .memory import ChatMemory, chat_memory
from .llm import get_llm, get_fast_llm, get_bge_model, get_embeddings, get_batch_embeddings, get_embeddings_cached
from .ocr import is_tesseract_available, is_poppler_available, needs_ocr, process_pdf_with_ocr

__all__ = [
    "config",
    "get_file_hash",
    "load_document", 
    "split_documents",
    "process_file",
    "HybridVectorStore",
    "vector_store",
    "ChatMemory",
    "chat_memory",
    "get_llm",
    "get_fast_llm",
    "get_bge_model",
    "get_embeddings",
    "get_batch_embeddings",
    "get_embeddings_cached",
    # OCR
    "is_tesseract_available",
    "is_poppler_available",
    "needs_ocr",
    "process_pdf_with_ocr",
]

