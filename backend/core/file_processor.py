"""File processing module with deduplication and multi-format support."""
import hashlib
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import config


def get_file_hash(file_content: bytes) -> str:
    """Generate SHA256 hash for file content deduplication."""
    return hashlib.sha256(file_content).hexdigest()


def load_document(file_path: str, force_ocr: bool = False) -> List[Document]:
    """Load document based on file extension.
    
    Supports: PDF (with OCR fallback for scanned files), DOCX
    
    Args:
        file_path: Path to the document file
        force_ocr: If True, force OCR for PDF files (skip normal extraction)
        
    Returns:
        List of Document objects
        
    Raises:
        ValueError: If file type is not supported
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    
    if ext == ".pdf":
        # Try OCR fallback for PDF files
        from .ocr import load_document_with_ocr_fallback, needs_ocr
        
        if force_ocr:
            documents, _ = load_document_with_ocr_fallback(file_path, force_ocr=True)
            return documents
        
        # First try normal extraction
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        # Check if OCR is needed (empty or very little text)
        if needs_ocr(documents):
            ocr_documents, ocr_used = load_document_with_ocr_fallback(file_path)
            if ocr_documents:
                return ocr_documents
        
        return documents
        
    elif ext in [".docx", ".doc"]:
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .docx")
    
    return loader.load()


def split_documents(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None
) -> List[Document]:
    """Split documents into chunks for embedding.
    
    Args:
        documents: List of documents to split
        chunk_size: Size of each chunk (default from config)
        chunk_overlap: Overlap between chunks (default from config)
        
    Returns:
        List of chunked documents
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or config.chunk_size,
        chunk_overlap=chunk_overlap or config.chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""]
    )
    return splitter.split_documents(documents)


def process_file(
    file_path: str,
    file_hash: str,
    source_name: str,
    access_level: str = "public"
) -> Tuple[List[Document], dict]:
    """Process a file: load, split, and add metadata.
    
    Args:
        file_path: Path to the file
        file_hash: Pre-computed hash of file content
        source_name: Original filename for citation
        access_level: Access control ("public", "internal", "admin")
        
    Returns:
        Tuple of (chunked documents, metadata dict)
    """
    # Load and split
    documents = load_document(file_path)
    chunks = split_documents(documents)
    
    # Add metadata to each chunk
    metadata_base = {
        "source": source_name,
        "file_hash": file_hash,
        "access_level": access_level,
    }
    
    for i, chunk in enumerate(chunks):
        chunk.metadata.update(metadata_base)
        chunk.metadata["chunk_index"] = i
    
    return chunks, metadata_base
