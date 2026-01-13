"""OCR (Optical Character Recognition) module for scanned PDF documents.

Uses pytesseract and pdf2image to extract text from image-based PDFs.
"""
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from langchain_core.documents import Document

from .config import config


def is_tesseract_available() -> bool:
    """Check if Tesseract OCR is installed and available."""
    return shutil.which("tesseract") is not None


def is_poppler_available() -> bool:
    """Check if poppler-utils is installed (needed for pdf2image)."""
    return shutil.which("pdftoppm") is not None


def needs_ocr(documents: List[Document], min_text_threshold: int = None) -> bool:
    """
    Detect if documents need OCR processing.
    
    Returns True if the extracted text is empty or below the minimum threshold,
    indicating the PDF is likely scanned/image-based.
    
    Args:
        documents: List of documents from initial text extraction
        min_text_threshold: Minimum character count to consider valid text
        
    Returns:
        True if OCR is needed, False otherwise
    """
    if min_text_threshold is None:
        min_text_threshold = config.ocr_min_text_threshold
    
    if not documents:
        return True
    
    total_text = "".join(doc.page_content.strip() for doc in documents)
    return len(total_text) < min_text_threshold


def extract_text_with_ocr(image, languages: str = None) -> str:
    """
    Extract text from a PIL Image using pytesseract.
    
    Args:
        image: PIL Image object
        languages: Tesseract language string (e.g., "vie+eng")
        
    Returns:
        Extracted text as string
    """
    try:
        import pytesseract
    except ImportError:
        raise ImportError("pytesseract is required for OCR. Install with: pip install pytesseract")
    
    if languages is None:
        languages = config.ocr_languages
    
    # Use pytesseract to extract text
    text = pytesseract.image_to_string(image, lang=languages)
    return text.strip()


def pdf_to_images(pdf_path: str, dpi: int = None) -> List:
    """
    Convert all pages of a PDF to PIL Images.
    
    Args:
        pdf_path: Path to the PDF file
        dpi: DPI for conversion (higher = better quality, slower)
        
    Returns:
        List of PIL Image objects
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        raise ImportError("pdf2image is required for OCR. Install with: pip install pdf2image")
    
    if dpi is None:
        dpi = config.ocr_dpi
    
    if not is_poppler_available():
        raise RuntimeError(
            "poppler-utils is required for PDF to image conversion. "
            "Install with: apt-get install poppler-utils (Linux) or brew install poppler (macOS)"
        )
    
    images = convert_from_path(pdf_path, dpi=dpi)
    return images


def process_pdf_with_ocr(pdf_path: str, languages: str = None, dpi: int = None) -> List[Document]:
    """
    Process a scanned PDF using OCR to extract text.
    
    Converts each page to an image, then uses pytesseract to extract text.
    Returns a list of Document objects, one per page.
    
    Args:
        pdf_path: Path to the PDF file
        languages: Tesseract language string (e.g., "vie+eng")
        dpi: DPI for PDF to image conversion
        
    Returns:
        List of Document objects with extracted text
    """
    if not is_tesseract_available():
        raise RuntimeError(
            "Tesseract OCR is not installed. "
            "Install with: apt-get install tesseract-ocr (Linux) or brew install tesseract (macOS)"
        )
    
    # Convert PDF pages to images
    images = pdf_to_images(pdf_path, dpi=dpi)
    
    documents = []
    for page_num, image in enumerate(images):
        # Extract text from each page image
        text = extract_text_with_ocr(image, languages=languages)
        
        if text:  # Only add if text was extracted
            doc = Document(
                page_content=text,
                metadata={
                    "source": pdf_path,
                    "page": page_num,
                    "ocr_processed": True
                }
            )
            documents.append(doc)
    
    return documents


def load_document_with_ocr_fallback(
    file_path: str,
    force_ocr: bool = False
) -> Tuple[List[Document], bool]:
    """
    Load a document with automatic OCR fallback for scanned PDFs.
    
    First attempts normal text extraction. If the result is empty or
    below the minimum text threshold, automatically falls back to OCR.
    
    Args:
        file_path: Path to the document file
        force_ocr: If True, skip normal extraction and use OCR directly
        
    Returns:
        Tuple of (documents, was_ocr_used)
    """
    from langchain_community.document_loaders import PyPDFLoader
    
    path = Path(file_path)
    ext = path.suffix.lower()
    
    # Only PDF supports OCR fallback
    if ext != ".pdf":
        return None, False
    
    # If not forcing OCR, try normal extraction first
    if not force_ocr:
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Check if OCR is needed
            if not needs_ocr(documents):
                # Normal extraction worked fine
                return documents, False
        except Exception:
            # If normal extraction fails, try OCR
            pass
    
    # Check if OCR is enabled
    if not config.ocr_enabled:
        return [], False
    
    # Use OCR
    try:
        documents = process_pdf_with_ocr(file_path)
        return documents, True
    except Exception as e:
        # Log the error but don't crash
        print(f"OCR processing failed: {e}")
        return [], False
