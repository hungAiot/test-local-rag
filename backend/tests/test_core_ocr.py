"""
Test suite for OCR module.

Tests OCR detection, text extraction, and PDF processing with mocked dependencies.
"""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from langchain_core.documents import Document


class TestOCRAvailability:
    """Tests for OCR availability checks."""

    def test_is_tesseract_available_found(self, mocker):
        """Test is_tesseract_available returns True when tesseract is installed."""
        mocker.patch("shutil.which", return_value="/usr/bin/tesseract")
        
        from core.ocr import is_tesseract_available
        
        assert is_tesseract_available() is True

    def test_is_tesseract_available_not_found(self, mocker):
        """Test is_tesseract_available returns False when tesseract is not installed."""
        mocker.patch("shutil.which", return_value=None)
        
        from core.ocr import is_tesseract_available
        
        assert is_tesseract_available() is False

    def test_is_poppler_available_found(self, mocker):
        """Test is_poppler_available returns True when poppler is installed."""
        mocker.patch("shutil.which", return_value="/usr/bin/pdftoppm")
        
        from core.ocr import is_poppler_available
        
        assert is_poppler_available() is True

    def test_is_poppler_available_not_found(self, mocker):
        """Test is_poppler_available returns False when poppler is not installed."""
        mocker.patch("shutil.which", return_value=None)
        
        from core.ocr import is_poppler_available
        
        assert is_poppler_available() is False


class TestNeedsOCR:
    """Tests for OCR need detection."""

    def test_needs_ocr_empty_documents(self):
        """Test needs_ocr returns True for empty document list."""
        from core.ocr import needs_ocr
        
        assert needs_ocr([]) is True

    def test_needs_ocr_documents_with_no_text(self):
        """Test needs_ocr returns True for documents with no text content."""
        from core.ocr import needs_ocr
        
        docs = [
            Document(page_content="", metadata={}),
            Document(page_content="   ", metadata={}),
        ]
        
        assert needs_ocr(docs) is True

    def test_needs_ocr_documents_below_threshold(self):
        """Test needs_ocr returns True for documents below text threshold."""
        from core.ocr import needs_ocr
        
        docs = [
            Document(page_content="Short text", metadata={}),  # 10 chars
        ]
        
        assert needs_ocr(docs, min_text_threshold=50) is True

    def test_needs_ocr_documents_above_threshold(self):
        """Test needs_ocr returns False for documents with sufficient text."""
        from core.ocr import needs_ocr
        
        docs = [
            Document(page_content="This is a normal document with plenty of text content that should not trigger OCR processing.", metadata={}),
        ]
        
        assert needs_ocr(docs, min_text_threshold=50) is False

    def test_needs_ocr_multiple_documents(self):
        """Test needs_ocr aggregates text from all documents."""
        from core.ocr import needs_ocr
        
        # Each doc has 20 chars, total = 60, above threshold of 50
        docs = [
            Document(page_content="A" * 20, metadata={}),
            Document(page_content="B" * 20, metadata={}),
            Document(page_content="C" * 20, metadata={}),
        ]
        
        assert needs_ocr(docs, min_text_threshold=50) is False


class TestExtractTextWithOCR:
    """Tests for OCR text extraction."""

    def test_extract_text_with_ocr(self, mocker):
        """Test extract_text_with_ocr uses pytesseract."""
        mock_pytesseract = MagicMock()
        mock_pytesseract.image_to_string.return_value = "  Extracted text content  "
        mocker.patch.dict("sys.modules", {"pytesseract": mock_pytesseract})
        
        # Need to reimport after mocking
        import importlib
        import core.ocr
        importlib.reload(core.ocr)
        
        from core.ocr import extract_text_with_ocr
        
        mock_image = MagicMock()
        result = extract_text_with_ocr(mock_image, languages="vie+eng")
        
        mock_pytesseract.image_to_string.assert_called_once_with(mock_image, lang="vie+eng")
        assert result == "Extracted text content"

    def test_extract_text_with_ocr_import_error(self, mocker):
        """Test extract_text_with_ocr raises ImportError when pytesseract not installed."""
        mocker.patch.dict("sys.modules", {"pytesseract": None})
        
        # Force reload to trigger import error
        import importlib
        import core.ocr
        importlib.reload(core.ocr)
        
        from core.ocr import extract_text_with_ocr
        
        mock_image = MagicMock()
        
        with pytest.raises(ImportError, match="pytesseract is required"):
            extract_text_with_ocr(mock_image)


class TestPdfToImages:
    """Tests for PDF to image conversion."""

    def test_pdf_to_images(self, mocker):
        """Test pdf_to_images uses pdf2image."""
        mock_images = [MagicMock(), MagicMock()]
        mock_convert = mocker.patch("pdf2image.convert_from_path", return_value=mock_images)
        mocker.patch("core.ocr.is_poppler_available", return_value=True)
        
        from core.ocr import pdf_to_images
        
        result = pdf_to_images("/path/to/file.pdf", dpi=300)
        
        mock_convert.assert_called_once_with("/path/to/file.pdf", dpi=300)
        assert len(result) == 2

    def test_pdf_to_images_poppler_not_available(self, mocker):
        """Test pdf_to_images raises error when poppler not installed."""
        mocker.patch("core.ocr.is_poppler_available", return_value=False)
        
        from core.ocr import pdf_to_images
        
        with pytest.raises(RuntimeError, match="poppler-utils is required"):
            pdf_to_images("/path/to/file.pdf")


class TestProcessPdfWithOCR:
    """Tests for full OCR PDF processing."""

    def test_process_pdf_with_ocr(self, mocker):
        """Test process_pdf_with_ocr converts pages and extracts text."""
        mock_images = [MagicMock(), MagicMock()]
        mocker.patch("core.ocr.is_tesseract_available", return_value=True)
        mocker.patch("core.ocr.pdf_to_images", return_value=mock_images)
        mocker.patch("core.ocr.extract_text_with_ocr", side_effect=["Page 1 text", "Page 2 text"])
        
        from core.ocr import process_pdf_with_ocr
        
        result = process_pdf_with_ocr("/path/to/scanned.pdf")
        
        assert len(result) == 2
        assert result[0].page_content == "Page 1 text"
        assert result[0].metadata["page"] == 0
        assert result[0].metadata["ocr_processed"] is True
        assert result[1].page_content == "Page 2 text"
        assert result[1].metadata["page"] == 1

    def test_process_pdf_with_ocr_tesseract_not_available(self, mocker):
        """Test process_pdf_with_ocr raises error when tesseract not installed."""
        mocker.patch("core.ocr.is_tesseract_available", return_value=False)
        
        from core.ocr import process_pdf_with_ocr
        
        with pytest.raises(RuntimeError, match="Tesseract OCR is not installed"):
            process_pdf_with_ocr("/path/to/scanned.pdf")

    def test_process_pdf_with_ocr_empty_pages_skipped(self, mocker):
        """Test process_pdf_with_ocr skips pages with no extracted text."""
        mock_images = [MagicMock(), MagicMock(), MagicMock()]
        mocker.patch("core.ocr.is_tesseract_available", return_value=True)
        mocker.patch("core.ocr.pdf_to_images", return_value=mock_images)
        mocker.patch("core.ocr.extract_text_with_ocr", side_effect=["Page 1", "", "Page 3"])
        
        from core.ocr import process_pdf_with_ocr
        
        result = process_pdf_with_ocr("/path/to/scanned.pdf")
        
        # Only 2 documents (page 2 was empty)
        assert len(result) == 2
        assert result[0].metadata["page"] == 0
        assert result[1].metadata["page"] == 2


class TestLoadDocumentWithOCRFallback:
    """Tests for document loading with OCR fallback."""

    def test_load_with_ocr_fallback_normal_pdf(self, mocker):
        """Test normal PDF extraction doesn't trigger OCR."""
        mock_doc = Document(page_content="Normal text content " * 10, metadata={})
        mock_loader = MagicMock()
        mock_loader.load.return_value = [mock_doc]
        mocker.patch("langchain_community.document_loaders.PyPDFLoader", return_value=mock_loader)
        mocker.patch("core.ocr.needs_ocr", return_value=False)
        
        from core.ocr import load_document_with_ocr_fallback
        
        documents, was_ocr_used = load_document_with_ocr_fallback("/path/to/normal.pdf")
        
        assert len(documents) == 1
        assert was_ocr_used is False

    def test_load_with_ocr_fallback_scanned_pdf(self, mocker):
        """Test scanned PDF triggers OCR fallback."""
        # Normal extraction returns empty
        mock_loader = MagicMock()
        mock_loader.load.return_value = []
        mocker.patch("langchain_community.document_loaders.PyPDFLoader", return_value=mock_loader)
        mocker.patch("core.ocr.needs_ocr", return_value=True)
        
        # OCR returns content
        ocr_doc = Document(page_content="OCR extracted text", metadata={"ocr_processed": True})
        mocker.patch("core.ocr.process_pdf_with_ocr", return_value=[ocr_doc])
        
        # Mock config
        mock_config = MagicMock()
        mock_config.ocr_enabled = True
        mocker.patch("core.ocr.config", mock_config)
        
        from core.ocr import load_document_with_ocr_fallback
        
        documents, was_ocr_used = load_document_with_ocr_fallback("/path/to/scanned.pdf")
        
        assert len(documents) == 1
        assert documents[0].page_content == "OCR extracted text"
        assert was_ocr_used is True

    def test_load_with_ocr_fallback_force_ocr(self, mocker):
        """Test force_ocr skips normal extraction."""
        ocr_doc = Document(page_content="Forced OCR text", metadata={"ocr_processed": True})
        mocker.patch("core.ocr.process_pdf_with_ocr", return_value=[ocr_doc])
        mocker.patch("core.ocr.is_tesseract_available", return_value=True)
        
        mock_config = MagicMock()
        mock_config.ocr_enabled = True
        mocker.patch("core.ocr.config", mock_config)
        
        from core.ocr import load_document_with_ocr_fallback
        
        documents, was_ocr_used = load_document_with_ocr_fallback("/path/to/file.pdf", force_ocr=True)
        
        assert len(documents) == 1
        assert was_ocr_used is True

    def test_load_with_ocr_fallback_non_pdf(self, mocker):
        """Test non-PDF files return None."""
        from core.ocr import load_document_with_ocr_fallback
        
        result, was_ocr_used = load_document_with_ocr_fallback("/path/to/file.docx")
        
        assert result is None
        assert was_ocr_used is False

    def test_load_with_ocr_fallback_ocr_disabled(self, mocker):
        """Test OCR disabled in config returns empty list."""
        mock_loader = MagicMock()
        mock_loader.load.return_value = []
        mocker.patch("langchain_community.document_loaders.PyPDFLoader", return_value=mock_loader)
        mocker.patch("core.ocr.needs_ocr", return_value=True)
        
        mock_config = MagicMock()
        mock_config.ocr_enabled = False
        mocker.patch("core.ocr.config", mock_config)
        
        from core.ocr import load_document_with_ocr_fallback
        
        documents, was_ocr_used = load_document_with_ocr_fallback("/path/to/scanned.pdf")
        
        assert documents == []
        assert was_ocr_used is False
