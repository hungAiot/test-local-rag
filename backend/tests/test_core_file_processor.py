"""
Test suite for file processor module.

Tests get_file_hash, load_document, split_documents, and process_file.
"""
import pytest
import tempfile
import os
from unittest.mock import MagicMock, patch
from pathlib import Path


class TestFileProcessor:
    """Tests for file processing functions."""

    # =================== GET FILE HASH TESTS ===================
    
    def test_get_file_hash(self):
        """Test get_file_hash generates consistent SHA256 hash."""
        from core.file_processor import get_file_hash
        
        content = b"Test file content"
        hash1 = get_file_hash(content)
        hash2 = get_file_hash(content)
        
        assert hash1 == hash2
        assert len(hash1) == 64  # SHA256 hex length

    def test_get_file_hash_different_content(self):
        """Test different content produces different hash."""
        from core.file_processor import get_file_hash
        
        hash1 = get_file_hash(b"Content 1")
        hash2 = get_file_hash(b"Content 2")
        
        assert hash1 != hash2

    def test_get_file_hash_empty(self):
        """Test hash of empty content."""
        from core.file_processor import get_file_hash
        
        hash_empty = get_file_hash(b"")
        
        # SHA256 of empty string is known
        assert hash_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    # =================== LOAD DOCUMENT TESTS ===================
    
    def test_load_document_unsupported_type(self):
        """Test load_document raises error for unsupported file type."""
        from core.file_processor import load_document
        
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_document("/path/to/file.txt")

    def test_load_document_unsupported_txt(self):
        """Test load_document rejects .txt files."""
        from core.file_processor import load_document
        
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_document("/path/to/document.xyz")

    def test_load_document_pdf(self, mocker):
        """Test load_document uses PyPDFLoader for PDF files."""
        mock_doc = MagicMock()
        mock_doc.page_content = "Normal text content with enough characters"
        mock_loader = MagicMock()
        mock_loader.load.return_value = [mock_doc]
        mock_loader_cls = mocker.patch("core.file_processor.PyPDFLoader", return_value=mock_loader)
        # Mock OCR needs_ocr to return False (normal PDF with text)
        mocker.patch("core.ocr.needs_ocr", return_value=False)
        
        from core.file_processor import load_document
        
        result = load_document("/path/to/doc.pdf")
        
        mock_loader_cls.assert_called_once_with("/path/to/doc.pdf")
        mock_loader.load.assert_called_once()
        assert len(result) == 1

    def test_load_document_docx(self, mocker):
        """Test load_document uses Docx2txtLoader for DOCX files."""
        mock_loader = MagicMock()
        mock_loader.load.return_value = [MagicMock()]
        mock_loader_cls = mocker.patch("core.file_processor.Docx2txtLoader", return_value=mock_loader)
        
        from core.file_processor import load_document
        
        load_document("/path/to/doc.docx")
        
        mock_loader_cls.assert_called_once_with("/path/to/doc.docx")

    def test_load_document_doc_extension(self, mocker):
        """Test load_document handles .doc extension."""
        mock_loader = MagicMock()
        mock_loader.load.return_value = [MagicMock()]
        mocker.patch("core.file_processor.Docx2txtLoader", return_value=mock_loader)
        
        from core.file_processor import load_document
        
        # Should not raise
        load_document("/path/to/doc.doc")

    def test_load_document_case_insensitive(self, mocker):
        """Test load_document handles uppercase extensions."""
        mock_doc = MagicMock()
        mock_doc.page_content = "Normal text content"
        mock_loader = MagicMock()
        mock_loader.load.return_value = [mock_doc]
        mocker.patch("core.file_processor.PyPDFLoader", return_value=mock_loader)
        mocker.patch("core.ocr.needs_ocr", return_value=False)
        
        from core.file_processor import load_document
        
        # Should work with uppercase
        result = load_document("/path/to/DOC.PDF")
        assert len(result) == 1

    # =================== SPLIT DOCUMENTS TESTS ===================
    
    def test_split_documents(self, mocker):
        """Test split_documents uses RecursiveCharacterTextSplitter."""
        mock_doc = MagicMock()
        mock_doc.page_content = "A" * 2000  # Long document
        
        mock_splitter = MagicMock()
        mock_splitter.split_documents.return_value = [MagicMock(), MagicMock()]
        mock_splitter_cls = mocker.patch("core.file_processor.RecursiveCharacterTextSplitter", 
                                         return_value=mock_splitter)
        
        from core.file_processor import split_documents
        
        result = split_documents([mock_doc])
        
        assert len(result) == 2
        mock_splitter_cls.assert_called_once()

    def test_split_documents_custom_params(self, mocker):
        """Test split_documents accepts custom chunk size and overlap."""
        mock_splitter = MagicMock()
        mock_splitter.split_documents.return_value = []
        mock_splitter_cls = mocker.patch("core.file_processor.RecursiveCharacterTextSplitter", 
                                         return_value=mock_splitter)
        
        from core.file_processor import split_documents
        
        split_documents([], chunk_size=500, chunk_overlap=50)
        
        call_kwargs = mock_splitter_cls.call_args[1]
        assert call_kwargs["chunk_size"] == 500
        assert call_kwargs["chunk_overlap"] == 50

    def test_split_documents_uses_config_defaults(self, mocker):
        """Test split_documents uses config defaults when params not provided."""
        mock_splitter = MagicMock()
        mock_splitter.split_documents.return_value = []
        mock_splitter_cls = mocker.patch("core.file_processor.RecursiveCharacterTextSplitter", 
                                         return_value=mock_splitter)
        
        from core.file_processor import split_documents
        from core.config import config
        
        split_documents([])
        
        call_kwargs = mock_splitter_cls.call_args[1]
        assert call_kwargs["chunk_size"] == config.chunk_size
        assert call_kwargs["chunk_overlap"] == config.chunk_overlap

    def test_split_documents_vietnamese_separators(self, mocker):
        """Test split_documents uses Vietnamese-friendly separators."""
        mock_splitter = MagicMock()
        mock_splitter.split_documents.return_value = []
        mock_splitter_cls = mocker.patch("core.file_processor.RecursiveCharacterTextSplitter", 
                                         return_value=mock_splitter)
        
        from core.file_processor import split_documents
        
        split_documents([])
        
        call_kwargs = mock_splitter_cls.call_args[1]
        separators = call_kwargs["separators"]
        assert "。" in separators  # Chinese/Japanese full stop (common in multi-lang)
        assert "." in separators

    # =================== PROCESS FILE TESTS ===================
    
    def test_process_file(self, mocker):
        """Test process_file loads, splits, and adds metadata."""
        mock_doc = MagicMock()
        mock_doc.metadata = {}
        mock_doc.page_content = "Content"
        
        mock_load = mocker.patch("core.file_processor.load_document", return_value=[mock_doc])
        mock_split = mocker.patch("core.file_processor.split_documents", return_value=[mock_doc])
        
        from core.file_processor import process_file
        
        chunks, metadata = process_file(
            file_path="/path/to/file.pdf",
            file_hash="abc123",
            source_name="test.pdf",
            access_level="internal"
        )
        
        mock_load.assert_called_once()
        mock_split.assert_called_once()
        
        # Check metadata added
        assert mock_doc.metadata["source"] == "test.pdf"
        assert mock_doc.metadata["file_hash"] == "abc123"
        assert mock_doc.metadata["access_level"] == "internal"
        assert mock_doc.metadata["chunk_index"] == 0

    def test_process_file_default_public_access(self, mocker):
        """Test process_file defaults to public access level."""
        mock_doc = MagicMock()
        mock_doc.metadata = {}
        
        mocker.patch("core.file_processor.load_document", return_value=[mock_doc])
        mocker.patch("core.file_processor.split_documents", return_value=[mock_doc])
        
        from core.file_processor import process_file
        
        _, metadata = process_file(
            file_path="/path/to/file.pdf",
            file_hash="abc123",
            source_name="test.pdf"
        )
        
        assert metadata["access_level"] == "public"

    def test_process_file_multiple_chunks(self, mocker):
        """Test process_file indexes multiple chunks."""
        mock_docs = [MagicMock(metadata={}) for _ in range(3)]
        
        mocker.patch("core.file_processor.load_document", return_value=mock_docs)
        mocker.patch("core.file_processor.split_documents", return_value=mock_docs)
        
        from core.file_processor import process_file
        
        chunks, _ = process_file(
            file_path="/path/to/file.pdf",
            file_hash="abc123",
            source_name="test.pdf"
        )
        
        # Check chunk indices
        assert chunks[0].metadata["chunk_index"] == 0
        assert chunks[1].metadata["chunk_index"] == 1
        assert chunks[2].metadata["chunk_index"] == 2

    def test_process_file_returns_metadata(self, mocker):
        """Test process_file returns metadata dict."""
        mock_doc = MagicMock(metadata={})
        
        mocker.patch("core.file_processor.load_document", return_value=[mock_doc])
        mocker.patch("core.file_processor.split_documents", return_value=[mock_doc])
        
        from core.file_processor import process_file
        
        _, metadata = process_file(
            file_path="/path/to/file.pdf",
            file_hash="hash123",
            source_name="document.pdf",
            access_level="admin"
        )
        
        assert metadata["source"] == "document.pdf"
        assert metadata["file_hash"] == "hash123"
        assert metadata["access_level"] == "admin"
