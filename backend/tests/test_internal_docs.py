
import os
import io
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

# Mock dependencies before importing main
# We mock the methods on the class to affect the singleton instance
with patch('core.vector_store.HybridVectorStore._ensure_collection'), \
     patch('core.vector_store.HybridVectorStore.check_duplicate') as mock_dup, \
     patch('core.vector_store.HybridVectorStore.add_documents') as mock_add, \
     patch('core.vector_store.HybridVectorStore.get_stats') as mock_stats:
    
    from main import app

client = TestClient(app)

@pytest.fixture
def mock_upload_file():
    return io.BytesIO(b"Test content for internal document.")

@patch('core.vector_store.vector_store.check_duplicate')
@patch('core.vector_store.vector_store.add_documents')
@patch('main.process_file')
@patch('core.get_batch_embeddings')
def test_upload_pdf_success(mock_batch, mock_process, mock_add, mock_check, mock_upload_file):
    # Setup mocks
    mock_check.return_value = False
    
    # Mock processed chunks
    mock_chunk = MagicMock()
    mock_chunk.page_content = "Test content"
    mock_process.return_value = ([mock_chunk], {"source": "test.pdf"})
    
    # Mock embeddings
    mock_batch.return_value = ([[0.1]*1024], [{"indices": [1], "values": [0.5]}])
    
    # Create a dummy PDF file
    files = {
        'file': ('test.pdf', mock_upload_file, 'application/pdf')
    }
    
    response = client.post("/upload", files=files, data={"access_level": "internal"})
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "test.pdf" in data["message"] or "thành công" in data["message"]
    
    # Verify calls
    mock_check.assert_called_once()
    mock_process.assert_called_once()
    mock_add.assert_called_once()

@patch('core.vector_store.vector_store.check_duplicate')
def test_upload_duplicate(mock_check, mock_upload_file):
    # Setup mock to return True for duplicate
    mock_check.return_value = True
    
    files = {
        'file': ('duplicate.pdf', mock_upload_file, 'application/pdf')
    }
    
    response = client.post("/upload", files=files)
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "error"
    assert "đã tồn tại" in data["message"]

def test_upload_invalid_file_type():
    files = {
        'file': ('test.txt', io.BytesIO(b"text"), 'text/plain')
    }
    
    response = client.post("/upload", files=files)
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "error"
    assert "Chỉ hỗ trợ file PDF và DOCX" in data["message"]
