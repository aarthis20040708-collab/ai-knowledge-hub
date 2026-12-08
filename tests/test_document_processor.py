"""Unit tests for document extraction, hashing, and LangChain chunking."""

import pytest

from document_processor import (
    chunk_single_file,
    chunk_uploaded_files,
    compute_file_hash,
    extract_pages_from_bytes,
)


class FakeUpload:
    """Minimal in-memory upload stub matching Streamlit UploadedFile."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_chunk_single_text_file_attaches_tenant_metadata():
    content = ("AI Knowledge Hub RAG pipeline testing paragraph.\n\n" * 40).encode("utf-8")
    upload = FakeUpload("architecture.md", content)

    payload = chunk_single_file(upload, user_id=7, workspace_id=12, chunk_size=300, chunk_overlap=50)

    assert payload.filename == "architecture.md"
    assert payload.extension == "md"
    assert payload.file_hash == compute_file_hash(content)
    assert len(payload.chunks) > 1
    for idx, chunk in enumerate(payload.chunks):
        assert chunk.metadata["user_id"] == 7
        assert chunk.metadata["workspace_id"] == 12
        assert chunk.metadata["filename"] == "architecture.md"
        assert chunk.metadata["page"] is None
        assert chunk.metadata["chunk_index"] == idx


def test_unsupported_extension_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_pages_from_bytes(b"binary", "archive.zip")


def test_chunk_uploaded_files_handles_multiple_files():
    f1 = FakeUpload("notes.txt", b"First document content about pgvector.")
    f2 = FakeUpload("script.py", b"def hello():\n    return 'world'\n")

    payloads = chunk_uploaded_files([f1, f2], user_id=1, workspace_id=2)

    assert [p.filename for p in payloads] == ["notes.txt", "script.py"]
    assert all(len(p.chunks) == 1 for p in payloads)


def test_empty_file_produces_zero_chunks():
    upload = FakeUpload("empty.txt", b"   \n\t  ")
    payload = chunk_single_file(upload, user_id=1, workspace_id=1)
    assert payload.chunks == []
    assert payload.word_count == 0
