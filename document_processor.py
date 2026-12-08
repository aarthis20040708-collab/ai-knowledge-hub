"""Document extraction and LangChain chunking utilities for multi-format uploads."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {"pdf", "txt", "md", "csv", "py"}
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


@dataclass
class ProcessedFilePayload:
    """Extracted text, statistics, and chunked LangChain Documents for a single file."""

    filename: str
    extension: str
    file_hash: str
    page_count: int
    word_count: int
    chunks: list[Document]


def compute_file_hash(raw_bytes: bytes) -> str:
    """Return the SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def _read_uploaded_bytes(file_obj: Any) -> tuple[str, bytes]:
    """Read filename and bytes cleanly from Streamlit UploadedFile or file-like objects."""
    filename = getattr(file_obj, "name", "uploaded_document.txt")
    if hasattr(file_obj, "getvalue"):
        raw_bytes = file_obj.getvalue()
    else:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        raw_bytes = file_obj.read()
    if isinstance(raw_bytes, str):
        raw_bytes = raw_bytes.encode("utf-8")
    return filename, raw_bytes


def extract_pages_from_bytes(raw_bytes: bytes, filename: str) -> tuple[list[tuple[int, str]], str]:
    """Extract (page_number, text) pairs and normalized extension from raw bytes."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '.{ext}' for {filename}.")

    if ext == "pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages, ext

    decoded = raw_bytes.decode("utf-8", errors="replace").strip()
    pages = [(1, decoded)] if decoded else []
    return pages, ext


def build_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> RecursiveCharacterTextSplitter:
    """Create a RecursiveCharacterTextSplitter configured for mixed prose/code/PDF text."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_single_file(
    file_obj: Any,
    user_id: int,
    workspace_id: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> ProcessedFilePayload:
    """Extract text from a single uploaded file and split it into metadata-rich Documents."""
    filename, raw_bytes = _read_uploaded_bytes(file_obj)
    file_hash = compute_file_hash(raw_bytes)
    pages, ext = extract_pages_from_bytes(raw_bytes, filename)

    splitter = build_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Document] = []
    total_words = 0
    chunk_counter = 0

    for page_num, page_text in pages:
        total_words += len(page_text.split())
        split_texts = splitter.split_text(page_text)
        for piece in split_texts:
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunks.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "user_id": int(user_id),
                        "workspace_id": int(workspace_id),
                        "filename": filename,
                        "extension": ext,
                        "file_hash": file_hash,
                        "page": page_num if ext == "pdf" else None,
                        "chunk_index": chunk_counter,
                    },
                )
            )
            chunk_counter += 1

    return ProcessedFilePayload(
        filename=filename,
        extension=ext,
        file_hash=file_hash,
        page_count=len(pages) if ext == "pdf" else 1,
        word_count=total_words,
        chunks=chunks,
    )


def chunk_uploaded_files(
    uploaded_files: Iterable[Any],
    user_id: int,
    workspace_id: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ProcessedFilePayload]:
    """Process multiple uploaded files into chunked LangChain Document payloads."""
    if not uploaded_files:
        return []
    return [
        chunk_single_file(
            file_obj=file_obj,
            user_id=user_id,
            workspace_id=workspace_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for file_obj in uploaded_files
    ]
