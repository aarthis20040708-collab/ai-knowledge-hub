"""PostgreSQL + pgvector indexing and multi-tenant retrieval using Gemini embeddings."""

import os
import uuid
from typing import Any, Optional

import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector

import database as db
from document_processor import ProcessedFilePayload, chunk_uploaded_files

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_COLLECTION_NAME = "ai_knowledge_chunks"
_EMBED_BATCH_SIZE = 50


def _get_config_value(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read configuration from environment variables first, then Streamlit secrets."""
    val = os.environ.get(key)
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def get_pgvector_connection_string() -> str:
    """Return normalized SQLAlchemy/psycopg3 PostgreSQL connection string."""
    conn_str = _get_config_value("PGVECTOR_CONNECTION_STRING") or _get_config_value("DATABASE_URL")
    if not conn_str:
        raise RuntimeError(
            "PGVECTOR_CONNECTION_STRING is not set. Add it to .env or Streamlit secrets "
            "(e.g. postgresql+psycopg://postgres:postgres@localhost:5432/ai_knowledge_hub)."
        )
    if conn_str.startswith("postgresql://"):
        return conn_str.replace("postgresql://", "postgresql+psycopg://", 1)
    if conn_str.startswith("postgres://"):
        return conn_str.replace("postgres://", "postgresql+psycopg://", 1)
    return conn_str


def _to_raw_psycopg_dsn(sqlalchemy_conn_str: str) -> str:
    """Convert SQLAlchemy psycopg3 URL into a raw libpq DSN for psycopg.connect()."""
    return sqlalchemy_conn_str.replace("postgresql+psycopg://", "postgresql://", 1)


def ensure_pgvector_extension(connection_string: Optional[str] = None) -> None:
    """Ensure the pgvector extension exists in the target PostgreSQL database."""
    conn_str = connection_string or get_pgvector_connection_string()
    dsn = _to_raw_psycopg_dsn(conn_str)
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")


class GeminiEmbeddings(Embeddings):
    """LangChain Embeddings adapter backed by Google Gen AI SDK (gemini-embedding-001)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        batch_size: int = _EMBED_BATCH_SIZE,
    ) -> None:
        resolved_key = api_key or _get_config_value("GEMINI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env or Streamlit secrets for Gemini embeddings."
            )
        self.model = model or _get_config_value("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self.batch_size = batch_size
        self._client = genai.Client(api_key=resolved_key)

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self._client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors.extend(list(item.values) for item in response.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks for storage and retrieval."""
        if not texts:
            return []
        return self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user query for similarity search."""
        return self._embed_batch([text], task_type="RETRIEVAL_QUERY")[0]


def get_embeddings() -> Embeddings:
    """Create the configured GeminiEmbeddings instance."""
    return GeminiEmbeddings()


def get_vector_store(
    embeddings: Optional[Embeddings] = None,
    connection_string: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> PGVector:
    """Initialize extension and return a PGVector store instance."""
    conn_str = connection_string or get_pgvector_connection_string()
    ensure_pgvector_extension(conn_str)
    resolved_embeddings = embeddings or get_embeddings()
    resolved_collection = collection_name or _get_config_value(
        "PGVECTOR_COLLECTION_NAME", DEFAULT_COLLECTION_NAME
    )
    return PGVector(
        embeddings=resolved_embeddings,
        collection_name=resolved_collection,
        connection=conn_str,
        use_jsonb=True,
    )


def index_payloads(
    user_id: int,
    workspace_id: int,
    payloads: list[ProcessedFilePayload],
    vector_store: Optional[Any] = None,
    db_path: Optional[str] = None,
) -> dict[str, list[dict]]:
    """Index chunked file payloads into pgvector with SHA-256 deduplication."""
    report: dict[str, list[dict]] = {"indexed": [], "skipped": [], "empty": []}
    store = vector_store or get_vector_store()

    for payload in payloads:
        if not payload.chunks:
            report["empty"].append({"filename": payload.filename, "reason": "No extractable text found."})
            continue

        if db.is_document_indexed(user_id, workspace_id, payload.file_hash, db_path=db_path):
            report["skipped"].append({"filename": payload.filename, "reason": "Already indexed in workspace."})
            continue

        chunk_ids = [str(uuid.uuid4()) for _ in payload.chunks]
        store.add_documents(payload.chunks, ids=chunk_ids)
        doc_id = db.register_indexed_document(
            user_id=user_id,
            workspace_id=workspace_id,
            filename=payload.filename,
            file_hash=payload.file_hash,
            page_count=payload.page_count,
            word_count=payload.word_count,
            chunk_ids=chunk_ids,
            db_path=db_path,
        )
        report["indexed"].append(
            {
                "id": doc_id,
                "filename": payload.filename,
                "chunks": len(chunk_ids),
                "pages": payload.page_count,
                "words": payload.word_count,
            }
        )

    return report


def index_uploaded_files(
    user_id: int,
    workspace_id: int,
    uploaded_files: list[Any],
    vector_store: Optional[Any] = None,
    db_path: Optional[str] = None,
) -> dict[str, list[dict]]:
    """Chunk uploaded files and persist them into pgvector for the given user workspace."""
    payloads = chunk_uploaded_files(uploaded_files, user_id=user_id, workspace_id=workspace_id)
    return index_payloads(
        user_id=user_id,
        workspace_id=workspace_id,
        payloads=payloads,
        vector_store=vector_store,
        db_path=db_path,
    )


def _build_metadata_filter(
    user_id: int, workspace_id: int, filenames: Optional[list[str]] = None
) -> dict[str, Any]:
    """Build strict multi-tenant metadata filter for PGVector."""
    metadata_filter: dict[str, Any] = {
        "user_id": int(user_id),
        "workspace_id": int(workspace_id),
    }
    if filenames:
        metadata_filter["filename"] = {"$in": filenames}
    return metadata_filter


def retrieve_relevant_chunks(
    user_id: int,
    workspace_id: int,
    query: str,
    k: Optional[int] = None,
    filenames: Optional[list[str]] = None,
    vector_store: Optional[Any] = None,
) -> list[Document]:
    """Retrieve top-k chunks scoped strictly to (user_id, workspace_id)."""
    if not query or not query.strip():
        return []
    top_k = k or int(_get_config_value("RETRIEVAL_TOP_K", "5") or 5)
    store = vector_store or get_vector_store()
    metadata_filter = _build_metadata_filter(user_id, workspace_id, filenames=filenames)
    return store.similarity_search(query.strip(), k=top_k, filter=metadata_filter)


def get_workspace_summary_chunks(
    user_id: int,
    workspace_id: int,
    max_chunks: int = 18,
    vector_store: Optional[Any] = None,
    db_path: Optional[str] = None,
) -> list[Document]:
    """Retrieve representative chunks across all indexed workspace documents for summarization."""
    docs = db.list_indexed_documents(user_id, workspace_id, db_path=db_path)
    if not docs:
        return []
    store = vector_store or get_vector_store()
    per_doc_k = max(2, max_chunks // max(1, len(docs)))
    collected: list[Document] = []
    seen_keys: set[tuple] = set()

    for doc_meta in docs:
        chunks = store.similarity_search(
            f"key themes summary main findings conclusions of {doc_meta['filename']}",
            k=per_doc_k,
            filter=_build_metadata_filter(user_id, workspace_id, filenames=[doc_meta["filename"]]),
        )
        for chunk in chunks:
            dedup_key = (
                chunk.metadata.get("filename"),
                chunk.metadata.get("page"),
                chunk.metadata.get("chunk_index"),
                chunk.page_content[:80],
            )
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                collected.append(chunk)
    return collected[:max_chunks]


def delete_workspace_document(
    doc_id: int,
    user_id: int,
    workspace_id: int,
    vector_store: Optional[Any] = None,
    db_path: Optional[str] = None,
) -> int:
    """Delete a workspace document's chunks from pgvector and its registry row from SQLite."""
    chunk_ids = db.delete_indexed_document_record(doc_id, user_id, workspace_id, db_path=db_path)
    if not chunk_ids:
        return 0
    store = vector_store or get_vector_store()
    store.delete(ids=chunk_ids)
    return len(chunk_ids)
