"""Unit tests for pgvector multi-tenant indexing, deduplication, and deletion."""

import database as db
from document_processor import chunk_single_file
from vector_store import (
    delete_workspace_document,
    index_payloads,
    retrieve_relevant_chunks,
)


class FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class FakePGVectorStore:
    """In-memory stand-in for langchain_postgres.PGVector supporting metadata filters."""

    def __init__(self) -> None:
        self.records: dict[str, object] = {}
        self.last_filter: dict | None = None

    def add_documents(self, documents, ids=None):
        for doc, doc_id in zip(documents, ids):
            self.records[doc_id] = doc

    def similarity_search(self, query: str, k: int = 5, filter=None):
        self.last_filter = filter
        results = []
        for doc in self.records.values():
            if filter:
                if "user_id" in filter and doc.metadata.get("user_id") != filter["user_id"]:
                    continue
                if "workspace_id" in filter and doc.metadata.get("workspace_id") != filter["workspace_id"]:
                    continue
                if "filename" in filter:
                    allowed = filter["filename"].get("$in", [])
                    if doc.metadata.get("filename") not in allowed:
                        continue
            results.append(doc)
        return results[:k]

    def delete(self, ids=None):
        for doc_id in ids or []:
            self.records.pop(doc_id, None)


def _setup_user_and_workspaces(tmp_db: str):
    db.init_db(tmp_db)
    ok, _ = db.create_user("alice", "secret123", db_path=tmp_db)
    assert ok
    user = db.authenticate_user("alice", "secret123", db_path=tmp_db)
    ws_a = db.get_user_workspaces(user["id"], db_path=tmp_db)[0]["id"]
    ws_b = db.create_workspace(user["id"], "Research", db_path=tmp_db)
    return user["id"], ws_a, ws_b


def test_indexing_deduplicates_identical_file_hash(tmp_path):
    tmp_db = str(tmp_path / "test.db")
    user_id, ws_a, _ = _setup_user_and_workspaces(tmp_db)
    store = FakePGVectorStore()

    payload = chunk_single_file(FakeUpload("guide.md", b"LangGraph and pgvector guide."), user_id, ws_a)
    first = index_payloads(user_id, ws_a, [payload], vector_store=store, db_path=tmp_db)
    second = index_payloads(user_id, ws_a, [payload], vector_store=store, db_path=tmp_db)

    assert len(first["indexed"]) == 1
    assert len(second["skipped"]) == 1
    assert len(store.records) == 1


def test_retrieval_is_strictly_scoped_by_workspace(tmp_path):
    tmp_db = str(tmp_path / "test.db")
    user_id, ws_a, ws_b = _setup_user_and_workspaces(tmp_db)
    store = FakePGVectorStore()

    p_a = chunk_single_file(FakeUpload("alpha.txt", b"Secret alpha metric is 42."), user_id, ws_a)
    p_b = chunk_single_file(FakeUpload("beta.txt", b"Beta report mentions solar energy."), user_id, ws_b)
    index_payloads(user_id, ws_a, [p_a], vector_store=store, db_path=tmp_db)
    index_payloads(user_id, ws_b, [p_b], vector_store=store, db_path=tmp_db)

    hits_a = retrieve_relevant_chunks(user_id, ws_a, "alpha metric", k=5, vector_store=store)
    hits_b = retrieve_relevant_chunks(user_id, ws_b, "alpha metric", k=5, vector_store=store)

    assert [d.metadata["filename"] for d in hits_a] == ["alpha.txt"]
    assert [d.metadata["filename"] for d in hits_b] == ["beta.txt"]
    assert store.last_filter == {"user_id": user_id, "workspace_id": ws_b}


def test_delete_workspace_document_cleans_vector_store_and_registry(tmp_path):
    tmp_db = str(tmp_path / "test.db")
    user_id, ws_a, _ = _setup_user_and_workspaces(tmp_db)
    store = FakePGVectorStore()

    payload = chunk_single_file(FakeUpload("remove_me.txt", b"Temporary document text."), user_id, ws_a)
    res = index_payloads(user_id, ws_a, [payload], vector_store=store, db_path=tmp_db)
    doc_id = res["indexed"][0]["id"]

    deleted_count = delete_workspace_document(doc_id, user_id, ws_a, vector_store=store, db_path=tmp_db)

    assert deleted_count == 1
    assert store.records == {}
    assert db.list_indexed_documents(user_id, ws_a, db_path=tmp_db) == []
