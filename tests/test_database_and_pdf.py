"""Unit tests for SQLite persistence and ReportLab PDF export."""

import database as db
from pdf_generator import generate_pdf_report


def test_sqlite_user_workspace_conversation_and_search(tmp_path):
    tmp_db = str(tmp_path / "app.db")
    db.init_db(tmp_db)

    ok, _ = db.create_user("bob", "pass1234", db_path=tmp_db)
    assert ok
    user = db.authenticate_user("bob", "pass1234", db_path=tmp_db)
    assert user is not None

    workspaces = db.get_user_workspaces(user["id"], db_path=tmp_db)
    assert len(workspaces) == 1
    ws_id = workspaces[0]["id"]

    conv_id = db.create_conversation(user["id"], ws_id, "RAG Architecture", db_path=tmp_db)
    db.save_message(conv_id, "user", "Explain pgvector indexing", db_path=tmp_db)
    db.save_message(
        conv_id,
        "assistant",
        "pgvector stores chunk embeddings in PostgreSQL.",
        sources=[{"type": "document", "filename": "notes.pdf", "page": 2}],
        db_path=tmp_db,
    )

    history = db.get_conversation_messages(conv_id, db_path=tmp_db)
    assert len(history) == 2
    assert history[1]["sources"][0]["filename"] == "notes.pdf"

    hits = db.search_messages(user["id"], "PostgreSQL", workspace_id=ws_id, db_path=tmp_db)
    assert len(hits) == 1
    assert hits[0]["conversation_id"] == conv_id


def test_generate_pdf_report_returns_valid_pdf_bytes():
    pdf_buffer = generate_pdf_report(
        title="Executive Summary",
        content="# Overview\n\n- **Growth**: 25%\n- `pgvector` enabled\n",
        workspace_name="Research",
        author="Bob",
        sources=[
            {"type": "document", "filename": "report.pdf", "page": 3},
            {"type": "web", "title": "Docs", "link": "https://example.com"},
        ],
    )
    raw = pdf_buffer.read()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 500
