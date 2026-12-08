"""SQLite persistence layer for users, workspaces, conversations, messages, and document registry."""

import hashlib
import json
import os
import sqlite3
from typing import Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "app_data.db")
_PASSWORD_SALT = "ai_projects_secure_salt_2026"


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign keys enabled."""
    target_path = db_path or DB_PATH
    conn = sqlite3.connect(target_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Initialize application tables if they do not exist."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS workspaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                workspace_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS indexed_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                workspace_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 1,
                word_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                chunk_ids_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, workspace_id, file_hash),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
            );
            """
        )
        # Migrate legacy messages table if sources_json column is missing
        cols = {row["name"] for row in cursor.execute("PRAGMA table_info(messages)").fetchall()}
        if "sources_json" not in cols:
            cursor.execute("ALTER TABLE messages ADD COLUMN sources_json TEXT")
        conn.commit()
    finally:
        conn.close()


def hash_password(password: str) -> str:
    """Hash a plaintext password using SHA-256 and the application salt."""
    return hashlib.sha256(f"{password}{_PASSWORD_SALT}".encode("utf-8")).hexdigest()


def create_user(username: str, password: str, db_path: Optional[str] = None) -> tuple[bool, str]:
    """Create a new user and a default workspace."""
    normalized = username.strip().lower()
    if not normalized or not password:
        return False, "Username and password are required."

    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (normalized, hash_password(password)),
        )
        user_id = cursor.lastrowid
        cursor.execute(
            "INSERT INTO workspaces (user_id, name, description) VALUES (?, ?, ?)",
            (user_id, "Default Workspace", "General workspace for daily tasks"),
        )
        conn.commit()
        return True, "Account created successfully!"
    except sqlite3.IntegrityError:
        return False, "Username already exists. Please choose another."
    finally:
        conn.close()


def authenticate_user(username: str, password: str, db_path: Optional[str] = None) -> Optional[dict]:
    """Verify credentials and return user info dict or None."""
    normalized = username.strip().lower()
    conn = get_db_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (normalized,),
        ).fetchone()
        if row and row["password_hash"] == hash_password(password):
            return {"id": row["id"], "username": row["username"]}
        return None
    finally:
        conn.close()


def get_user_workspaces(user_id: int, db_path: Optional[str] = None) -> list[dict]:
    """Return all workspaces belonging to a user."""
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, name, description FROM workspaces WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def create_workspace(
    user_id: int, name: str, description: str = "", db_path: Optional[str] = None
) -> Optional[int]:
    """Create a new workspace for a user and return its ID."""
    clean_name = name.strip()
    if not clean_name:
        return None
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO workspaces (user_id, name, description) VALUES (?, ?, ?)",
            (user_id, clean_name, description.strip()),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def create_conversation(
    user_id: int, workspace_id: int, title: str = "New Chat", db_path: Optional[str] = None
) -> int:
    """Create a new conversation inside a workspace."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO conversations (user_id, workspace_id, title) VALUES (?, ?, ?)",
            (user_id, workspace_id, title),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_conversations(user_id: int, workspace_id: int, db_path: Optional[str] = None) -> list[dict]:
    """List conversations for a user and workspace ordered by most recently updated."""
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, title, updated_at
            FROM conversations
            WHERE user_id = ? AND workspace_id = ?
            ORDER BY updated_at DESC, id DESC
            """,
            (user_id, workspace_id),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_conversation_messages(conversation_id: int, db_path: Optional[str] = None) -> list[dict]:
    """Return ordered messages (with parsed sources if present) for a conversation."""
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT role, content, sources_json, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
        results = []
        for row in rows:
            item = {"role": row["role"], "content": row["content"], "created_at": row["created_at"]}
            if row["sources_json"]:
                try:
                    item["sources"] = json.loads(row["sources_json"])
                except json.JSONDecodeError:
                    item["sources"] = []
            else:
                item["sources"] = []
            results.append(item)
        return results
    finally:
        conn.close()


def save_message(
    conversation_id: int,
    role: str,
    content: str,
    sources: Optional[list[dict]] = None,
    db_path: Optional[str] = None,
) -> None:
    """Persist a chat message and touch the parent conversation timestamp."""
    sources_json = json.dumps(sources) if sources else None
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, sources_json) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, sources_json),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (conversation_id,),
        )
        conn.commit()
    finally:
        conn.close()


def update_conversation_title(conversation_id: int, title: str, db_path: Optional[str] = None) -> None:
    """Rename a conversation."""
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (title, conversation_id),
        )
        conn.commit()
    finally:
        conn.close()


def delete_conversation(conversation_id: int, db_path: Optional[str] = None) -> None:
    """Delete a conversation and its messages via cascade."""
    conn = get_db_connection(db_path)
    try:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        conn.commit()
    finally:
        conn.close()


def search_messages(
    user_id: int, query: str, workspace_id: Optional[int] = None, db_path: Optional[str] = None
) -> list[dict]:
    """Search conversation titles and message contents for a keyword."""
    term = query.strip()
    if not term:
        return []
    like_term = f"%{term}%"
    conn = get_db_connection(db_path)
    try:
        sql = """
            SELECT m.id, m.conversation_id, m.role, m.content, m.created_at,
                   c.title AS conversation_title, w.name AS workspace_name
            FROM messages m
            JOIN conversations c ON m.conversation_id = c.id
            JOIN workspaces w ON c.workspace_id = w.id
            WHERE c.user_id = ?
              AND (m.content LIKE ? OR c.title LIKE ?)
        """
        params: list = [user_id, like_term, like_term]
        if workspace_id is not None:
            sql += " AND c.workspace_id = ?"
            params.append(workspace_id)
        sql += " ORDER BY m.created_at DESC, m.id DESC LIMIT 30"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def is_document_indexed(
    user_id: int, workspace_id: int, file_hash: str, db_path: Optional[str] = None
) -> bool:
    """Return True if a file with the same SHA-256 hash is already indexed in the workspace."""
    conn = get_db_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT 1 FROM indexed_documents
            WHERE user_id = ? AND workspace_id = ? AND file_hash = ?
            """,
            (user_id, workspace_id, file_hash),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def register_indexed_document(
    user_id: int,
    workspace_id: int,
    filename: str,
    file_hash: str,
    page_count: int,
    word_count: int,
    chunk_ids: list[str],
    db_path: Optional[str] = None,
) -> int:
    """Record an indexed document and its pgvector chunk IDs in SQLite."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO indexed_documents
                (user_id, workspace_id, filename, file_hash, page_count, word_count, chunk_count, chunk_ids_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                workspace_id,
                filename,
                file_hash,
                page_count,
                word_count,
                len(chunk_ids),
                json.dumps(chunk_ids),
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def list_indexed_documents(
    user_id: int, workspace_id: int, db_path: Optional[str] = None
) -> list[dict]:
    """List all persisted RAG documents for a user workspace."""
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, filename, file_hash, page_count, word_count, chunk_count, chunk_ids_json, created_at
            FROM indexed_documents
            WHERE user_id = ? AND workspace_id = ?
            ORDER BY id DESC
            """,
            (user_id, workspace_id),
        ).fetchall()
        docs = []
        for row in rows:
            item = dict(row)
            item["chunk_ids"] = json.loads(item.pop("chunk_ids_json"))
            docs.append(item)
        return docs
    finally:
        conn.close()


def delete_indexed_document_record(
    doc_id: int, user_id: int, workspace_id: int, db_path: Optional[str] = None
) -> list[str]:
    """Delete a registered document row and return its chunk IDs for vector-store cleanup."""
    conn = get_db_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT chunk_ids_json FROM indexed_documents
            WHERE id = ? AND user_id = ? AND workspace_id = ?
            """,
            (doc_id, user_id, workspace_id),
        ).fetchone()
        if not row:
            return []
        chunk_ids = json.loads(row["chunk_ids_json"])
        conn.execute(
            "DELETE FROM indexed_documents WHERE id = ? AND user_id = ? AND workspace_id = ?",
            (doc_id, user_id, workspace_id),
        )
        conn.commit()
        return chunk_ids
    finally:
        conn.close()


init_db()
