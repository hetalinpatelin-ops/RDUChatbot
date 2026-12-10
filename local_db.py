#!/usr/bin/env python3
"""
SQLite-backed feedback and log persistence (local database, no Supabase).
Replaces feedback_store.py for Compute Engine deployment.
"""

import sqlite3
import json
import logging
import os
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

DB_PATH = os.getenv("LOCAL_DB_PATH", "/app/data/local.db")


def _get_conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback_text TEXT NOT NULL,
            source TEXT DEFAULT 'user_feedback',
            file_id TEXT,
            file_name TEXT,
            timestamp TEXT,
            meta TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            level TEXT,
            message TEXT,
            source TEXT,
            timestamp TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    return conn


def is_configured() -> bool:
    """Always True for SQLite local DB."""
    return True


def add_feedback(text: str, metadata: Dict) -> bool:
    """Persist feedback to SQLite."""
    try:
        conn = _get_conn()
        conn.execute(
            """
            INSERT INTO feedback (feedback_text, source, file_id, file_name, timestamp, meta)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                text,
                metadata.get("source", "user_feedback"),
                metadata.get("file_id"),
                metadata.get("file_name"),
                metadata.get("timestamp") or datetime.now().isoformat(),
                json.dumps(metadata),
            ),
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error("SQLite insert failed: %s", e)
        return False


def fetch_recent(limit: int = 50) -> List[Dict]:
    """Fetch recent feedback entries from SQLite."""
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT * FROM feedback ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.error("SQLite fetch failed: %s", e)
        return []


def delete_feedback(feedback_id: int) -> bool:
    """Delete a feedback entry from SQLite by its ID."""
    try:
        conn = _get_conn()
        conn.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error("SQLite delete failed: %s", e)
        return False


def update_feedback(feedback_id: int, new_text: str) -> bool:
    """Update a feedback entry's text in SQLite."""
    try:
        conn = _get_conn()
        conn.execute(
            "UPDATE feedback SET feedback_text = ?, timestamp = ? WHERE id = ?",
            (new_text, datetime.now().isoformat(), feedback_id),
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error("SQLite update failed: %s", e)
        return False


def rehydrate_chroma(rag_pipeline) -> int:
    """Load feedback from SQLite into local ChromaDB on startup."""
    if not rag_pipeline:
        return 0
    try:
        rows = fetch_recent(limit=1000)
        count = 0
        for row in rows:
            text = row.get("feedback_text") or ""
            if not text.strip():
                continue
            meta = json.loads(row.get("meta") or "{}") if row.get("meta") else {}
            meta["file_id"] = meta.get("file_id") or row.get("file_id") or f"feedback::{row['id']}"
            meta["file_name"] = meta.get("file_name") or row.get("file_name")
            meta["source"] = meta.get("source") or row.get("source", "user_feedback")
            meta["timestamp"] = meta.get("timestamp") or row.get("timestamp")
            ok = rag_pipeline.add_document(text, meta, chunk=True, replace_existing=False)
            if ok:
                count += 1
        if count:
            logger.info("Rehydrated %d feedback entries from SQLite into ChromaDB", count)
        return count
    except Exception as e:
        logger.error("SQLite rehydrate failed: %s", e)
        return 0


def add_log(level: str, message: str, source: str = "app") -> bool:
    """Add a log entry to SQLite."""
    try:
        conn = _get_conn()
        conn.execute(
            """
            INSERT INTO logs (level, message, source, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (level, message, source, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error("SQLite log insert failed: %s", e)
        return False


def fetch_logs(limit: int = 100) -> List[Dict]:
    """Fetch recent log entries from SQLite."""
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT * FROM logs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.error("SQLite log fetch failed: %s", e)
        return []
