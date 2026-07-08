"""Persistent SQLite storage for the SFT dataset lifecycle.

Each example is stored with a content-based SHA256 hash.  The lifecycle is:
    pending -> training -> completed | rejected

A single ``priority`` column controls ordering.  Retraining is handled via
``needs_retraining`` / ``retrain_after`` without changing the ``completed``
status.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATUS_PENDING = "pending"
STATUS_TRAINING = "training"
STATUS_COMPLETED = "completed"
STATUS_REJECTED = "rejected"


class TrainingDatabase:
    """SQLite-backed lifecycle manager for SFT training examples."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS training_examples (
                    content_hash TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'pending',
                    messages TEXT NOT NULL,
                    source TEXT,
                    source_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 50,
                    reserved_at TEXT,
                    last_trained_at TEXT,
                    last_trained_model TEXT,
                    times_trained INTEGER NOT NULL DEFAULT 0,
                    needs_retraining INTEGER NOT NULL DEFAULT 0,
                    retrain_after TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_examples_status_priority
                    ON training_examples(status, priority DESC, created_at ASC);

                CREATE INDEX IF NOT EXISTS idx_examples_reserved_at
                    ON training_examples(reserved_at);

                CREATE TABLE IF NOT EXISTS training_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content_hash TEXT NOT NULL,
                    model_version TEXT,
                    checkpoint_dir TEXT,
                    loss_start REAL,
                    loss_end REAL,
                    learning_rate_start REAL,
                    learning_rate_end REAL,
                    global_step_start INTEGER,
                    global_step_end INTEGER,
                    duration_seconds REAL,
                    samples INTEGER,
                    batch_size INTEGER,
                    effective_batch_size INTEGER,
                    gradient_accumulation INTEGER,
                    trained_at TEXT NOT NULL,
                    FOREIGN KEY (content_hash) REFERENCES training_examples(content_hash)
                );

                CREATE INDEX IF NOT EXISTS idx_history_hash
                    ON training_history(content_hash);

                CREATE INDEX IF NOT EXISTS idx_history_trained_at
                    ON training_history(trained_at);
                """
            )
            conn.commit()

    @staticmethod
    def compute_content_hash(messages: list[dict[str, str]]) -> str:
        """Compute a stable SHA256 hash over message roles and contents."""
        normalized = [{"role": m.get("role", ""), "content": m.get("content", "")} for m in messages]
        payload = json.dumps(normalized, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def upsert_example(
        self,
        messages: list[dict[str, str]],
        source: str | None = None,
        source_id: str | None = None,
        status: str = STATUS_PENDING,
        priority: int = 50,
    ) -> tuple[str, bool]:
        """Insert a new example or update metadata if the hash already exists.

        Existing examples keep their current status/history; only source and
        priority are refreshed for duplicates.

        Returns (content_hash, is_new).
        """
        content_hash = self.compute_content_hash(messages)
        messages_json = json.dumps(messages, ensure_ascii=False)
        now = self._now()

        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT status FROM training_examples WHERE content_hash = ?",
                (content_hash,),
            )
            row = cursor.fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO training_examples (
                        content_hash, status, messages, source, source_id,
                        created_at, updated_at, priority
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        content_hash,
                        status,
                        messages_json,
                        source,
                        source_id,
                        now,
                        now,
                        priority,
                    ),
                )
                is_new = True
            else:
                # Refresh source/priority for duplicates, but never downgrade
                # from completed/rejected back to pending.
                conn.execute(
                    """
                    UPDATE training_examples
                    SET source = COALESCE(?, source),
                        source_id = COALESCE(?, source_id),
                        priority = MAX(priority, ?),
                        updated_at = ?
                    WHERE content_hash = ?
                    """,
                    (source, source_id, priority, now, content_hash),
                )
                is_new = False
            conn.commit()
        return content_hash, is_new

    def get_pending_chunk(
        self,
        chunk_size: int = 50,
        order_by: str = "priority DESC, created_at ASC",
    ) -> list[dict[str, Any]]:
        """Atomically reserve the next pending chunk and return it.

        The returned examples are marked as ``training`` and ``reserved_at`` is
        set in a single transaction.
        """
        now = self._now()
        # SQLite does not support ORDER BY + LIMIT inside UPDATE, so we select
        # the hashes first and update them in a transaction.
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                SELECT content_hash, messages, source, source_id, priority
                FROM training_examples
                WHERE status = 'pending'
                ORDER BY {order_by}
                LIMIT ?
                """,
                (chunk_size,),
            )
            rows = cursor.fetchall()
            if not rows:
                return []

            hashes = [row["content_hash"] for row in rows]
            placeholders = ",".join("?" for _ in hashes)
            conn.execute(
                f"""
                UPDATE training_examples
                SET status = 'training',
                    reserved_at = ?,
                    updated_at = ?
                WHERE content_hash IN ({placeholders})
                """,
                (now, now, *hashes),
            )
            conn.commit()

        return [
            {
                "content_hash": row["content_hash"],
                "messages": json.loads(row["messages"]),
                "source": row["source"],
                "source_id": row["source_id"],
                "priority": row["priority"],
            }
            for row in rows
        ]

    def mark_completed(
        self,
        examples: list[dict[str, Any]],
        history: dict[str, Any] | None = None,
        model_version: str | None = None,
    ) -> None:
        """Mark examples as completed and record training history."""
        if not examples:
            return

        now = self._now()
        history = history or {}
        hashes = [ex["content_hash"] for ex in examples]
        placeholders = ",".join("?" for _ in hashes)

        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE training_examples
                SET status = 'completed',
                    last_trained_at = ?,
                    last_trained_model = COALESCE(?, last_trained_model),
                    times_trained = times_trained + 1,
                    updated_at = ?
                WHERE content_hash IN ({placeholders})
                """,
                (now, model_version, now, *hashes),
            )

            for ex in examples:
                conn.execute(
                    """
                    INSERT INTO training_history (
                        content_hash, model_version, checkpoint_dir,
                        loss_start, loss_end, learning_rate_start, learning_rate_end,
                        global_step_start, global_step_end, duration_seconds,
                        samples, batch_size, effective_batch_size, gradient_accumulation,
                        trained_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ex["content_hash"],
                        history.get("model_version"),
                        history.get("checkpoint_dir"),
                        history.get("loss_start"),
                        history.get("loss_end"),
                        history.get("learning_rate_start"),
                        history.get("learning_rate_end"),
                        history.get("global_step_start"),
                        history.get("global_step_end"),
                        history.get("duration_seconds"),
                        history.get("samples"),
                        history.get("batch_size"),
                        history.get("effective_batch_size"),
                        history.get("gradient_accumulation"),
                        now,
                    ),
                )
            conn.commit()

    def mark_rejected(self, content_hashes: list[str], reason: str | None = None) -> None:
        """Mark examples as rejected (e.g. low quality or unparseable)."""
        if not content_hashes:
            return

        now = self._now()
        placeholders = ",".join("?" for _ in content_hashes)
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE training_examples
                SET status = 'rejected', updated_at = ?, reserved_at = NULL
                WHERE content_hash IN ({placeholders})
                """,
                (now, *content_hashes),
            )
            conn.commit()

    def reset_stale_training(self, stale_after_minutes: int = 120) -> list[str]:
        """Reset training examples whose reservation timed out back to pending.

        Called at scheduler start to recover from crashes.
        """
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT content_hash, reserved_at
                FROM training_examples
                WHERE status = 'training'
                """
            )
            stale_hashes = []
            for row in cursor.fetchall():
                reserved_at = row["reserved_at"]
                if reserved_at is None:
                    stale_hashes.append(row["content_hash"])
                    continue
                try:
                    reserved_dt = datetime.fromisoformat(reserved_at)
                    elapsed = (now - reserved_dt).total_seconds() / 60.0
                    if elapsed > stale_after_minutes:
                        stale_hashes.append(row["content_hash"])
                except ValueError:
                    stale_hashes.append(row["content_hash"])

            if stale_hashes:
                placeholders = ",".join("?" for _ in stale_hashes)
                conn.execute(
                    f"""
                    UPDATE training_examples
                    SET status = 'pending',
                        reserved_at = NULL,
                        updated_at = ?
                    WHERE content_hash IN ({placeholders})
                    """,
                    (self._now(), *stale_hashes),
                )
                conn.commit()
            return stale_hashes

    def count_by_status(self) -> dict[str, int]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT status, COUNT(*) as cnt
                FROM training_examples
                GROUP BY status
                """
            )
            return {row["status"]: row["cnt"] for row in cursor.fetchall()}

    def export_chunk_to_jsonl(
        self,
        examples: list[dict[str, Any]],
        output_path: str | Path,
    ) -> Path:
        """Write a chunk to a temporary JSONL file for the HuggingFace trainer."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps({"messages": ex["messages"]}, ensure_ascii=False) + "\n")
        return output_path

    def import_existing_sft_jsonl(
        self,
        jsonl_path: str | Path,
        source: str = "legacy_sft_jsonl",
        priority: int = 50,
    ) -> tuple[int, int]:
        """Import an existing JSONL dataset without data loss.

        Returns (imported, duplicates).  Inserts are batched in a single
        transaction for performance.
        """
        jsonl_path = Path(jsonl_path)
        if not jsonl_path.exists():
            return 0, 0

        # Collect hashes first to avoid per-row DB roundtrips.
        # Use a dict to deduplicate within the JSONL itself.
        items: dict[str, str] = {}
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                messages = obj.get("messages") or obj.get("conversations")
                if not messages:
                    continue
                content_hash = self.compute_content_hash(messages)
                if content_hash not in items:
                    items[content_hash] = json.dumps(messages, ensure_ascii=False)

        if not items:
            return 0, 0

        # Check existing hashes in batches to stay within SQLite variable limits.
        existing: set[str] = set()
        batch_size = 900
        all_hashes = list(items.keys())
        with self._connect() as conn:
            for i in range(0, len(all_hashes), batch_size):
                batch_hashes = all_hashes[i : i + batch_size]
                placeholders = ",".join("?" for _ in batch_hashes)
                cursor = conn.execute(
                    f"SELECT content_hash FROM training_examples WHERE content_hash IN ({placeholders})",
                    batch_hashes,
                )
                existing.update({row[0] for row in cursor.fetchall()})

        imported = 0
        duplicates = 0
        now = self._now()
        new_rows = []
        for content_hash, messages_json in items.items():
            if content_hash in existing:
                duplicates += 1
                continue
            new_rows.append(
                (
                    content_hash,
                    STATUS_PENDING,
                    messages_json,
                    source,
                    now,
                    now,
                    priority,
                )
            )
            imported += 1

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO training_examples (
                    content_hash, status, messages, source,
                    created_at, updated_at, priority
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                new_rows,
            )
            conn.commit()
        return imported, duplicates

    def get_example(self, content_hash: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT * FROM training_examples WHERE content_hash = ?",
                (content_hash,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return dict(row)

    def get_history_for_example(self, content_hash: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT * FROM training_history
                WHERE content_hash = ?
                ORDER BY trained_at ASC
                """,
                (content_hash,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) as pending,
                    SUM(CASE WHEN status = 'training' THEN 1 ELSE 0 END) as training,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN status = 'rejected' THEN 1 ELSE 0 END) as rejected,
                    SUM(times_trained) as total_trainings,
                    COUNT(CASE WHEN needs_retraining = 1 THEN 1 END) as needs_retraining
                FROM training_examples
                """
            )
            row = cursor.fetchone()
            return {
                "total": row["total"] or 0,
                "pending": row["pending"] or 0,
                "training": row["training"] or 0,
                "completed": row["completed"] or 0,
                "rejected": row["rejected"] or 0,
                "total_trainings": row["total_trainings"] or 0,
                "needs_retraining": row["needs_retraining"] or 0,
            }

    def close(self) -> None:
        """No-op; connections are short-lived.  Provided for API symmetry."""
        pass
