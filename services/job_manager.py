import json
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path("./jobs.db")
_db_lock = threading.Lock()
# Adjust max_workers according to your GPU/CPU capability (1 or 2 at a time is safest)
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="VideoJobWorker")


def _get_db():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _db_lock, _get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,          -- 'queued', 'processing', 'completed', 'failed'
                stage TEXT,                    -- e.g. 'downloading', 'stt_cv', 'gemini', 'indexing'
                progress_percent INTEGER DEFAULT 0,
                total_items INTEGER DEFAULT 1,
                completed_items INTEGER DEFAULT 0,
                results_json TEXT,
                error_message TEXT,
                created_at REAL,
                updated_at REAL
            )
            """
        )
        conn.commit()


init_db()


def create_job(job_type: str, total_items: int = 1) -> str:
    job_id = str(uuid.uuid4())[:8]
    now = time.time()
    with _db_lock, _get_db() as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, job_type, status, stage, progress_percent, total_items, completed_items, created_at, updated_at)
            VALUES (?, ?, 'queued', 'pending', 0, ?, 0, ?, ?)
            """,
            (job_id, job_type, total_items, now, now),
        )
        conn.commit()
    return job_id


def update_job_progress(
    job_id: str,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    progress_percent: Optional[int] = None,
    completed_items: Optional[int] = None,
    results: Optional[Any] = None,
    error: Optional[str] = None,
):
    with _db_lock, _get_db() as conn:
        updates = ["updated_at = ?"]
        params: list[Any] = [time.time()]

        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if stage is not None:
            updates.append("stage = ?")
            params.append(stage)
        if progress_percent is not None:
            updates.append("progress_percent = ?")
            params.append(progress_percent)
        if completed_items is not None:
            updates.append("completed_items = ?")
            params.append(completed_items)
        if results is not None:
            updates.append("results_json = ?")
            params.append(json.dumps(results))
        if error is not None:
            updates.append("error_message = ?")
            params.append(error)

        params.append(job_id)
        sql = f"UPDATE jobs SET {', '.join(updates)} WHERE id = ?"
        conn.execute(sql, params)
        conn.commit()


def get_job(job_id: str) -> Optional[dict[str, Any]]:
    with _db_lock, _get_db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None

        data = dict(row)
        if data.get("results_json"):
            try:
                data["results"] = json.loads(data["results_json"])
            except Exception:
                data["results"] = None
        else:
            data["results"] = None
        data.pop("results_json", None)
        return data


def list_recent_jobs(limit: int = 10) -> list[dict[str, Any]]:
    with _db_lock, _get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        jobs = []
        for r in rows:
            d = dict(r)
            d.pop("results_json", None)
            jobs.append(d)
        return jobs


def submit_background_task(fn, *args, **kwargs):
    """Submits task to the background worker pool."""
    return _executor.submit(fn, *args, **kwargs)