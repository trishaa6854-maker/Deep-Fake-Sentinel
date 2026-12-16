import json
import sqlite3
from datetime import datetime, timezone
from app.core.config import settings
from app.schemas.forensics import JobStatus

DB_PATH = str(settings.BASE_DIR / "sentinel.db")

def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

async def init_db():
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_records (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                media_type TEXT NOT NULL,
                sha256_hash TEXT NOT NULL,
                progress TEXT DEFAULT '0%',
                error_message TEXT,
                report_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()

def create_record(
    record_id: str,
    status: JobStatus,
    media_type: str,
    sha256_hash: str,
    progress: str = "0%",
    report_dict: dict | None = None,
):
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO analysis_records
            (id, status, media_type, sha256_hash, progress, report_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                status.value,
                media_type,
                sha256_hash,
                progress,
                json.dumps(report_dict) if report_dict else None,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()

def update_record(
    record_id: str,
    status: JobStatus,
    progress: str,
    error_message: str | None = None,
    report_dict: dict | None = None,
):
    with _get_conn() as conn:
        conn.execute(
            """
            UPDATE analysis_records
            SET status = ?, progress = ?, error_message = ?, report_json = ?
            WHERE id = ?
            """,
            (
                status.value,
                progress,
                error_message,
                json.dumps(report_dict) if report_dict else None,
                record_id,
            ),
        )
        conn.commit()

def fetch_record(record_id: str) -> dict | None:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM analysis_records WHERE id = ?", (record_id,)
        ).fetchone()
        if not row:
            return None
        data = dict(row)
        if data["report_json"]:
            data["report_json"] = json.loads(data["report_json"])
        return data

def list_records(limit: int = 50) -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, status, media_type, sha256_hash, progress, created_at, report_json "
            "FROM analysis_records ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        records = []
        for row in rows:
            data = dict(row)
            data["report_json"] = json.loads(data["report_json"]) if data["report_json"] else None
            records.append(data)
        return records