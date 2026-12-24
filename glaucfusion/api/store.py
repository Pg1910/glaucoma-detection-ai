"""Case history in a local SQLite file. Nothing leaves this computer."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


class CaseStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, created TEXT NOT NULL, label TEXT NOT NULL,"
                " eye TEXT, decision TEXT NOT NULL, score REAL, vcdr REAL, result TEXT NOT NULL)"
            )

    def add(self, label: str, result: dict) -> dict:
        case = {"id": uuid.uuid4().hex[:12], "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "label": label}
        nerve, risk = result.get("nerve"), result.get("risk")
        row = (
            case["id"],
            case["created"],
            label,
            result.get("eye"),
            result["decision"]["code"],
            risk["score"] if risk else None,
            nerve["metrics"]["vcdr"] if nerve and risk else None,  # no measurement from a refused photograph
            json.dumps(result),
        )
        with self.lock, self.db:
            self.db.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?)", row)
        return case | result

    def list(self, limit: int = 200) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id, created, label, eye, decision, score, vcdr FROM cases ORDER BY created DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get(self, case_id: str) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT id, created, label, result FROM cases WHERE id=?", (case_id,)).fetchone()
        return {"id": r["id"], "created": r["created"], "label": r["label"], **json.loads(r["result"])} if r else None

    def delete(self, case_id: str) -> bool:
        with self.lock, self.db:
            return self.db.execute("DELETE FROM cases WHERE id=?", (case_id,)).rowcount > 0
