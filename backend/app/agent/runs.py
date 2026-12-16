"""Saved runs. Every step of a run is written to SQLite, so a run can be resumed.

The agent state is plain JSON (goal, shelf, steps, pending call), so it is stored as a JSON
text per run. A run that was waiting for approval, or was cut off by a crash or a closed
browser tab, continues from its last saved step.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path


class RunStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS runs ("
            "run_id TEXT PRIMARY KEY, goal TEXT, status TEXT, state TEXT, updated TEXT)"
        )

    def save(self, run_id: str, state: dict) -> None:
        self.db.execute(
            "INSERT INTO runs (run_id, goal, status, state, updated) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(run_id) DO UPDATE SET status=excluded.status, "
            "state=excluded.state, updated=excluded.updated",
            (run_id, state["goal"], state["status"], json.dumps(state), datetime.now().isoformat()),
        )
        self.db.commit()

    def load(self, run_id: str) -> dict | None:
        row = self.db.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()

        return json.loads(row[0]) if row else None

    def list(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT run_id, goal, status, updated FROM runs ORDER BY updated DESC"
        ).fetchall()

        return [{"run_id": r[0], "goal": r[1], "status": r[2], "updated": r[3]} for r in rows]
