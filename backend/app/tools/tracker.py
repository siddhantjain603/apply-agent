"""Saved applications, kept in a small JSON file."""

import json
from pathlib import Path

from backend.app.schemas.application import Application, Approval
from backend.app.tools.approval import require


class Tracker:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.items: dict[str, Application] = {}

        if path and path.exists():
            data = json.loads(path.read_text("utf-8"))
            self.items = {item["job_id"]: Application(**item) for item in data}

    def save(self, application: Application, approval: Approval | None) -> Application:
        require(application, approval)
        self.items[application.job_id] = application

        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = [item.model_dump() for item in self.items.values()]
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        return application
