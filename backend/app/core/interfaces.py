"""Small shared types."""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class TraceEvent:
    stage: str
    status: str  # "ok" | "error"
    latency_ms: float
    detail: dict = field(default_factory=dict)


class JsonLLM(Protocol):
    """Anything that can answer a prompt with JSON that follows a schema."""

    model: str

    def generate_json(self, system: str, user: str, schema: dict) -> tuple[str, str]:
        """Return the reply text and the mode used ("json_schema" or "json_object")."""
        ...
