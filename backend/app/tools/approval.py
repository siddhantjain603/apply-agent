"""Human approval. An approval is tied to the exact content, so any edit voids it."""

import hashlib
import json

from pydantic import BaseModel

from backend.app.schemas.application import Approval


class ApprovalRequired(Exception):
    """An action that needs a human yes was attempted without a valid one."""


def content_hash(item: BaseModel) -> str:
    canonical = json.dumps(item.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def approve(item: BaseModel) -> Approval:
    """Called by the user interface when the person presses approve. Never by an agent."""
    return Approval(content_hash=content_hash(item))


def require(item: BaseModel, approval: Approval | None) -> None:
    if approval is None:
        raise ApprovalRequired("a human approval is required")

    if approval.content_hash != content_hash(item):
        raise ApprovalRequired("the content changed after it was approved")
