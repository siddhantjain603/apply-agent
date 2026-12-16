"""Gmail drafts. There is no send function anywhere, on purpose.

The real Gmail store arrives in M3. Until then drafts are kept in memory, which is also what
the public demo will use.
"""

from typing import Protocol

from backend.app.schemas.application import Approval, Draft
from backend.app.tools.approval import ApprovalRequired, require


class DraftStore(Protocol):
    def create(self, draft: Draft) -> str:
        """Save a draft and return its id. Nothing is sent."""
        ...


class SimulatedDrafts:
    def __init__(self) -> None:
        self.drafts: dict[str, Draft] = {}

    def create(self, draft: Draft) -> str:
        draft_id = f"sim-{len(self.drafts) + 1}"
        self.drafts[draft_id] = draft

        return draft_id


def create_gmail_draft(draft: Draft, approval: Approval | None, store: DraftStore) -> str:
    """Save an approved draft. The recipient must be set by the user."""
    require(draft, approval)

    if not draft.to or "@" not in draft.to:
        raise ApprovalRequired("the recipient must be typed or confirmed by the user")

    return store.create(draft)
