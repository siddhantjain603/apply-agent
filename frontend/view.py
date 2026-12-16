"""Logic for the page, apart from Streamlit so it can be tested without a browser."""

import json
import re

from backend.app.agent.graph import (
    DONE,
    FAILED,
    NEEDS_APPROVAL,
    OUT_OF_BUDGET,
    STEP_LIMIT,
    Agent,
)
from backend.app.agent.runs import RunStore
from backend.app.schemas.application import Draft, GroundingReport, JobPosting
from backend.app.schemas.resume import Resume
from backend.app.tools.drafting import check_grounding
from backend.app.tools.gmail import SimulatedDrafts
from backend.app.tools.jobs import load_jobs
from backend.app.tools.registry import build_registry
from backend.app.tools.tracker import Tracker

STATUS_TEXT = {
    DONE: "Finished",
    NEEDS_APPROVAL: "Waiting for your approval",
    STEP_LIMIT: "Stopped: step limit reached",
    OUT_OF_BUDGET: "Stopped: token budget used",
    FAILED: "Stopped: the model call failed",
    "running": "Running",
}


class DemoLLM:
    """A scripted stand-in for the model, so the page works with no key and burns no quota.

    It reads how many steps have happened and replies with the next planned action. It is for
    showing the interface. It does not decide anything.
    """

    model = "demo-script"
    PLAN = (
        ("search_jobs", {"query": "backend api python postgresql"}),
        ("match_skills", {"resume": "$resume", "job": "$job:job-002"}),
        ("draft_email", {"resume": "$resume", "job": "$job:job-002", "match": "$match:job-002"}),
        (
            "check_grounding",
            {"draft": "$draft:job-002", "resume": "$resume", "job": "$job:job-002"},
        ),
        ("create_gmail_draft", {"draft": "$draft:job-002"}),
    )

    def generate_json(self, system, user, schema):
        if "write a short, honest application email" in system:
            reply = {
                "subject": "Application: Backend Engineer",
                "body": "Hello,\n\nI would like to apply for the Backend Engineer role. "
                "I work with Python and SQL and have experience moving data pipelines to "
                "production.\n\nThank you for your time.",
            }
        else:
            history = user.split("STEPS SO FAR:")[1].strip()
            index = len(re.findall(r"^\d+\. ", history, re.MULTILINE))

            if index >= len(self.PLAN):
                reply = {
                    "thought": "The draft is saved.",
                    "action": "finish",
                    "tool": None,
                    "args_json": None,
                    "answer": "The application draft is ready for you.",
                }
            else:
                tool, args = self.PLAN[index]
                reply = {"thought": f"Step {index + 1}: {tool}", "action": "call", "tool": tool,
                         "args_json": json.dumps(args), "answer": None}  # fmt: skip

        return json.dumps(reply), "json_schema"


def build_agent(llm, max_steps: int = 15, db_path=":memory:") -> tuple[Agent, SimulatedDrafts]:
    store = SimulatedDrafts()
    registry = build_registry(llm, store, Tracker(), load_jobs())

    return Agent(llm, registry, max_steps=max_steps, runs=RunStore(db_path)), store


def _result(step: dict) -> str:
    if step["ok"]:
        return "ok"

    return "waiting" if step["text"].startswith("waiting for a human") else "problem"


def step_rows(state: dict) -> list[dict]:
    return [
        {
            "step": s["step"],
            "what": s["tool"] or "finish",
            "result": _result(s),
            "ms": s["ms"],
            "detail": s["text"][:200],
        }
        for s in state["steps"]
    ]


def pending_draft(state: dict) -> Draft | None:
    pending = state.get("pending")

    if state["status"] != NEEDS_APPROVAL or not pending or pending["tool"] != "create_gmail_draft":
        return None

    return Draft.model_validate(pending["args"]["draft"])


def with_recipient(state: dict, to: str) -> Draft:
    """Put the recipient typed by the user into the waiting call. Returns the final draft."""
    state["pending"]["args"]["draft"]["to"] = to.strip()

    return Draft.model_validate(state["pending"]["args"]["draft"])


def grounding_for(state: dict, draft: Draft) -> GroundingReport | None:
    job_id = draft.job_id
    job = state["shelf"].get(f"job:{job_id}")

    if job is None:
        return None

    return check_grounding(
        draft, Resume.model_validate(state["shelf"]["resume"]), JobPosting.model_validate(job)
    )
