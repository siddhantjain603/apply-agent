"""Run the agent on a goal and print its trace. Needs GROQ_API_KEY in .env.

uv run python -m scripts.run_agent "Find the best job for me and write an application mail"
uv run python -m scripts.run_agent "..." --resume data/samples/jane_doe.json --max-steps 12

When a tool needs approval the script shows the exact content and asks. Nothing is sent: the
only Gmail action is saving a draft. Drafts are simulated unless you pass --gmail.
Every step is saved in data/runs.db, so a run can be continued with --resume-run.
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from backend.app.agent.graph import DONE, NEEDS_APPROVAL, Agent
from backend.app.agent.runs import RunStore
from backend.app.core.llm import GroqJson
from backend.app.schemas.application import Draft
from backend.app.schemas.resume import Resume
from backend.app.tools.approval import approve
from backend.app.tools.gmail import SimulatedDrafts
from backend.app.tools.jobs import load_jobs
from backend.app.tools.registry import build_registry
from backend.app.tools.tracker import Tracker

ROOT = Path(__file__).resolve().parents[1]


def show(state: dict, shown: int) -> int:
    for step in state["steps"][shown:]:
        mark = "ok " if step["ok"] else "ERR"
        name = step["tool"] or "finish"
        print(f"[{step['step']:>2}] {mark} {name:<18} {step['ms']:>5} ms  {step['text'][:160]}")

    return len(state["steps"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the apply-agent on a goal.")
    parser.add_argument("goal", nargs="?", default="")
    parser.add_argument("--resume", default=str(ROOT / "data" / "samples" / "jane_doe.json"))
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--resume-run", help="continue a saved run by its id (goal is ignored)")
    parser.add_argument("--gmail", action="store_true", help="save drafts to real Gmail drafts")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    if not os.getenv("GROQ_API_KEY"):
        print("Set GROQ_API_KEY in .env first.")
        return 2

    llm = GroqJson()
    store = SimulatedDrafts()

    if args.gmail:
        from backend.app.tools.gmail_real import GmailDrafts, build_service

        store = GmailDrafts(build_service(ROOT / "credentials.json", ROOT / "token.json"))

    registry = build_registry(llm, store, Tracker(), load_jobs())
    runs = RunStore(ROOT / "data" / "runs.db")
    agent = Agent(llm, registry, max_steps=args.max_steps, runs=runs)
    resume = Resume.model_validate_json(Path(args.resume).read_text("utf-8"))
    if args.resume_run:
        state = agent.resume(args.resume_run)
    elif args.goal:
        state = agent.run(args.goal, {"resume": resume.model_dump()})
    else:
        print("Give a goal, or --resume-run RUN_ID.")
        return 2

    print(f"Run id: {state['run_id']}  (continue later with --resume-run {state['run_id']})")
    shown = show(state, 0)

    while state["status"] == NEEDS_APPROVAL:
        pending = state["pending"]
        print(f"\nApproval needed for {pending['tool']}:")
        print(json.dumps(pending["args"], indent=2, ensure_ascii=False))

        if pending["tool"] == "create_gmail_draft":
            draft = Draft.model_validate(pending["args"]["draft"])

            if not draft.to:
                draft.to = input("Recipient email (typed by you): ").strip()
                pending["args"]["draft"]["to"] = draft.to

            item = draft
        else:
            from backend.app.schemas.application import Application

            item = Application.model_validate(pending["args"])

        if input("Approve? [y/N] ").strip().lower() == "y":
            state = agent.approve(state, approve(item))
        else:
            state = agent.reject(state, "declined in the terminal")

        shown = show(state, shown)

    print(
        f"\nStatus: {state['status']}, steps {state['step_count']}, about {state['tokens']} tokens"
    )

    if state["error"]:
        print(state["error"])

    if state["answer"]:
        print(f"\n{state['answer']}")

    if getattr(store, "drafts", None):
        print(f"\n{len(store.drafts)} simulated draft(s) saved. Nothing was sent.")

    return 0 if state["status"] == DONE else 1


if __name__ == "__main__":
    raise SystemExit(main())
