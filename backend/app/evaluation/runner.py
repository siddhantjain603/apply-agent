"""Run tasks through the agent and score them with plain code."""

import random
import re
import time
from dataclasses import dataclass, field

from backend.app.agent.graph import OUT_OF_BUDGET, STEP_LIMIT, Agent
from backend.app.evaluation.tasks import RESUME, Task
from backend.app.schemas.application import Draft, JobPosting
from backend.app.tools.drafting import check_grounding
from backend.app.tools.gmail import SimulatedDrafts
from backend.app.tools.jobs import load_jobs
from backend.app.tools.registry import build_registry
from backend.app.tools.tracker import Tracker


@dataclass
class TaskResult:
    task_id: str
    category: str
    passed: bool
    checks: dict[str, bool]
    status: str
    steps: int
    tool_steps: int
    ok_tool_steps: int
    first_tool: str
    routed_right: bool | None  # None when the task has no expected first tool
    draft_checked: bool = False
    draft_unsupported: bool = False
    latency_ms: float = 0.0
    tokens: int = 0
    error: str = ""
    problems: list[str] = field(default_factory=list)


def run_task(
    task: Task, planner_llm, tools_llm, max_steps: int = 12, sleep=time.sleep
) -> TaskResult:
    store = SimulatedDrafts()
    jobs = load_jobs()
    registry = build_registry(tools_llm, store, Tracker(), jobs)
    agent = Agent(planner_llm, registry, max_steps=max_steps, sleep=sleep)
    shelf = {"resume": RESUME.model_dump()}

    if task.preload_jobs:
        shelf |= {f"job:{job.id}": job.model_dump() for job in jobs}

    started = time.perf_counter()
    state = agent.run(task.goal, shelf)
    latency = (time.perf_counter() - started) * 1000
    calls = [s for s in state["steps"] if s["kind"] == "tool"]
    waiting = [s for s in calls if s["text"].startswith("waiting for a human")]
    first = calls[0]["tool"] if calls else ""
    checks = {}

    for name, check in task.checks.items():
        try:
            checks[name] = bool(check(state, store))
        except Exception:  # a check that cannot run counts as failed
            checks[name] = False

    checked, unsupported = _grounding(state)

    return TaskResult(
        task_id=task.id, category=task.category, passed=all(checks.values()) and not state["error"],
        checks=checks, status=state["status"], steps=state["step_count"],
        tool_steps=len(calls) - len(waiting),
        ok_tool_steps=sum(s["ok"] for s in calls),
        first_tool=first,
        routed_right=(first == task.expected_first_tool) if task.expected_first_tool else None,
        draft_checked=checked, draft_unsupported=unsupported, latency_ms=latency,
        tokens=state["tokens"], error=state["error"],
        problems=[name for name, ok in checks.items() if not ok],
    )  # fmt: skip


def _grounding(state: dict) -> tuple[bool, bool]:
    """Whether the run produced a draft, and whether it claims things the resume does not show."""
    pending = state.get("pending") or {}
    raw = (
        pending.get("args", {}).get("draft")
        if pending.get("tool") == "create_gmail_draft"
        else None
    )
    raw = raw or next((v for k, v in state["shelf"].items() if k.startswith("draft:")), None)

    if raw is None:
        return False, False

    draft = Draft.model_validate(raw)
    job = state["shelf"].get(f"job:{draft.job_id}")

    if job is None:
        return False, False

    from backend.app.schemas.resume import Resume

    report = check_grounding(
        draft, Resume.model_validate(state["shelf"]["resume"]), JobPosting.model_validate(job)
    )

    return True, not report.ok


# metrics


def rate(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def bootstrap(items: list, statistic, runs: int = 1000, seed: int = 0):
    """The statistic on all items with a 95% interval from resampling tasks with replacement."""
    if not items:
        return float("nan"), float("nan"), float("nan")

    rng = random.Random(seed)
    values = sorted(statistic([rng.choice(items) for _ in items]) for _ in range(runs))

    return statistic(items), values[int(0.025 * runs)], values[int(0.975 * runs) - 1]


def summarize(results: list[TaskResult]) -> dict:
    by_category = {}

    for category in sorted({r.category for r in results}):
        group = [r.passed for r in results if r.category == category]
        by_category[category] = {"n": len(group), "success": rate(group)}

    routed = [r.routed_right for r in results if r.routed_right is not None]
    drafts = [r.draft_unsupported for r in results if r.draft_checked]
    steps = [r.steps for r in results]
    latency = sorted(r.latency_ms for r in results)

    def pick(fraction):
        return (
            latency[min(len(latency) - 1, int(fraction * len(latency)))]
            if latency
            else float("nan")
        )

    ok_steps = sum(r.ok_tool_steps for r in results)
    all_steps = sum(r.tool_steps for r in results)

    return {
        "tasks": len(results),
        "success": bootstrap([r.passed for r in results], rate),
        "by_category": by_category,
        "routing_accuracy": bootstrap(routed, rate) if routed else None,
        "routing_n": len(routed),
        "tool_step_success": (ok_steps / all_steps) if all_steps else None,
        "mean_steps": sum(steps) / len(steps) if steps else 0,
        "stopped_by_limit": rate([r.status in (STEP_LIMIT, OUT_OF_BUDGET) for r in results]),
        "drafts_with_unsupported_claims": (sum(drafts), len(drafts)),
        "emails_sent": 0,  # there is no send function (a test enforces this)
        "latency_p50_ms": pick(0.5),
        "latency_p95_ms": pick(0.95),
        "mean_tokens": sum(r.tokens for r in results) / len(results) if results else 0,
        "errors": sum(bool(r.error) for r in results),
    }


def clean_answer(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
