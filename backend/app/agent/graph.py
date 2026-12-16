"""The v1 agent: a planner model in a loop with tools, built as a small LangGraph.

plan -> act -> plan ... until the planner finishes, a limit is hit, a tool needs a human
yes, or something fails. Every step is recorded in `steps` (the trace).
"""

import json
import time
import uuid
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from backend.app.agent.planner import PlannerError, build_user, decide
from backend.app.agent.runs import RunStore
from backend.app.agent.workspace import UnknownRef, describe, resolve, store, summarize
from backend.app.core.interfaces import JsonLLM
from backend.app.schemas.application import Approval
from backend.app.tools.registry import ToolRegistry

MAX_STEPS = 15
TOKEN_BUDGET = 60_000
RETRY_WAITS = (2.0, 6.0)  # seconds before the 2nd and 3rd try of a model call

RUNNING, DONE, NEEDS_APPROVAL, STEP_LIMIT, OUT_OF_BUDGET, FAILED = (
    "running", "done", "needs_approval", "step_limit", "out_of_budget", "failed",
)  # fmt: skip


class State(TypedDict):
    run_id: str
    goal: str
    shelf: dict
    steps: list[dict]
    step_count: int
    tokens: int
    status: str
    answer: str
    error: str
    decision: dict | None
    pending: dict | None  # a tool call waiting for a human


def new_state(goal: str, shelf: dict, run_id: str = "") -> State:
    return State(
        run_id=run_id or uuid.uuid4().hex[:12],
        goal=goal, shelf=dict(shelf), steps=[], step_count=0, tokens=0, status=RUNNING,
        answer="", error="", decision=None, pending=None,
    )  # fmt: skip


class Agent:
    def __init__(
        self,
        llm: JsonLLM,
        registry: ToolRegistry,
        max_steps: int = MAX_STEPS,
        token_budget: int = TOKEN_BUDGET,
        sleep: Callable[[float], None] = time.sleep,
        runs: RunStore | None = None,
    ) -> None:
        self.llm, self.registry, self.runs = llm, registry, runs
        self.max_steps, self.token_budget, self.sleep = max_steps, token_budget, sleep
        self.graph = self._build()

    # public

    def run(self, goal: str, shelf: dict, run_id: str = "") -> State:
        state = new_state(goal, shelf, run_id)
        self._save(state)

        return self.graph.invoke(state, self._config())

    def stream(self, goal: str, shelf: dict, run_id: str = ""):
        """Like run(), but yields the whole state after every node, so a page can show progress."""
        state = new_state(goal, shelf, run_id)
        self._save(state)

        yield from self.graph.stream(state, self._config(), stream_mode="values")

    def resume(self, run_id: str) -> State:
        """Continue a saved run. One that is waiting for a human is returned as it is."""
        state = self._load(run_id)

        if state["status"] != RUNNING:
            return state

        return self.graph.invoke({**state, "decision": None}, self._config())

    def approve_run(self, run_id: str, approval: Approval) -> State:
        return self.approve(self._load(run_id), approval)

    def reject_run(self, run_id: str, reason: str = "") -> State:
        return self.reject(self._load(run_id), reason)

    def approve(self, state: State, approval: Approval) -> State:
        """A human said yes to the pending call. Run it with the approval, then go on."""
        return self._answer_pending(state, approval)

    def reject(self, state: State, reason: str = "") -> State:
        """A human said no. The planner is told, and can change the plan."""
        return self._answer_pending(state, None, reason or "the human said no")

    # graph

    def _config(self) -> dict:
        # Each loop is two graph steps. LangGraph's default limit of 25 would cut a long run.
        return {"recursion_limit": 4 * self.max_steps + 10}

    def _build(self):
        graph = StateGraph(State)
        graph.add_node("plan", self._saving(self._plan))
        graph.add_node("act", self._saving(self._act))
        graph.set_entry_point("plan")
        graph.add_conditional_edges(
            "plan", self._after_plan, {"act": "act", "plan": "plan", "end": END}
        )
        graph.add_conditional_edges("act", lambda s: "plan" if s["status"] == RUNNING else "end",
                                    {"plan": "plan", "end": END})  # fmt: skip

        return graph.compile()

    def _saving(self, node):
        """Run a node, then write the new state to the run store."""

        def run(state: State) -> dict[str, Any]:
            update = node(state)
            self._save({**state, **update})

            return update

        return run

    def _save(self, state: dict) -> None:
        if self.runs is not None:
            self.runs.save(state["run_id"], state)

    def _load(self, run_id: str) -> State:
        state = self.runs.load(run_id) if self.runs is not None else None

        if state is None:
            raise KeyError(f"no saved run '{run_id}'")

        return state

    def _after_plan(self, state: State) -> str:
        if state["status"] != RUNNING:
            return "end"

        # No decision while running means the reply was unusable: ask again (it cost a step).
        return "act" if state["decision"] else "plan"

    def _plan(self, state: State) -> dict[str, Any]:
        if state["step_count"] >= self.max_steps:
            return {"status": STEP_LIMIT, "decision": None}

        if state["tokens"] >= self.token_budget:
            return {"status": OUT_OF_BUDGET, "decision": None}

        user = build_user(state["goal"], self.registry.specs(), describe(state["shelf"]),
                          state["steps"])  # fmt: skip
        started = time.perf_counter()

        try:
            decision, tokens = self._ask(user)
        except PlannerError as error:
            # Tell the model what was wrong. This costs a step, so it cannot loop forever.
            step = self._record(state, "plan", "", False, started, f"invalid reply: {error}")

            return {"steps": [*state["steps"], step], "step_count": state["step_count"] + 1,
                    "decision": None}  # fmt: skip
        except Exception as error:  # provider failure after the retries
            return {"status": FAILED, "decision": None,
                    "error": f"The model call failed ({type(error).__name__})."}  # fmt: skip

        return {"decision": decision.model_dump(), "tokens": state["tokens"] + tokens}

    def _ask(self, user: str):
        for attempt, wait in enumerate((0.0, *RETRY_WAITS)):
            self.sleep(wait)

            try:
                return decide(self.llm, user)
            except PlannerError:
                raise
            except Exception:
                if attempt == len(RETRY_WAITS):
                    raise

    def _act(self, state: State) -> dict[str, Any]:
        decision = state["decision"]
        count = state["step_count"] + 1

        if decision["action"] == "finish":
            step = self._record(state, "finish", "", True, time.perf_counter(), decision["answer"])

            return {"status": DONE, "answer": decision["answer"], "decision": None,
                    "steps": [*state["steps"], step], "step_count": count}  # fmt: skip

        return self._call_tool(state, decision["tool"], decision["args_json"], None, count)

    def _call_tool(self, state, tool, args_json, approval, count, forced_args=None) -> dict:
        started = time.perf_counter()
        shelf = dict(state["shelf"])

        try:
            args = forced_args or resolve(json.loads(args_json or "{}"), shelf)
        except (UnknownRef, json.JSONDecodeError) as error:
            step = self._record(state, "tool", tool, False, started, f"bad arguments: {error}")

            return {"steps": [*state["steps"], step], "step_count": count, "decision": None}

        result = self.registry.call(tool, args, approval)

        if result.needs_approval and approval is None:
            step = self._record(
                state, "tool", tool, False, started, "waiting for a human to approve"
            )

            return {"status": NEEDS_APPROVAL, "decision": None, "steps": [*state["steps"], step],
                    "step_count": count, "pending": {"tool": tool, "args": args}}  # fmt: skip

        if not result.ok:
            step = self._record(state, "tool", tool, False, started, f"error: {result.error}")

            return {"steps": [*state["steps"], step], "step_count": count, "decision": None,
                    "pending": None}  # fmt: skip

        names = store(tool, args, result.data, shelf)
        step = self._record(state, "tool", tool, True, started, summarize(tool, result.data, names))

        return {"shelf": shelf, "steps": [*state["steps"], step], "step_count": count,
                "decision": None, "pending": None}  # fmt: skip

    def _answer_pending(self, state: State, approval: Approval | None, reason: str = "") -> State:
        pending = state["pending"]

        if state["status"] != NEEDS_APPROVAL or not pending:
            raise ValueError("there is no call waiting for approval")

        count = state["step_count"] + 1
        base = {**state, "status": RUNNING}

        if approval is None:
            step = self._record(base, "tool", pending["tool"], False, time.perf_counter(),
                                f"rejected: {reason}")  # fmt: skip
            update = {"steps": [*state["steps"], step], "step_count": count, "pending": None}
        else:
            update = self._call_tool(base, pending["tool"], None, approval, count, pending["args"])

        return self.graph.invoke(
            {**base, **update, "status": RUNNING, "decision": None}, self._config()
        )

    def _record(self, state, kind, tool, ok, started, text) -> dict:
        number = state["step_count"] + 1
        label = f"{tool}: {text}" if tool else text

        return {
            "step": number, "kind": kind, "tool": tool, "ok": ok,
            "ms": round((time.perf_counter() - started) * 1000), "text": text,
            "line": ("" if ok else "FAILED ") + label,
        }  # fmt: skip
