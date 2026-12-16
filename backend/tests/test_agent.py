import json

import pytest

from backend.app.agent.graph import (
    DONE,
    FAILED,
    NEEDS_APPROVAL,
    OUT_OF_BUDGET,
    STEP_LIMIT,
    Agent,
)
from backend.app.agent.workspace import resolve, summarize
from backend.app.schemas.application import Draft
from backend.app.tools.approval import approve
from backend.app.tools.gmail import SimulatedDrafts
from backend.app.tools.jobs import load_jobs
from backend.app.tools.registry import build_registry
from backend.app.tools.tracker import Tracker
from backend.tests.fakes import FakeLLM
from backend.tests.test_tools import RESUME


def call(tool, args, thought="next"):
    return json.dumps({"thought": thought, "action": "call", "tool": tool,
                       "args_json": json.dumps(args), "answer": None})  # fmt: skip


def finish(answer="Done."):
    return json.dumps({"thought": "done", "action": "finish", "tool": None,
                       "args_json": None, "answer": answer})  # fmt: skip


class Flaky:
    """Fails a set number of times, then answers."""

    model = "flaky"

    def __init__(self, failures, reply, error=RuntimeError("rate limited")):
        self.failures, self.reply, self.error, self.calls = failures, reply, error, 0

    def generate_json(self, system, user, schema):
        self.calls += 1

        if self.calls <= self.failures:
            raise self.error

        return self.reply, "json_schema"


def make(llm, **options):
    store = SimulatedDrafts()
    registry = build_registry(FakeLLM("{}"), store, Tracker(), load_jobs())

    return Agent(llm, registry, sleep=lambda s: None, **options), store


SHELF = {"resume": RESUME.model_dump()}


def test_a_two_tool_task_completes_and_keeps_results_on_the_shelf():
    llm = FakeLLM(
        call("search_jobs", {"query": "backend api python"}),
        call("match_skills", {"resume": "$resume", "job": "$job:job-002"}),
        finish("Best fit is job-002."),
    )
    agent, _ = make(llm)
    state = agent.run("Find a job and match it", SHELF)

    assert state["status"] == DONE and state["answer"] == "Best fit is job-002."
    assert [s["tool"] for s in state["steps"]] == ["search_jobs", "match_skills", ""]
    assert all(s["ok"] for s in state["steps"])
    assert "match:job-002" in state["shelf"] and "job:job-002" in state["shelf"]


def test_the_model_sees_names_and_summaries_not_whole_objects():
    llm = FakeLLM(call("search_jobs", {"query": "python"}), finish())
    agent, _ = make(llm)
    agent.run("goal", SHELF)
    first, second = llm.calls[0][1], llm.calls[1][1]

    assert "$resume" in first and "Moved pipelines to Airflow" not in first
    assert "stored as $job:" in second and "required_skills" not in second


def test_the_step_limit_stops_a_loop():
    llm = FakeLLM(call("search_jobs", {"query": "python"}))  # the same call, forever
    agent, _ = make(llm, max_steps=4)
    state = agent.run("goal", SHELF)

    assert state["status"] == STEP_LIMIT and state["step_count"] == 4
    assert len(llm.calls) == 4


def test_the_token_budget_stops_the_run():
    llm = FakeLLM(call("search_jobs", {"query": "python"}))
    agent, _ = make(llm, token_budget=100)
    state = agent.run("goal", SHELF)

    assert state["status"] == OUT_OF_BUDGET and state["step_count"] == 1


def test_an_invalid_reply_is_told_to_the_model_and_costs_a_step():
    llm = FakeLLM("not json at all", finish("ok"))
    agent, _ = make(llm)
    state = agent.run("goal", SHELF)

    assert state["status"] == DONE and state["steps"][0]["ok"] is False
    assert "invalid reply" in llm.calls[1][1]


def test_an_unknown_name_on_the_shelf_is_an_error_the_model_can_see():
    llm = FakeLLM(call("match_skills", {"resume": "$resume", "job": "$job:nope"}), finish())
    agent, _ = make(llm)
    state = agent.run("goal", SHELF)

    assert state["steps"][0]["ok"] is False and "nothing is stored" in state["steps"][0]["text"]


def test_a_failing_tool_does_not_stop_the_run():
    llm = FakeLLM(call("fly_to_moon", {}), finish("gave up on that"))
    agent, _ = make(llm)
    state = agent.run("goal", SHELF)

    assert state["status"] == DONE and "unknown tool" in state["steps"][0]["text"]


def test_a_rate_limited_call_is_retried_with_waits():
    waits = []
    llm = Flaky(2, finish("ok"))
    registry = build_registry(FakeLLM("{}"), SimulatedDrafts(), Tracker(), [])
    agent = Agent(llm, registry, sleep=waits.append)
    state = agent.run("goal", SHELF)

    assert state["status"] == DONE and llm.calls == 3
    assert waits == [0.0, 2.0, 6.0]


def test_a_provider_that_keeps_failing_ends_in_failed_without_its_message():
    llm = Flaky(99, finish(), error=RuntimeError("secret-key-123 rejected"))
    agent, _ = make(llm)
    state = agent.run("goal", SHELF)

    assert state["status"] == FAILED and llm.calls == 3
    assert "RuntimeError" in state["error"] and "secret-key-123" not in state["error"]


DRAFT = Draft(job_id="job-002", to="hr@example.com", subject="Hello", body="Hi")


def pending_run():
    llm = FakeLLM(
        call("create_gmail_draft", {"draft": DRAFT.model_dump()}),
        finish("Saved."),
    )
    agent, store = make(llm)

    return agent, store, llm, agent.run("Save the draft", SHELF)


def test_a_tool_that_needs_approval_pauses_the_run_and_saves_nothing():
    agent, store, _, state = pending_run()

    assert state["status"] == NEEDS_APPROVAL
    assert state["pending"]["tool"] == "create_gmail_draft" and store.drafts == {}


def test_approving_runs_the_call_and_the_agent_goes_on():
    agent, store, _, state = pending_run()
    state = agent.approve(state, approve(DRAFT))

    assert state["status"] == DONE and len(store.drafts) == 1 and state["pending"] is None


def test_an_approval_for_other_content_does_not_save_anything():
    agent, store, _, state = pending_run()
    state = agent.approve(state, approve(DRAFT.model_copy(update={"body": "different"})))

    assert store.drafts == {} and state["steps"][1]["ok"] is False


def test_rejecting_tells_the_planner_and_saves_nothing():
    agent, store, llm, state = pending_run()
    state = agent.reject(state, "too formal")

    assert store.drafts == {} and "rejected: too formal" in llm.calls[1][1]
    assert state["status"] == DONE


def test_there_is_nothing_to_approve_after_a_normal_run():
    llm = FakeLLM(finish())
    agent, _ = make(llm)
    state = agent.run("goal", SHELF)

    with pytest.raises(ValueError):
        agent.approve(state, approve(DRAFT))


def test_resolve_replaces_names_deeply_and_summaries_are_short():
    shelf = {"resume": {"a": 1}, "job:x": {"b": 2}}

    assert resolve({"r": "$resume", "list": ["$job:x", "plain"]}, shelf) == {
        "r": {"a": 1},
        "list": [{"b": 2}, "plain"],
    }
    assert len(summarize("other", {"x": "y" * 2000}, [])) < 500


def test_replies_that_are_always_invalid_still_stop_at_the_step_limit():
    llm = FakeLLM("garbage")
    agent, _ = make(llm, max_steps=3)
    state = agent.run("goal", SHELF)

    assert state["status"] == STEP_LIMIT and len(llm.calls) == 3
