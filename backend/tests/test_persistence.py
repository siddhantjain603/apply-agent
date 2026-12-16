import base64
from email import message_from_bytes

import pytest

from backend.app.agent.graph import DONE, NEEDS_APPROVAL, RUNNING, Agent
from backend.app.agent.runs import RunStore
from backend.app.schemas.application import Draft
from backend.app.tools.approval import approve
from backend.app.tools.gmail import SimulatedDrafts
from backend.app.tools.gmail_real import GmailDrafts, to_raw_message
from backend.app.tools.jobs import load_jobs
from backend.app.tools.registry import build_registry
from backend.app.tools.tracker import Tracker
from backend.tests.fakes import FakeLLM
from backend.tests.test_agent import DRAFT, SHELF, call, finish


class Crash(BaseException):
    """Stands for the process dying: it is not caught by the agent's error handling."""


class CrashesOnce:
    model = "crashy"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def generate_json(self, system, user, schema):
        self.calls += 1

        if self.calls == 2:
            raise Crash

        return self.replies[min(self.calls, len(self.replies)) - 1], "json_schema"


def agent_with(llm, runs, store=None):
    registry = build_registry(FakeLLM("{}"), store or SimulatedDrafts(), Tracker(), load_jobs())

    return Agent(llm, registry, sleep=lambda s: None, runs=runs)


def test_every_step_is_saved_and_listed(tmp_path):
    runs = RunStore(tmp_path / "runs.db")
    state = agent_with(FakeLLM(call("search_jobs", {"query": "python"}), finish()), runs).run(
        "find jobs", SHELF
    )
    saved = runs.load(state["run_id"])

    assert saved["status"] == DONE and len(saved["steps"]) == 2
    assert runs.list()[0]["goal"] == "find jobs" and runs.load("missing") is None


def test_a_run_cut_off_by_a_crash_continues_from_its_last_step(tmp_path):
    path = tmp_path / "runs.db"
    first = agent_with(
        CrashesOnce(
            call("search_jobs", {"query": "backend python"}),
            "",
            finish("Picked job-002."),
        ),
        RunStore(path),
    )

    with pytest.raises(Crash):
        first.run("find a job", SHELF, run_id="r1")

    saved = RunStore(path).load("r1")
    assert saved["status"] == RUNNING and saved["steps"][0]["tool"] == "search_jobs"

    # A new process: new agent, new store object on the same file.
    second = agent_with(FakeLLM(finish("Picked job-002.")), RunStore(path))
    state = second.resume("r1")

    assert state["status"] == DONE and state["answer"] == "Picked job-002."
    assert "job:job-002" in state["shelf"]  # the work before the crash was kept


def test_a_run_waiting_for_approval_survives_a_restart_and_is_approved_later(tmp_path):
    path = tmp_path / "runs.db"
    first = agent_with(
        FakeLLM(call("create_gmail_draft", {"draft": DRAFT.model_dump()}), finish("Saved.")),
        RunStore(path),
    )
    paused = first.run("save it", SHELF, run_id="r2")

    assert paused["status"] == NEEDS_APPROVAL

    store = SimulatedDrafts()
    second = agent_with(FakeLLM(finish("Saved.")), RunStore(path), store)

    assert second.resume("r2")["status"] == NEEDS_APPROVAL  # still waiting, nothing saved
    assert store.drafts == {}

    state = second.approve_run("r2", approve(DRAFT))

    assert state["status"] == DONE and len(store.drafts) == 1
    assert RunStore(path).load("r2")["status"] == DONE


def test_a_finished_run_is_returned_as_it_is():
    runs = RunStore()
    agent = agent_with(FakeLLM(finish("x")), runs)
    done = agent.run("goal", SHELF, run_id="r3")

    assert agent.resume("r3")["answer"] == done["answer"]


def test_an_unknown_run_is_an_error():
    with pytest.raises(KeyError):
        agent_with(FakeLLM(finish()), RunStore()).resume("nope")


# real Gmail store, with a fake Gmail client


class FakeGmail:
    def __init__(self):
        self.bodies = []
        self.called = []

    def users(self):
        self.called.append("users")

        return self

    def drafts(self):
        self.called.append("drafts")

        return self

    def create(self, userId, body):  # noqa: N803 (the Gmail client uses this name)
        self.called.append("create")
        self.bodies.append((userId, body))

        return self

    def execute(self):
        return {"id": "draft-42"}


def test_the_gmail_store_creates_exactly_one_draft_and_nothing_else():
    service = FakeGmail()
    draft_id = GmailDrafts(service).create(
        Draft(job_id="j", to="hr@example.com", subject="Hello", body="Hi there")
    )

    assert draft_id == "draft-42"
    assert service.called == ["users", "drafts", "create"]
    assert service.bodies[0][0] == "me"


def test_the_raw_message_holds_recipient_subject_and_body():
    raw = to_raw_message(Draft(job_id="j", to="hr@example.com", subject="Hello", body="Hi there"))
    message = message_from_bytes(base64.urlsafe_b64decode(raw))

    assert message["To"] == "hr@example.com" and message["Subject"] == "Hello"
    assert "Hi there" in message.get_payload()


def test_the_secret_files_are_ignored_by_git():
    from pathlib import Path

    ignore = (Path(__file__).resolve().parents[2] / ".gitignore").read_text()

    assert "credentials.json" in ignore and "token.json" in ignore
