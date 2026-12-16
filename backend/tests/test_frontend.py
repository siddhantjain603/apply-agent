from pathlib import Path

from streamlit.testing.v1 import AppTest

from backend.app.agent.graph import DONE, NEEDS_APPROVAL
from backend.app.schemas.resume import Resume
from frontend import view

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "frontend" / "app.py")
RESUME = Resume.model_validate_json((ROOT / "data" / "samples" / "jane_doe.json").read_text())
GOAL = "Find a job and write a mail"


def click(app, label):
    next(b for b in app.button if label in b.label).click()

    return app.run()


def run_demo():
    agent, store = view.build_agent(view.DemoLLM())

    return agent, store, agent.run(GOAL, {"resume": RESUME.model_dump()})


def test_the_demo_script_runs_to_the_approval_pause_without_a_key():
    _, store, state = run_demo()

    assert state["status"] == NEEDS_APPROVAL and store.drafts == {}
    assert [s["tool"] for s in state["steps"]][:4] == [
        "search_jobs", "match_skills", "draft_email", "check_grounding",
    ]  # fmt: skip
    assert all(s["ok"] for s in state["steps"][:4])


def test_the_pending_draft_has_no_recipient_until_the_user_types_one():
    _, _, state = run_demo()
    draft = view.pending_draft(state)

    assert draft is not None and draft.to is None
    assert view.with_recipient(state, " hr@example.com ").to == "hr@example.com"


def test_approving_through_the_view_helpers_saves_one_draft_and_finishes():
    from backend.app.tools.approval import approve

    agent, store, state = run_demo()
    draft = view.with_recipient(state, "hr@example.com")
    final = agent.approve(state, approve(draft))

    assert final["status"] == DONE and len(store.drafts) == 1


def test_the_claims_check_passes_for_the_demo_draft():
    _, _, state = run_demo()
    report = view.grounding_for(state, view.pending_draft(state))

    assert report is not None and report.ok


def test_step_rows_are_short_and_readable():
    _, _, state = run_demo()
    rows = view.step_rows(state)

    assert rows[0]["what"] == "search_jobs" and len(rows) == state["step_count"]
    assert all(len(r["detail"]) <= 200 for r in rows)


def test_the_page_runs_the_demo_and_asks_for_approval(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    click(app, "Run")

    assert not app.exception
    assert any("Approve this draft" in s.value for s in app.subheader)
    assert any("Waiting for your approval" in m.value for m in app.markdown)


def test_the_page_refuses_to_approve_without_a_recipient(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(APP, default_timeout=60).run()
    click(app, "Run")
    click(app, "Approve")  # with an empty recipient

    assert any("recipient" in e.value.lower() for e in app.error)


def test_approving_on_the_page_saves_the_draft_in_memory(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(APP, default_timeout=60).run()
    click(app, "Run")
    app.text_input[0].set_value("hr@example.com").run()
    click(app, "Approve")

    assert not app.exception
    assert any("Nothing was sent" in s.value for s in app.success)


def test_a_call_waiting_for_a_human_is_shown_as_waiting_not_as_a_problem():
    _, _, state = run_demo()

    assert view.step_rows(state)[-1]["result"] == "waiting"
