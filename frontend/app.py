"""Streamlit page: give the agent a goal and watch it work step by step.

Run: uv run streamlit run frontend/app.py
Demo mode needs no key: a scripted stand-in replaces the model. With GROQ_API_KEY set you can
switch to the real model. Drafts are kept in memory on this page. Nothing is ever sent.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # streamlit puts only this folder on the path

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from backend.app.agent.graph import NEEDS_APPROVAL  # noqa: E402
from backend.app.schemas.resume import Resume  # noqa: E402
from backend.app.tools.approval import approve  # noqa: E402
from frontend.view import (  # noqa: E402
    STATUS_TEXT,
    DemoLLM,
    build_agent,
    grounding_for,
    pending_draft,
    step_rows,
    with_recipient,
)

SAMPLE = ROOT / "data" / "samples" / "jane_doe.json"
GOAL = "Find the best matching job for my resume and write an application email."


def _secret(name: str) -> str:
    try:
        return st.secrets.get(name, "")
    except Exception:  # no secrets file on a laptop is normal
        return ""


def real_llm():
    load_dotenv(ROOT / ".env")
    key = os.getenv("GROQ_API_KEY") or _secret("GROQ_API_KEY")

    if not key:
        return None

    os.environ["GROQ_API_KEY"] = key
    from backend.app.core.llm import GroqJson

    return GroqJson()


def show_state(state: dict, place) -> None:
    with place.container():
        st.write(f"**Status:** {STATUS_TEXT.get(state['status'], state['status'])}  ·  "
                 f"steps {state['step_count']}  ·  about {state['tokens']} tokens")  # fmt: skip

        if state["steps"]:
            st.dataframe(step_rows(state), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="apply-agent", page_icon="📨", layout="wide")
    st.title("apply-agent")
    st.caption(
        "An agent that matches a resume to jobs and writes the application mail into a draft. "
        "It cannot send mail. Use made-up resumes only."
    )

    with st.sidebar:
        has_key = real_llm() is not None
        mode = st.radio("Model", ["Demo (scripted, no key)", "Groq"] if has_key
                        else ["Demo (scripted, no key)"])  # fmt: skip
        max_steps = st.slider("Step limit", 3, 15, 15)

        if not has_key:
            st.caption("No GROQ_API_KEY found, so only demo mode is available.")

    resume = Resume.model_validate_json(SAMPLE.read_text("utf-8"))
    goal = st.text_area("Goal", GOAL)
    st.caption(f"Resume: {resume.name} (sample). Skills: {', '.join(resume.skills)}")
    live = st.empty()

    if st.button("Run"):
        llm = DemoLLM() if mode.startswith("Demo") else real_llm()
        agent, store = build_agent(llm, max_steps)
        st.session_state.update(agent=agent, store=store)
        state = None

        for state in agent.stream(goal, {"resume": resume.model_dump()}):
            show_state(state, live)

        st.session_state["state"] = state

    state = st.session_state.get("state")

    if state is None:
        return

    show_state(state, live)
    draft = pending_draft(state)

    if state["status"] == NEEDS_APPROVAL and draft is not None:
        st.subheader("Approve this draft?")
        st.write(f"**Subject:** {draft.subject}")
        st.text(draft.body)
        to = st.text_input("Recipient (type it yourself, it is never taken from a job text)")
        report = grounding_for(state, draft)

        if report is not None:
            (st.success if report.ok else st.warning)(
                "Claims check: everything matches the resume."
                if report.ok
                else f"Claims check: not in the resume, skills {report.unsupported_skills}, "
                f"numbers {report.unsupported_numbers}"
            )

        agent = st.session_state["agent"]
        approve_col, reject_col = st.columns(2)

        if approve_col.button("Approve and save as draft"):
            final = with_recipient(state, to)

            if "@" not in final.to:
                st.error("Type a recipient email first.")
            else:
                st.session_state["state"] = agent.approve(state, approve(final))
                st.rerun()

        if reject_col.button("Reject"):
            st.session_state["state"] = agent.reject(state, "rejected on the page")
            st.rerun()

    for stored in (
        st.session_state.get("store", None).drafts.values() if "store" in st.session_state else []
    ):
        st.success(f"Draft saved in memory for {stored.to}. Nothing was sent.")


main()
