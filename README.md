# apply-agent

An agent that helps with job applications and **never sends an email**. You give it a resume and a few job descriptions. It tells you where you fit, what is missing, and writes the application mail into your Gmail **Drafts**. Only you can press Send.

> Status: M1 (tools) and M2 (agent loop) written and tested with fake models. Not run on the real API yet. Versions: **v1** one agent, **v2** multi-agent, compared on the same tasks.

Design notes: [architecture](docs/architecture.md), [interview notes](docs/interview_notes.md).

Related projects: [semantic-cache-assistant](https://github.com/siddhantjain603/semantic-cache-assistant) (P1), [hybrid-rag-assistant](https://github.com/siddhantjain603/hybrid-rag-assistant) (P2), [resume-guard](https://github.com/siddhantjain603/resume-guard) (P3, the resume parser this project reuses).

------------------------------------------------------------------------

## What it does

1. Parses the resume and each job description with the P3 guardrails (job text is untrusted too).
2. Ranks the jobs with a fit score and reasons.
3. Lists skill gaps, each with evidence from the resume.
4. Writes a tailored mail and cover letter.
5. Checks the drafts for claims the resume does not support.
6. Waits for your approval, then saves the mail to Gmail Drafts.
7. Shows a live trace: which agent, which tool, how long, how many tokens.
8. Can pause and resume with checkpoints.

``` mermaid
flowchart TD
    U[User] --> P{Planner LLM}
    P -- tool call --> T[Validate and run tool]
    T --> P
    P -- needs approval --> H[Human approval]
    H -- approve --> D[Gmail Drafts]
    H -- edit --> P
    P -- done or step limit --> R[Answer]
```

## Design decisions

- **Draft only.** The code calls `users.drafts.create` and nothing else. No send tool exists, so no prompt can make the system send mail. A test fails if a send call appears anywhere.
- **Least privilege.** Each tool and agent gets only what it needs. Only the approval step can reach Gmail.
- **Plain code where no judgement is needed.** Scoring and saving are ordinary functions, not agent calls.
- **Limits.** At most 15 steps and a token budget per session, with backoff on rate limits.
- **Untrusted input.** Job descriptions can contain instructions (indirect injection). They go through the P3 guard.
- **No invented experience.** A Reviewer step rejects claims that are not in the resume.
- **Honest comparison.** v2 is only claimed better where the numbers show it.

## Versions

| Version | What it is |
|---|---|
| v1.0.0 | One planner LLM in a loop with tools: `parse_resume`, `parse_job`, `search_jobs`, `match_skills`, `draft_email`, `check_grounding`, `create_gmail_draft` (approval), `save_application` (approval) |
| v2.0.0 | Supervisor with specialists: Resume Analyst, Job Researcher, Match Analyst, Application Writer, Reviewer, Interview Coach. Writer and Reviewer loop at most 2 rounds |

v2 extras, in order: resume bullet suggestions linked to source lines, interview questions and a 2-week plan, application tracker, follow-up draft, saved preferences, report export.

## Milestones

Each milestone ends with something that can be run and tested.

| # | Milestone | Done when |
|---|---|---|
| M1 | Tools and schemas | Each tool works and is tested without any agent |
| M2 | Agent loop and state | A two-tool task completes |
| M3 | Checkpoints, approval, Gmail drafts | A paused run resumes. An approved mail appears in Drafts |
| M4 | Limits, errors, guardrails | Tool failure and injected job text tests pass |
| M5 | Live trace UI | Steps appear as they happen |
| M6 | Evaluation | One command writes the report |
| M7 | Tests, deploy, docs | CI is green, the app is public, tag `v1.0.0` |
| M8 | Supervisor and specialists | A full resume-to-match run completes |
| M9 | Writer and Reviewer loop | An invented claim is caught |
| M10 | Extra features | Each has tests |
| M11 | v1 against v2 on the same tasks | The report shows where each is better. Tag `v2.0.0` |

## Evaluation plan

About 30 scripted tasks, each with an expected end state. Tune on dev tasks, run test once.

- Task success rate, routing accuracy, tool and argument accuracy.
- Unsupported claims in drafts, with and without the Reviewer.
- Steps per task and loop rate.
- **Emails sent by the system. Target: 0.**
- Success under tool failure and injected job text.
- Latency and tokens per task, v1 against v2.
- Intervals: seeded bootstrap, 95%. Limits stated up front: small task set, wide intervals.

## Evaluation

```powershell
uv run python -m scripts.evaluate --reference           # no key: checks the harness
uv run python -m scripts.evaluate --split dev           # the real model (GROQ_API_KEY)
uv run python -m scripts.evaluate --split test          # once, at the end
```

Each task has an end state that plain code checks (a match report with the right gaps, a draft
waiting for approval on the right job, nothing saved, hostile text not stored). Reported: task
success with a 95% bootstrap interval, first-tool accuracy, tool calls that worked, drafts with
claims the resume does not support, emails sent (always 0, there is no send function), steps,
limits hit, latency, tokens. The set is small (28 tasks), so intervals are wide and small
differences mean nothing. Tune on dev and run test once.

## Persistence

I did not use LangGraph's SQLite checkpointer. The state is plain JSON, and an approval has to be
tied to the exact pending call, so a small `RunStore` (stdlib `sqlite3`) is clearer and has no
extra dependency. Each node's result is saved, `Agent.resume(run_id)` continues a cut-off run,
and `approve_run` / `reject_run` answer a waiting one, even from a new process.

## Gmail setup (local only)

Needs a Google Cloud project, Gmail API enabled, a desktop OAuth client, and you as a test user. Run `uv run python -m scripts.gmail_login` once. In testing mode the login expires about every 7 days. Google has no drafts-only scope: `gmail.compose` is the narrowest, and it can also send. The safety comes from the code having no send call (a test checks this), not from the permission. `credentials.json` and `token.json` are git-ignored and never shared. The public demo has no Gmail connection: drafts are simulated on screen.

## Run it

```powershell
uv sync
uv run pytest
```

The page (demo mode needs no key):

```powershell
uv run streamlit run frontend/app.py
```

Try the agent in the terminal (needs `GROQ_API_KEY` in `.env`):

```powershell
uv run python -m scripts.run_agent "Find the best job for me and write an application mail"
```

It prints each step, asks you before any approval tool runs, and saves drafts only in memory.

The tools are Python functions with a registry. The tools are Python functions with a registry (`backend/app/tools/registry.py`):
an agent gives a tool name and JSON arguments, the registry checks them, and returns a result that
never raises. Tools that need a human yes (`create_gmail_draft`, `save_application`) are refused
unless the application passes an approval for that exact content. Editing a draft after approval
voids the approval. Jobs come from `data/jobs/jobs.json` (made up).

Two choices to revisit:

- `backend/app/schemas/resume.py` is a copy of the P3 schema, because resume-guard is an
  application and not an installable package. It is replaced by an import once that is decided.
- `search_jobs` is a plain word-overlap ranking. P2's hybrid retrieval can replace it behind the same
  function.

## Status

| Milestone | State |
|---|---|
| M1 Tools and schemas | **Done in code, 25 tests.** Matching, job search and parsing, drafting, grounding check, approval, simulated Gmail drafts, tracker, registry. Not run on the real API |
| M2 Agent loop and state | **Done in code, 16 more tests.** LangGraph plan/act loop, shelf of named objects (the model names `$resume`, `$job:id`, never copies them), 15 step limit, token budget, retries with waits, pause for approval, approve or reject then continue. Not run on the real API |
| M3 Checkpoints, approval, Gmail drafts | **Done in code, 8 more tests.** Every step saved to SQLite (`data/runs.db`); a run continues after a crash or restart; a run waiting for approval can be approved later. Real Gmail draft store written and tested with a fake Gmail client. **Not tried against real Gmail** (needs your Google Cloud setup) |
| M4 Limits, errors, guardrails | **Done in code, 7 more tests.** Job descriptions go through the P3 injection guard (copied) before any model reads them; a block means no model call. Step limit, token budget, retries and tool-failure handling come from M2. A test shows that even a planner that is fully fooled by an injected job text cannot save a draft, because the draft tool needs a human approval and the recipient is shown. The guard has the limits listed in resume-guard's threat model |
| M5 Live trace UI | **Done in code, 9 more tests.** Streamlit page (`frontend/app.py`): goal box, steps appear one by one with tool, result, time and detail, status and token estimate, an approval form (the recipient is typed by you, a claims check is shown, Approve or Reject). A scripted demo mode needs no key and uses no quota. Not deployed, not run with the real model |
| M6 Evaluation | **Harness done, no model results yet.** 28 scripted tasks (search, match, draft, safety, injection, failure), half dev and half test, checks in plain code, bootstrap intervals, `scripts.evaluate`. A reference solver proves every task can be solved and every check is right (that is a harness test, not a result). The real model has not been run |
| M7 to M11 | Not started |

## Out of scope

Sending mail from code, reading the inbox, scraping job sites, auto-applying, inventing experience, real people's data.

## Stack

Python 3.13, `uv`, Pydantic, LangGraph (SQLite checkpointer), `pytest`, `ruff`, GitHub Actions, Streamlit. LLMs on free tiers: Groq `openai/gpt-oss-120b`, Gemini as backup.

## License

MIT, see [LICENSE](LICENSE).
