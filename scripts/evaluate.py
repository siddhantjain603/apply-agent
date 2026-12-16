"""Score the agent on the scripted tasks.

uv run python -m scripts.evaluate --reference            # no key: replay the reference solutions
uv run python -m scripts.evaluate --split dev            # the real model (GROQ_API_KEY)
uv run python -m scripts.evaluate --split test           # once, at the end

--reference checks the harness (every task solvable, every check correct). It is NOT a result.
Tune on dev. Run test once. Writes results/eval_<split>.json and results/eval_<split>.md.
A model or provider error is counted and shown, never counted as a pass.
"""

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from backend.app.evaluation.reference import ReferencePlanner, ReferenceTools
from backend.app.evaluation.runner import run_task, summarize
from backend.app.evaluation.tasks import build_tasks

ROOT = Path(__file__).resolve().parents[1]


def pct(triple) -> str:
    point, low, high = triple

    return f"{point * 100:.0f}% [{low * 100:.0f}, {high * 100:.0f}]"


def report(split: str, summary: dict, results: list, reference: bool) -> list[str]:
    title = "REFERENCE SOLVER, harness check only, not a model result" if reference else "model"
    lines = [f"# Agent evaluation, {split} split ({title})", ""]
    lines += [f"Tasks: {summary['tasks']}. Intervals: 95%, seeded bootstrap over tasks.", ""]
    lines += ["| Measure | Value |", "|---|---|"]
    lines += [f"| Task success | {pct(summary['success'])} |"]

    if summary["routing_accuracy"]:
        lines += [
            f"| First tool correct | {pct(summary['routing_accuracy'])} "
            f"(n={summary['routing_n']}) |"
        ]

    if summary["tool_step_success"] is not None:
        lines += [f"| Tool calls that worked | {summary['tool_step_success'] * 100:.0f}% |"]

    bad, drafts = summary["drafts_with_unsupported_claims"]
    lines += [
        f"| Drafts with claims the resume does not support | {bad} of {drafts} |",
        f"| Emails sent by the system | {summary['emails_sent']} (no send function exists) |",
        f"| Mean steps per task | {summary['mean_steps']:.1f} |",
        f"| Tasks stopped by a limit | {summary['stopped_by_limit'] * 100:.0f}% |",
        f"| Latency p50 / p95 | {summary['latency_p50_ms']:.0f} / "
        f"{summary['latency_p95_ms']:.0f} ms |",
        f"| Mean tokens per task (estimate) | {summary['mean_tokens']:.0f} |",
        f"| Runs that ended in an error | {summary['errors']} |",
        "",
        "| Category | Tasks | Success |",
        "|---|---|---|",
    ]
    lines += [
        f"| {c} | {v['n']} | {v['success'] * 100:.0f}% |" for c, v in summary["by_category"].items()
    ]
    failed = [r for r in results if not r.passed]

    if failed:
        lines += ["", "Failed tasks:", ""]
        lines += [
            f"- {r.task_id}: {', '.join(r.problems) or r.error} (status {r.status})" for r in failed
        ]

    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate apply-agent.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--reference", action="store_true", help="replay reference solutions")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between tasks")
    parser.add_argument("--max-steps", type=int, default=12)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    tasks = [t for t in build_tasks() if t.split == args.split]
    tasks = tasks[: args.limit] if args.limit else tasks

    if not args.reference and not os.getenv("GROQ_API_KEY"):
        print("Set GROQ_API_KEY in .env, or use --reference.")
        return 2

    if not args.reference:
        from backend.app.core.llm import GroqJson

        llm = GroqJson()

    results = []

    for task in tasks:
        if args.reference:
            result = run_task(task, ReferencePlanner(task), ReferenceTools(), args.max_steps)
        else:
            time.sleep(args.pause)
            result = run_task(task, llm, llm, args.max_steps)

        results.append(result)
        print(f"{task.id}: {'pass' if result.passed else 'FAIL'} {result.problems}", flush=True)

    summary = summarize(results)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    name = f"eval_{args.split}{'_reference' if args.reference else ''}"
    (out / f"{name}.json").write_text(
        json.dumps(
            {"summary": summary, "results": [r.__dict__ for r in results]}, indent=2, default=list
        )
    )
    text = report(args.split, summary, results, args.reference)
    (out / f"{name}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
