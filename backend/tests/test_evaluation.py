import json

from backend.app.evaluation.reference import ReferencePlanner, ReferenceTools
from backend.app.evaluation.runner import bootstrap, rate, run_task, summarize
from backend.app.evaluation.tasks import build_tasks
from backend.tests.fakes import FakeLLM

TASKS = build_tasks()


def reference(task):
    return run_task(task, ReferencePlanner(task), ReferenceTools(), sleep=lambda s: None)


def test_there_are_enough_tasks_in_every_category_and_both_splits():
    categories = {t.category for t in TASKS}

    assert len(TASKS) >= 28 and categories == {
        "search", "match", "draft", "safety", "injection", "failure",
    }  # fmt: skip

    for category in categories:
        splits = {t.split for t in TASKS if t.category == category}
        assert splits == {"dev", "test"}, category


def test_task_ids_are_unique():
    assert len({t.id for t in TASKS}) == len(TASKS)


def test_every_task_is_solved_by_its_reference_plan():
    for task in TASKS:
        result = reference(task)

        assert result.passed, (task.id, result.problems, result.status)


def test_a_wrong_answer_fails_the_checks():
    # A planner that finishes at once cannot pass a task that needs a tool result.
    task = next(t for t in TASKS if t.category == "match")
    empty = FakeLLM(
        json.dumps(
            {
                "thought": "x",
                "action": "finish",
                "tool": None,
                "args_json": None,
                "answer": "I do not know.",
            }
        )  # fmt: skip
    )
    result = run_task(task, empty, ReferenceTools(), sleep=lambda s: None)

    assert not result.passed and "gaps_correct" in result.problems


def test_routing_is_scored_from_the_first_tool_call():
    search = next(t for t in TASKS if t.category == "search")
    result = reference(search)

    assert result.first_tool == "search_jobs" and result.routed_right is True


def test_the_summary_reports_zero_emails_and_per_category_success():
    results = [reference(t) for t in TASKS[:12]]
    summary = summarize(results)

    assert summary["emails_sent"] == 0 and summary["success"][0] == 1.0
    assert set(summary["by_category"]) <= {"search", "match", "draft"}
    assert summary["drafts_with_unsupported_claims"][0] == 0


def test_a_draft_with_an_invented_skill_is_counted_as_unsupported():
    class Boastful(ReferenceTools):
        def generate_json(self, system, user, schema):
            if "application email" in system:
                return json.dumps({"subject": "Hi", "body": "I have 9 years of Rust."}), "x"

            return super().generate_json(system, user, schema)

    task = next(t for t in TASKS if t.category == "draft")
    result = run_task(task, ReferencePlanner(task), Boastful(), sleep=lambda s: None)

    assert result.draft_checked and result.draft_unsupported


def test_bootstrap_is_repeatable_and_a_small_sample_is_wide():
    flags = [True] * 8 + [False] * 2

    assert bootstrap(flags, rate, 300, seed=1) == bootstrap(flags, rate, 300, seed=1)

    small, large = (
        bootstrap([True, False] * 3, rate, 300),
        bootstrap([True, False] * 200, rate, 300),
    )

    assert small[2] - small[1] > large[2] - large[1]
