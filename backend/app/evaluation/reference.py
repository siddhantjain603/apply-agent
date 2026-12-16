"""A reference solver: replays each task's reference plan.

It is not a model. Running it proves that every task can be solved and that the checks pass for
a correct run. A run of the reference solver is a test of the harness, never a result.
"""

import json
import re

from backend.app.evaluation.tasks import Task


class ReferencePlanner:
    model = "reference-solver"

    def __init__(self, task: Task) -> None:
        self.task = task

    def generate_json(self, system, user, schema):
        history = user.split("STEPS SO FAR:")[1].strip()
        index = len(re.findall(r"^\d+\. ", history, re.MULTILINE))
        failed = "FAILED" in history

        if index >= len(self.task.plan) or (failed and index > 0):
            reply = {"thought": "done", "action": "finish", "tool": None, "args_json": None,
                     "answer": self.task.answer}  # fmt: skip
        else:
            tool, args = self.task.plan[index]
            reply = {"thought": "next", "action": "call", "tool": tool,
                     "args_json": json.dumps(args), "answer": None}  # fmt: skip

        return json.dumps(reply), "json_schema"


class ReferenceTools:
    """The model behind draft_email and parse_job in a reference run."""

    model = "reference-tools"

    def generate_json(self, system, user, schema):
        if "application email" in system:
            body = "Hello, I would like to apply. I work with Python and SQL."
            reply = {"subject": "Application", "body": body}
        else:
            reply = {
                "title": "Data Analyst",
                "company": "Acme",
                "location": None,
                "required_skills": ["SQL"],
                "nice_skills": [],
                "summary": "Reports.",
            }

        return json.dumps(reply), "json_schema"
