"""The tools an agent may call, with checked arguments and results that never raise.

An agent gives a tool name and a JSON object. The registry checks the arguments against the
tool's schema, runs it, and returns a ToolResult. A tool that needs a human yes is refused
unless an approval for that exact content is passed in by the application (not by the model).
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from backend.app.core.interfaces import JsonLLM
from backend.app.schemas.application import (
    Application,
    Approval,
    Draft,
    JobPosting,
    MatchReport,
)
from backend.app.schemas.resume import Resume
from backend.app.tools.approval import ApprovalRequired, require
from backend.app.tools.drafting import check_grounding, draft_email
from backend.app.tools.gmail import DraftStore, create_gmail_draft
from backend.app.tools.jobs import parse_job, search_jobs
from backend.app.tools.matching import match_skills
from backend.app.tools.tracker import Tracker


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: dict | None = None
    error: str = ""
    needs_approval: bool = False  # the call was refused and is waiting for a human


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: type[BaseModel]
    run: Callable[[BaseModel, Approval | None], BaseModel | dict]
    approval_target: Callable[[BaseModel], BaseModel] | None = None  # set: needs approval

    def spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.params.model_json_schema(),
            "needs_approval": self.approval_target is not None,
        }


class SearchArgs(BaseModel):
    query: str
    top_k: int = 5


class ParseJobArgs(BaseModel):
    text: str
    job_id: str


class MatchArgs(BaseModel):
    resume: Resume
    job: JobPosting


class DraftArgs(BaseModel):
    resume: Resume
    job: JobPosting
    match: MatchReport


class GroundingArgs(BaseModel):
    draft: Draft
    resume: Resume
    job: JobPosting


class DraftSaveArgs(BaseModel):
    draft: Draft


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def add(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def specs(self) -> list[dict]:
        return [tool.spec() for tool in self.tools.values()]

    def call(self, name: str, args: dict, approval: Approval | None = None) -> ToolResult:
        tool = self.tools.get(name)

        if tool is None:
            return ToolResult(False, error=f"unknown tool '{name}'")

        try:
            params = tool.params.model_validate(args)
        except ValidationError as error:
            return ToolResult(
                False,
                error=f"bad arguments: {error.errors()[0]['loc']} {error.errors()[0]['msg']}",
            )

        try:
            if tool.approval_target is not None:
                require(tool.approval_target(params), approval)

            result = tool.run(params, approval)
        except ApprovalRequired as error:
            return ToolResult(False, error=str(error), needs_approval=True)
        except Exception as error:  # a tool failure is returned to the agent, not raised
            return ToolResult(False, error=f"{type(error).__name__}: {error}")

        data = result.model_dump(mode="json") if isinstance(result, BaseModel) else result

        return ToolResult(True, data=data)


def build_registry(
    llm: JsonLLM, store: DraftStore, tracker: Tracker, jobs: list[JobPosting]
) -> ToolRegistry:
    registry = ToolRegistry()

    def find(args: SearchArgs, _: Approval | None) -> dict:
        return {"jobs": [job.model_dump() for job in search_jobs(args.query, jobs, args.top_k)]}

    def parse(args: ParseJobArgs, _: Approval | None) -> dict:
        job, issues = parse_job(args.text, llm, args.job_id)

        return {"job": job.model_dump(), "issues": issues}

    def save_draft(args: DraftSaveArgs, approval: Approval | None) -> dict:
        return {"draft_id": create_gmail_draft(args.draft, approval, store)}

    tools = [
        Tool("search_jobs", "Find saved jobs that match a query.", SearchArgs, find),
        Tool("parse_job", "Turn a job description into structured fields.", ParseJobArgs, parse),
        Tool(
            "match_skills",
            "Score a resume against a job and list gaps with evidence.",
            MatchArgs,
            lambda a, _: match_skills(a.resume, a.job),
        ),
        Tool(
            "draft_email",
            "Write an application email from resume facts only.",
            DraftArgs,
            lambda a, _: draft_email(a.resume, a.job, a.match, llm),
        ),
        Tool(
            "check_grounding",
            "Check a draft for claims the resume does not support.",
            GroundingArgs,
            lambda a, _: check_grounding(a.draft, a.resume, a.job),
        ),
        Tool(
            "create_gmail_draft",
            "Save an approved email as a Gmail draft. It never sends.",
            DraftSaveArgs,
            save_draft,
            lambda a: a.draft,
        ),
        Tool(
            "save_application",
            "Save the status of an application.",
            Application,
            lambda a, approval: tracker.save(a, approval),
            lambda a: a,
        ),
    ]

    for tool in tools:
        registry.add(tool)

    return registry
