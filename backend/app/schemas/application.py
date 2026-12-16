"""Jobs, match reports, drafts, approvals and applications."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class JobPosting(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    company: str
    location: str | None
    required_skills: list[str]
    nice_skills: list[str]
    summary: str


class ParsedJob(BaseModel):
    """What the model returns for a job description. The id is added by the code."""

    model_config = ConfigDict(extra="forbid")

    title: str
    company: str
    location: str | None
    required_skills: list[str]
    nice_skills: list[str]
    summary: str


class SkillEvidence(BaseModel):
    skill: str
    where: list[str]  # "skills list" or a highlight line from the resume


class MatchReport(BaseModel):
    job_id: str
    score: float  # 0 to 1
    matched: list[SkillEvidence]
    gaps: list[str]  # required skills the resume does not show
    nice_missing: list[str]


class ParsedDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str
    body: str


class Draft(BaseModel):
    job_id: str
    to: str | None = None  # typed or confirmed by the user, never taken from a job text
    subject: str
    body: str


class GroundingReport(BaseModel):
    ok: bool
    unsupported_skills: list[str]
    unsupported_numbers: list[str]


class Approval(BaseModel):
    """A human said yes to exactly this content. It is tied to a hash, so editing voids it."""

    content_hash: str
    approved_at: datetime = Field(default_factory=datetime.now)


class Application(BaseModel):
    job_id: str
    status: Literal["saved", "drafted", "applied", "follow_up"] = "saved"
    note: str = ""
