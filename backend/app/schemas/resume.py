"""The parsed resume. Copied from resume-guard (P3), which produces it.

Kept as a copy on purpose: resume-guard is an application, not an installable package. When
the shared-code question is settled, this file is what gets replaced by an import.
"""

from pydantic import BaseModel, ConfigDict


class Experience(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company: str
    title: str
    start: str | None  # YYYY-MM
    end: str | None  # YYYY-MM, or null for a current job
    highlights: list[str]


class Education(BaseModel):
    model_config = ConfigDict(extra="forbid")

    institution: str
    degree: str | None
    end_year: int | None


class Resume(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None
    email: str | None
    phone: str | None
    skills: list[str]
    experience: list[Experience]
    education: list[Education]
