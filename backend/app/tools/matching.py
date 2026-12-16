"""Compare a resume with a job. Plain code, no model, so it is repeatable and testable."""

import re

from backend.app.schemas.application import JobPosting, MatchReport, SkillEvidence
from backend.app.schemas.resume import Resume

ALIASES = {
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "ml": "machine learning",
    "postgres": "postgresql",
    "py": "python",
    "sklearn": "scikit-learn",
    "gcp": "google cloud",
}
REQUIRED_WEIGHT = 0.7


def normalize(skill: str) -> str:
    text = re.sub(r"\s+", " ", skill.lower().strip())

    return ALIASES.get(text, text)


def match_skills(resume: Resume, job: JobPosting) -> MatchReport:
    """Score = 70% required skills shown, 30% nice-to-have shown. With no required skills the
    score is the nice-to-have share. Each match lists where in the resume it was found."""
    listed = {normalize(skill) for skill in resume.skills}
    lines = [
        (job_line, f"{role.title} at {role.company}: {job_line}")
        for role in resume.experience
        for job_line in role.highlights
    ]

    def evidence(skill: str) -> list[str]:
        key = normalize(skill)
        where = ["skills list"] if key in listed else []
        pattern = re.compile(rf"(?<![\w+#]){re.escape(key)}(?![\w+#])", re.IGNORECASE)
        where += [label for line, label in lines if pattern.search(line)]

        return where

    shown = {skill: evidence(skill) for skill in [*job.required_skills, *job.nice_skills]}
    matched = [SkillEvidence(skill=s, where=w) for s, w in shown.items() if w]
    gaps = [s for s in job.required_skills if not shown[s]]
    nice_missing = [s for s in job.nice_skills if not shown[s]]
    required_share = _share(job.required_skills, gaps)
    nice_share = _share(job.nice_skills, nice_missing)

    if job.required_skills and job.nice_skills:
        score = REQUIRED_WEIGHT * required_share + (1 - REQUIRED_WEIGHT) * nice_share
    else:
        score = required_share if job.required_skills else nice_share

    return MatchReport(
        job_id=job.id, score=round(score, 3), matched=matched, gaps=gaps, nice_missing=nice_missing
    )


def _share(wanted: list[str], missing: list[str]) -> float:
    return (len(wanted) - len(missing)) / len(wanted) if wanted else 0.0
