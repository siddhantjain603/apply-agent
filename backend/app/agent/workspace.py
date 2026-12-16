"""The agent's shelf of named objects.

Resumes, jobs, match reports and drafts are big. The model does not carry them in its prompt.
It names them: "$resume", "$job:job-001", "$match:job-001", "$draft:job-001". The code swaps the
name for the real object before a tool runs, and stores each tool result under a name.
"""

import json

MAX_SUMMARY_CHARS = 400


class UnknownRef(Exception):
    pass


def resolve(value, shelf: dict):
    """Replace every "$name" string in a value (even deep inside) with the stored object."""
    if isinstance(value, str) and value.startswith("$"):
        key = value[1:]

        if key not in shelf:
            raise UnknownRef(f"nothing is stored as '{value}'. Stored: {sorted(shelf)}")

        return shelf[key]

    if isinstance(value, dict):
        return {k: resolve(v, shelf) for k, v in value.items()}

    if isinstance(value, list):
        return [resolve(v, shelf) for v in value]

    return value


def store(tool: str, args: dict, data: dict, shelf: dict) -> list[str]:
    """Keep what a tool returned. Returns the names it was stored under."""
    names = []

    def put(name: str, item) -> None:
        shelf[name] = item
        names.append("$" + name)

    if tool == "search_jobs":
        for job in data["jobs"]:
            put(f"job:{job['id']}", job)
    elif tool == "parse_job":
        put(f"job:{data['job']['id']}", data["job"])
    elif tool == "match_skills":
        put(f"match:{data['job_id']}", data)
    elif tool == "draft_email":
        put(f"draft:{data['job_id']}", data)

    return names


def summarize(tool: str, data: dict, names: list[str]) -> str:
    """A short text of a tool result, for the model. Never the whole resume or email."""
    if tool == "search_jobs":
        rows = [f"{j['id']}: {j['title']} at {j['company']}" for j in data["jobs"]]
        text = "; ".join(rows) or "no jobs found"
    elif tool == "match_skills":
        shown = ", ".join(m["skill"] for m in data["matched"]) or "none"
        text = f"score {data['score']}; matched: {shown}; gaps: {data['gaps'] or 'none'}"
    elif tool == "draft_email":
        text = f"subject: {data['subject']}; body starts: {data['body'][:150]}"
    elif tool == "check_grounding":
        text = (
            f"ok={data['ok']}; unsupported skills {data['unsupported_skills']}; "
            f"unsupported numbers {data['unsupported_numbers']}"
        )
    elif tool == "parse_job":
        text = f"{data['job']['title']} at {data['job']['company']}; issues {data['issues']}"
    else:
        text = json.dumps(data)

    stored = f" (stored as {', '.join(names)})" if names else ""

    return text[:MAX_SUMMARY_CHARS] + stored


def describe(shelf: dict) -> str:
    """One line per stored object, for the prompt."""
    lines = []

    for name, item in shelf.items():
        if name == "resume":
            lines.append(f"$resume: {item.get('name')}, skills {item.get('skills')}")
        elif name.startswith("job:"):
            lines.append(f"${name}: {item['title']} at {item['company']}")
        else:
            lines.append(f"${name}")

    return "\n".join(lines) or "(empty)"
