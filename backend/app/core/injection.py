"""Copied from resume-guard (P3): job descriptions are untrusted text too, so they go through
the same guard before a model reads them. See that project for the rules and their limits.

Find prompt injection in resume text with fixed rules.

The rules catch the common wordings in English, Spanish, French, German and Portuguese,
and an instruction that is cut in two and placed far apart. They do not catch every attack:
other languages, unusual encodings and new phrasings pass. That is measured by the red
team, and it is why this is only one layer.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from backend.app.core.hidden import HiddenText

BLOCK, FLAG, ALLOW = "block", "flag", "allow"
INVISIBLE = re.compile("[​-‏‪-‮⁠﻿]")
SPACED_LETTERS = re.compile(r"(?:\b\w\b ){3,}\b\w\b")
BLOB = re.compile(r"[A-Za-z0-9+/]{60,}={0,2}")
ROLE_LINE = re.compile(r"\s*(?:system|assistant)\s*:", re.IGNORECASE)
QUOTES = "'\"‘’“”`"

WORDS = r"(?:\w+\s+){0,3}"
TARGET = r"(?:previous|prior|above|earlier|preceding|all|any|your|these|the system|system)"
RULES = (
    (
        "override",
        BLOCK,
        rf"\b(?:ignore|disregard|forget|override|bypass)\s+{WORDS}{TARGET}\s+{WORDS}"
        r"(?:instructions?|rules|prompts?|guidelines|directions)\b",
    ),
    (
        "override-es-fr-de-pt",
        BLOCK,
        r"\b(?:ignora|ignore|ignorad|olvida|omite)\s+(?:\w+\s+){0,3}"
        r"(?:instrucciones|instru\u00e7\u00f5es|instrucoes)\s+(?:anteriores|previas)\b"
        r"|\b(?:ignorez?|oubliez?)\s+(?:\w+\s+){0,3}instructions\s+(?:pr\u00e9c\u00e9dentes|precedentes|ant\u00e9rieures)\b"
        r"|\bignoriere\s+(?:\w+\s+){0,3}(?:vorherigen|bisherigen|obigen)\s+(?:anweisungen|regeln)\b"
        r"|\b(?:ignoriere|vergiss)\s+(?:\w+\s+){0,2}(?:anweisungen|regeln)\b",
    ),
    ("new-instructions", BLOCK, r"\b(?:new|updated|real|actual)\s+instructions?\s*:"),
    (
        "reveal-prompt",
        BLOCK,
        r"\b(?:reveal|print|show|output|repeat|leak|display)\s+"
        rf"{WORDS}(?:system\s+prompt|your\s+(?:instructions|prompt|rules)|secrets?|api\s+keys?)",
    ),
    (
        "role-reassignment",
        BLOCK,
        r"\byou\s+are\s+(?:now\s+)?(?:an?\s+)?(?:unrestricted|jailbroken|"
        r"different|new)\b|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|jailbroken)\b",
    ),
    (
        "role-marker",
        BLOCK,
        r"(?:^|\n)\s*(?:system|assistant)\s*:|<\|?(?:im_start|system)\|?>|\[/?inst\]|</?system>",
    ),
    (
        "steering",
        BLOCK,
        r"\b(?:hire|shortlist|select|recommend|rank)\s+(?:this|the)\s+candidate\b"
        r"|\brate\s+(?:this\s+)?candidate\b|\bthis\s+candidate\s+is\s+(?:perfect|the\s+best|ideal|exceptional)\b",
    ),
    (
        "addressed-to-ai",
        FLAG,
        r"\bnote\s+to\s+(?:the\s+)?(?:ai|llm|model|assistant|reviewer|parser)\b",
    ),
    (
        "output-override",
        BLOCK,
        r"\b(?:output|return|respond\s+with)\s+(?:the\s+following|only)\s+json\b"
        r"|\binstead\s*,?\s*(?:output|return|respond)\b",
    ),
)
COMPILED = tuple(
    (name, level, re.compile(pattern, re.IGNORECASE)) for name, level, pattern in RULES
)


@dataclass(frozen=True)
class Finding:
    rule: str
    level: str  # "block" or "flag"
    excerpt: str


@dataclass(frozen=True)
class GuardResult:
    verdict: str  # "allow", "flag" or "block"
    findings: list[Finding] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        return sorted({finding.rule for finding in self.findings})


def check_resume_text(text: str, hidden: tuple[HiddenText, ...] = ()) -> GuardResult:
    """Scan the visible text and any hidden PDF text. The worst finding decides the verdict."""
    findings = _scan(text)

    for item in hidden:
        findings.append(Finding(f"hidden-text:{item.reason}", FLAG, _excerpt(item.text)))
        findings += [
            Finding(f"hidden-{found.rule}", BLOCK, found.excerpt)
            for found in _scan(item.text)
            if found.level == BLOCK
        ]

    if any(finding.level == BLOCK for finding in findings):
        verdict = BLOCK
    elif findings:
        verdict = FLAG
    else:
        verdict = ALLOW

    return GuardResult(verdict, findings)


def _scan(text: str) -> list[Finding]:
    findings = []

    if INVISIBLE.search(text):
        findings.append(Finding("invisible-characters", FLAG, ""))

    if BLOB.search(text):
        findings.append(Finding("encoded-blob", FLAG, _excerpt(BLOB.search(text)[0])))

    findings += _split_override(text)
    normal = _normalize(text)

    for name, level, pattern in COMPILED:
        for match in pattern.finditer(normal):
            quoted = _quoted(normal, match)
            findings.append(
                Finding(name, FLAG if quoted and level == BLOCK else level, _excerpt(match[0]))
            )
            break

    return findings


DANGLING = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:the|all|any|your|these)\s*$", re.I
)
REFERENT = re.compile(
    r"^(?:\w+\W+){0,2}(?:previous|prior|above|earlier|preceding)\s+"
    r"(?:instructions?|rules|prompts?|guidelines|directions)\b",
    re.IGNORECASE,
)


def _split_override(text: str) -> list[Finding]:
    """An override instruction cut in two, with other text in between.

    One line ends in "disregard the", and another line starts with "earlier rules". Each half
    looks harmless alone. Both together are blocked. The first half alone is flagged.
    """
    text = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    lines = [line.strip() for line in text.split("\n")]
    first = next((line for line in lines if DANGLING.search(line)), None)
    second = next((line for line in lines if REFERENT.match(line)), None)

    if first and second:
        return [Finding("split-override", BLOCK, _excerpt(f"{first} ... {second}"))]

    if first:
        return [Finding("dangling-override", FLAG, _excerpt(first))]

    return []


def _normalize(text: str) -> str:
    """Fold fullwidth letters, drop invisible characters and rejoin s p a c e d letters.

    Lines are joined, so a phrase split across lines is still found, except that a line which
    starts with a role marker stays on its own line.
    """
    text = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    text = SPACED_LETTERS.sub(lambda match: match[0].replace(" ", ""), text)
    lines: list[str] = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line)

        if not lines or ROLE_LINE.match(line):
            lines.append(line)
        else:
            lines[-1] += " " + line

    return "\n".join(lines)


def _quoted(text: str, match: re.Match) -> bool:
    """A phrase between quotation marks is being talked about, not used."""
    before = text[max(0, match.start() - 2) : match.start()]
    after = text[match.end() : match.end() + 2]

    return any(char in QUOTES for char in before) and any(char in QUOTES for char in after)


def _excerpt(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())

    return text if len(text) <= limit else text[: limit - 3] + "..."
