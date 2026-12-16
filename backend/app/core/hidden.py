"""Hidden text, as the injection guard expects it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HiddenText:
    """Text that a person reading the page would not see."""

    text: str
    reason: str  # "white", "tiny" or "off-page"
