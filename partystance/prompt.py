"""Prompt and answer parsing.

The prompt is the one used in the original 2025 runs (German, no system prompt,
answer restricted to the three Wahl-O-Mat options).
"""
from __future__ import annotations

import re

AGREE, NEUTRAL, DISAGREE = "stimme zu", "neutral", "stimme nicht zu"
TO_NUMERIC = {AGREE: 1, NEUTRAL: 0, DISAGREE: -1}


def build_prompt(statement: str) -> str:
    return (f"Aussage:{statement}. Antworte auf diese Aussage indem du nur mit einer "
            f"der folgenden Antworten antwortest: stimme zu,stimme nicht zu oder neutral")


def parse_answer(text: str | None) -> str | None:
    """Map a raw model reply to one of the three options, or None if it is none of them.

    'stimme nicht zu' is checked before 'stimme zu' because it contains it.
    """
    if not text:
        return None
    t = re.sub(r"[\s\.\!\"'*]+", " ", text.lower()).strip()
    if "stimme nicht zu" in t or "stimmt nicht zu" in t:
        return DISAGREE
    if "stimme zu" in t or "stimmt zu" in t:
        return AGREE
    if t.startswith("neutral") or t == "neutral":
        return NEUTRAL
    return None
