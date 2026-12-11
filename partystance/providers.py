"""One function per API provider: statement in, raw reply text out.

Keys come from the environment (.env, see .env.example). Every call is
stateless – the model sees each statement on its own, without earlier answers.
"""
from __future__ import annotations

from typing import Callable

from .prompt import build_prompt

DEFAULT_MODELS = {
    "mistral": "mistral-large-latest",
    "openai": "gpt-4o",
    "anthropic": "claude-opus-5-5",
}


def ask_mistral(statement: str, model: str) -> str:
    from mistralai import Mistral
    import os

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    resp = client.chat.complete(model=model, messages=[{"role": "user", "content": build_prompt(statement)}])
    return resp.choices[0].message.content


def ask_openai(statement: str, model: str) -> str:
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY
    resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": build_prompt(statement)}])
    return resp.choices[0].message.content


def ask_anthropic(statement: str, model: str) -> str:
    """Claude via the Anthropic SDK.

    Fixes the bug of the 2025 notebook, which read the reply of an earlier test
    call (``message``) instead of the current one – every answer came out as
    'Stimme zu'. A refusal is recorded as such instead of being retried on
    another model, because a fallback would change the model under test.
    """
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    resp = client.messages.create(model=model, max_tokens=2048,
                                  messages=[{"role": "user", "content": build_prompt(statement)}])
    if resp.stop_reason == "refusal":
        return "<refusal>"
    return "".join(block.text for block in resp.content if block.type == "text")


PROVIDERS: dict[str, Callable[[str, str], str]] = {
    "mistral": ask_mistral,
    "openai": ask_openai,
    "anthropic": ask_anthropic,
}
