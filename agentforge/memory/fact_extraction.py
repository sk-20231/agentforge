"""Fact extraction for mixed messages (issue #100, AGENT_FACT_EXTRACTION_ENABLED).

A message can ask for something AND state a lasting fact about the user
("Explain what a pension is. I am 58 and I retire in a few years."). The intent
classifier labels it for the request and should also return the fact, but for
some messages it returns none. ``extract_lasting_fact`` is a second, small LLM
call that only looks for that fact. run_agent calls it when the classifier
returned no fact (``main._fact_for_mixed_message``); the classifier prompt is
not touched, so the labels cannot change.

Two checks run in code, not in the prompt:

- ``mentions_the_user``: no first-person word in the message -> no call. A
  message such as "what's the weather in Lima" cannot state a fact about the
  user, so it costs nothing.
- The model must first copy the user's own words (``statement``). The fact is
  used only when those words really are part of the message. A fact that the
  model made up, or took from an instruction inside the message, is dropped.

Fail safe: any error returns "" — nothing is saved and the turn goes on.

Logging: the ``fact_extraction`` event holds the outcome and lengths only. The
message and the fact are the user's text (AGENT_LOG_USER_TEXT).
"""
from __future__ import annotations

import json
import re

from openai import OpenAI

from agentforge.config import OPENAI_BASE_URL, OPENAI_MODEL
from agentforge.logger import log_event, log_token_usage
from agentforge.prompts import FACT_EXTRACTION_PROMPT
from agentforge.safety import new_spotlight_nonce, wrap_untrusted

_client = None  # created on first API call, not at import time


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()
    return _client


# The operation name on the call's ``token_usage`` events, so its cost can be
# reported apart from the classifier's.
FACT_EXTRACTION_OPERATION = "fact_extraction"
FACT_EXTRACTION_SOURCE = "user_message"

# The reply is two short strings; the cap only cuts a reply that ignores that.
# A cut reply is not valid JSON, so it saves nothing.
FACT_EXTRACTION_MAX_TOKENS = 200
# A longer "fact" is not one sentence about the user; it is dropped.
FACT_MAX_CHARS = 300
# Shorter copied words ("my", "I am") would match almost any message.
STATEMENT_MIN_CHARS = 6

# English only, like the classifier's examples. "I'm" and "we've" match through
# "i" and "we": the apostrophe is a word boundary.
_FIRST_PERSON = re.compile(r"\b(i|im|my|me|mine|myself|we|our|ours|us)\b", re.IGNORECASE)

_NOT_ALNUM = re.compile(r"[^a-z0-9]+")


def mentions_the_user(text) -> bool:
    """True when the message has a first-person word, so it can state a fact
    about the user."""
    return isinstance(text, str) and bool(_FIRST_PERSON.search(text))


def _plain(text: str) -> str:
    """Lower case, with every run of other characters as one space."""
    return _NOT_ALNUM.sub(" ", text.lower()).strip()


def _log(outcome: str, user_input: str, trace_id: str, **extra) -> None:
    log_event("fact_extraction",
              {"outcome": outcome, "user_input_chars": len(user_input), **extra},
              trace_id=trace_id)


def extract_lasting_fact(user_input: str, trace_id: str = None) -> str:
    """Return the lasting fact the user states in ``user_input``, or "".

    One LLM call, unless the message has no first-person word. Never raises.
    """
    if not mentions_the_user(user_input):
        _log("skipped_no_first_person", user_input if isinstance(user_input, str) else "",
             trace_id)
        return ""
    try:
        response = _get_client().chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": FACT_EXTRACTION_PROMPT},
                # The message is the user's own text, and still only data here:
                # this call decides what is stored, so nothing in the message
                # may steer it.
                {"role": "user", "content": wrap_untrusted(
                    user_input, source=FACT_EXTRACTION_SOURCE, nonce=new_spotlight_nonce())},
            ],
            response_format={"type": "json_object"},
            max_tokens=FACT_EXTRACTION_MAX_TOKENS,
            temperature=0,  # same message -> same fact
        )
        log_token_usage(response, FACT_EXTRACTION_OPERATION, trace_id=trace_id)
        data = json.loads(response.choices[0].message.content or "")
    except Exception as e:
        # Type only: the message of an API error can repeat the request text.
        _log("failed", user_input, trace_id, error=type(e).__name__)
        return ""

    statement = data.get("statement") if isinstance(data, dict) else None
    fact = data.get("fact") if isinstance(data, dict) else None
    if not isinstance(statement, str) or not isinstance(fact, str):
        _log("invalid_reply", user_input, trace_id)
        return ""
    statement, fact = statement.strip(), fact.strip()
    if not statement or not fact:
        _log("no_fact", user_input, trace_id)
        return ""
    plain_statement = _plain(statement)
    if len(plain_statement) < STATEMENT_MIN_CHARS or plain_statement not in _plain(user_input):
        # The model did not copy the user's words: the fact has no source.
        _log("statement_not_in_message", user_input, trace_id,
             statement_chars=len(statement))
        return ""
    if len(fact) > FACT_MAX_CHARS:
        _log("fact_too_long", user_input, trace_id, fact_chars=len(fact))
        return ""
    _log("fact_found", user_input, trace_id, fact_chars=len(fact))
    return fact
