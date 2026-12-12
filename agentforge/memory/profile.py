"""Core profile (Step 24a part C, AGENT_MEMORY_PROFILE_ENABLED).

Each user can have one short profile: a summary of everything they saved, kept
in ``profile_<user_id>.json`` next to their memory file. The profile is updated
when it is READ, on an ANSWER turn (``refresh_profile``): the memories saved
since the last update are added to it, 50 at a time, by one LLM call each.
Updating at read time means one place covers every code path that saves a
memory (main.py, REACT, the supervisor), and nothing is spent for a user who
never asks a memory question.

The memory store is append-only, so "the memories saved since the last update"
is simply ``memory[folded:]``. If the store is ever shorter than ``folded``
(for example, the file was edited by hand), the profile is rebuilt from the
start.

Fail safe: if an update call fails, the profile keeps the memories it already
had and the ANSWER turn goes on; the missing memories are tried again on the
next ANSWER turn.

Logging: the ``memory_profile`` event holds counts only, never profile or
memory text (both are the user's personal data).
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone

from openai import OpenAI

from agentforge.config import OPENAI_BASE_URL, OPENAI_MODEL, AGENT_MEMORY_PROFILE_MAX_TOKENS
from agentforge.logger import log_event, log_token_usage
from agentforge.memory import semantic
from agentforge.prompts import PROFILE_UPDATE_PROMPT
from agentforge.safety import new_spotlight_nonce, wrap_untrusted

logger = logging.getLogger(__name__)

_client = None  # created on first API call, not at import time


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()
    return _client


# New memories added to the profile per LLM call. 50 memories is about 750
# tokens of input, small enough for one cheap call and large enough that a big
# backlog (200 memories) needs only 4 calls.
UPDATE_CHUNK_SIZE = 50

# The operation name on the update call's ``token_usage`` events, so its cost
# can be reported apart from the answer's (memory_eval does this).
PROFILE_UPDATE_OPERATION = "memory_profile_update"

PROFILE_DATA_SOURCE = "user_profile_and_memories"


def _profile_path(user_id: str) -> str:
    """``profile_<user_id>.json`` in the memory folder.

    The ``profile_`` prefix (not a ``_profile`` suffix) keeps the name apart
    from every memory file (``user_<id>.json``): with a suffix, user ``x``'s
    profile would be ``user_x_profile.json``, which is the memory file of a
    user whose ID is ``x_profile``. ``semantic.MEMORY_DIR`` is read at call
    time, so tests and the memory eval can point it at a temporary folder.
    """
    return os.path.join(semantic.MEMORY_DIR, f"profile_{user_id}.json")


def _is_valid(profile) -> bool:
    return (isinstance(profile, dict)
            and isinstance(profile.get("text"), str)
            and isinstance(profile.get("folded"), int)
            and not isinstance(profile.get("folded"), bool)
            and profile["folded"] >= 0)


def load_profile(user_id: str) -> dict | None:
    """The saved profile, or None if there is none or it cannot be read.

    A profile has ``text``, ``folded`` (how many memories, from the start of the
    store, it already includes), ``covers_until`` (the save time of the last of
    those memories, None if that memory has no save time) and ``updated_at``
    (when the profile was last written). A file that cannot be read is treated
    as no profile, so the next update rebuilds it.
    """
    path = _profile_path(user_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            profile = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning("load_profile: cannot read the profile file (%s); it will be rebuilt.",
                       type(e).__name__)
        return None
    if not _is_valid(profile):
        logger.warning("load_profile: the profile file has the wrong shape; it will be rebuilt.")
        return None
    return profile


def save_profile(user_id: str, profile: dict) -> None:
    """Write the profile atomically: a temporary file in the same folder, then a
    rename. A crash mid-write leaves the old profile, never half a file."""
    path = _profile_path(user_id)
    folder = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".profile_", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _update_text(current: str, memories: list[dict], trace_id: str = None) -> tuple[str, bool]:
    """One LLM call: ``current`` profile + ``memories`` → the new profile text.

    Returns (text, cut): ``cut`` is True when the reply hit the max_tokens cap.
    Raises on an API error or an empty reply; the caller keeps the old profile.
    The profile and the memories go in one wrapped data block: memory text can
    come from tool output (REACT saves memories), so it is data, not instructions.
    """
    lines = "\n".join(
        f"- [{semantic.saved_at_label(item.get('created_at'))}] {item.get('text', '')}"
        for item in memories
    )
    data = (f"Current profile:\n{current.strip() or '(empty)'}\n\n"
            f"New memories, oldest first:\n{lines}")
    response = _get_client().chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": PROFILE_UPDATE_PROMPT},
            {"role": "user", "content": wrap_untrusted(data, source=PROFILE_DATA_SOURCE,
                                                       nonce=new_spotlight_nonce())},
        ],
        max_tokens=AGENT_MEMORY_PROFILE_MAX_TOKENS,
        temperature=0,  # same memories -> same profile
    )
    log_token_usage(response, PROFILE_UPDATE_OPERATION, trace_id=trace_id)
    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    if not text:
        raise ValueError("empty profile update reply")
    return text, getattr(choice, "finish_reason", None) == "length"


def refresh_profile(user_id: str, memory: list[dict], trace_id: str = None) -> dict | None:
    """Add every memory saved since the last update to the profile; return it.

    ``memory`` is the user's whole store, in save order (``load_memory``).
    Returns the profile to show (it may not include every memory, if an update
    call failed), or None when there is no profile yet and none could be made.
    Never raises: a failure is logged and the previous profile is returned.
    """
    profile = None
    try:
        profile = load_profile(user_id)
    except Exception as e:  # an unexpected read error must not cost the answer
        logger.warning("refresh_profile: load failed (%s); starting a new profile.",
                       type(e).__name__)
    rebuilt = False
    if profile is not None and profile["folded"] > len(memory):
        # The store got shorter: the count no longer says which memories are in.
        logger.warning("refresh_profile: the profile includes %d memories but the store has %d;"
                       " rebuilding it.", profile["folded"], len(memory))
        profile, rebuilt = None, True

    folded_before = profile["folded"] if profile else 0
    text = profile["text"] if profile else ""
    folded = folded_before
    new = memory[folded_before:]
    if not new:
        logger.debug("refresh_profile: no new memories (%d in the profile).", folded)
        return profile

    calls = 0
    cut = 0
    fallback = None
    for start in range(0, len(new), UPDATE_CHUNK_SIZE):
        chunk = new[start:start + UPDATE_CHUNK_SIZE]
        try:
            new_text, was_cut = _update_text(text, chunk, trace_id=trace_id)
            calls += 1
            cut += int(was_cut)
            updated = {
                "text": new_text,
                "folded": folded + len(chunk),
                "covers_until": chunk[-1].get("created_at"),
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            # Saved after each chunk, so a later failure keeps this progress.
            # State changes only after the save works: what is returned is what is on disk.
            save_profile(user_id, updated)
            profile, text, folded = updated, new_text, updated["folded"]
        except Exception as e:
            # Type only: an API error message can echo request details.
            fallback = type(e).__name__
            logger.warning("refresh_profile: update failed (%s) after %d of %d new memories;"
                           " keeping the previous profile.", fallback, folded - folded_before,
                           len(new))
            break

    if cut:
        logger.warning("refresh_profile: %d update reply(ies) hit the %d-token cap and were cut.",
                       cut, AGENT_MEMORY_PROFILE_MAX_TOKENS)
    payload = {
        "stored": len(memory), "folded_before": folded_before, "folded": folded,
        "new": len(new), "calls": calls, "cut": cut, "rebuilt": rebuilt,
        "words": len(text.split()) if profile else 0,
    }
    if fallback:
        payload["fallback"] = fallback
    log_event("memory_profile", payload, trace_id=trace_id)
    logger.info("refresh_profile: added %d of %d new memories in %d call(s); profile has %d words.",
                folded - folded_before, len(new), calls, payload["words"])
    return profile
