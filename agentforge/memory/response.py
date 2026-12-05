from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime, timezone

from openai import OpenAI

from agentforge.config import (
    OPENAI_MODEL, OPENAI_BASE_URL, AGENT_MEMORY_DATES_ENABLED, AGENT_MEMORY_ANSWER_TOP_K,
)
from agentforge.memory.semantic import load_memory, search_memories
from agentforge.logger import log_event, log_token_usage
from agentforge.prompts import MEMORY_DATES_RULES, SPOTLIGHT_INSTRUCTIONS, history_for_chat

_client = None  # created on first API call, not at import time

def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()
    return _client

logger = logging.getLogger(__name__)

# Shown in place of the save time for a memory stored before memories had a
# ``created_at`` field, or with a value that does not parse.
MEMORY_DATE_UNKNOWN = "date unknown"


def _saved_at_label(created_at) -> str:
    """A memory's save time as ``YYYY-MM-DD HH:MM:SS UTC``, or MEMORY_DATE_UNKNOWN."""
    if not created_at or not isinstance(created_at, str):
        return MEMORY_DATE_UNKNOWN
    try:
        saved = datetime.fromisoformat(created_at)
    except ValueError:
        return MEMORY_DATE_UNKNOWN
    if saved.tzinfo is not None:
        saved = saved.astimezone(timezone.utc)
    # A time without a zone is taken as UTC: store_memory always writes UTC.
    return saved.strftime("%Y-%m-%d %H:%M:%S UTC")


def _memory_lines(memory: list[dict], with_dates: bool) -> str:
    """One ``- `` line per memory, in file order (which is save order).

    ``with_dates`` False gives exactly the pre-Step-24a format.
    """
    if not with_dates:
        return "\n".join(f"- {item['text']}" for item in memory)
    return "\n".join(
        f"- [{_saved_at_label(item.get('created_at'))}] {item['text']}" for item in memory
    )


def _memories_for_prompt(user_id: str, user_input: str, memory: list[dict],
                         trace_id: str = None, history: list[dict] = None) -> list[dict]:
    """The memories to put in the ANSWER prompt (Step 24a part B1).

    AGENT_MEMORY_ANSWER_TOP_K = 0, or a store that small: all of them, no
    embedding call. Otherwise the top K by similarity to the question, in save
    order. If the search fails, all memories are used: a longer prompt is
    better than an answer that misses a fact.

    With chat ``history``, the search query is the previous user message
    joined to this one (see ``_search_query``); the prompt keeps only the
    user's own words.

    The ``memory_search`` event records counts, whether the previous message
    was joined, and ``kept_ids`` (memory IDs, ``None`` for a memory saved
    before IDs existed) — never any text.
    """
    top_k = AGENT_MEMORY_ANSWER_TOP_K
    if top_k <= 0 or len(memory) <= top_k:
        return memory
    query = _search_query(user_input, history)
    joined = query != user_input
    try:
        chosen = search_memories(user_id, query, top_k, memory=memory)
    except Exception as e:
        # Type only: an API error message can echo request details.
        logger.warning("answer_with_memory: memory search failed (%s); using all %d memories.",
                       type(e).__name__, len(memory))
        log_event("memory_search", {"stored": len(memory), "kept": len(memory),
                                    "top_k": top_k, "joined_previous": joined,
                                    "fallback": type(e).__name__},
                  trace_id=trace_id)
        return memory
    logger.info("answer_with_memory: searched %d memories, kept %d (previous message joined: %s).",
                len(memory), len(chosen), joined)
    log_event("memory_search", {"stored": len(memory), "kept": len(chosen), "top_k": top_k,
                                "joined_previous": joined,
                                "kept_ids": [item.get("id") for item in chosen]},
              trace_id=trace_id)
    return chosen


def _search_query(user_input: str, history: list[dict] = None) -> str:
    """The text to embed for the memory search: the previous user message, if
    any, joined to this one.

    A follow-up such as "What colour is it?" says nothing about WHAT it asks
    about, so on its own it can rank the right memory below the cut (measured:
    rank 27 of 202). Joined to the previous user message ("What car do I
    drive? What colour is it?") it ranked 2nd. Chosen over an LLM rewrite
    (``conversation.rewrite_query``): no extra LLM call on every turn, and in
    the same check the right memory was in the top 2 every time.
    Only the user's own messages are used, never an assistant reply.
    """
    if not history or not user_input or not user_input.strip():
        return user_input
    for message in reversed(history):
        if message.get("role") == "user":
            previous = message.get("content")
            if isinstance(previous, str) and previous.strip():
                return f"{previous.strip()} {user_input.strip()}"
            break
    return user_input


def answer_with_memory(
    user_id: str,
    user_input: str,
    history: list[dict] = None,
    stream: bool = False,
    trace_id: str = None,
    model: str = None,
) -> str | Iterator[str]:
    """Answer a question using the user's stored memory and conversation history.

    Args:
        user_id:  Identifies whose semantic memory to load.
        user_input: The user's question.
        history:  Conversation history (role/content dicts) for multi-turn context.
        stream:   If True, returns an Iterator[str] that yields tokens one by one
                  (stream=True on the OpenAI call). If False (default), returns
                  the full response as a str — fully backward compatible.
        model:    Routed model (Step 28). None → OPENAI_MODEL. ANSWER is a routine
                  intent (small tier), but a low-confidence route can still pass the
                  frontier model here, so we honour whatever run_agent selected.
    """
    model = model or OPENAI_MODEL
    try:
        memory = load_memory(user_id)
    except Exception:
        return "I couldn't load your saved information. Please try again."
    memory = _memories_for_prompt(user_id, user_input, memory, trace_id, history=history)

    system_text = (
        "You are a helpful assistant. Use the user's stored personal "
        "information to answer their question in a natural way. "
        "Do not invent facts."
    )
    with_dates = AGENT_MEMORY_DATES_ENABLED and bool(memory)
    if not memory:
        memory_text = "No stored personal information yet."
    else:
        memory_text = _memory_lines(memory, with_dates)
    if with_dates:
        system_text = f"{system_text}\n\n{MEMORY_DATES_RULES}"
        undated = sum(1 for item in memory if not item.get("created_at"))
        logger.debug(
            "answer_with_memory: %d memories in prompt with save times (%d without a date).",
            len(memory), undated,
        )
    else:
        logger.debug("answer_with_memory: %d memories in prompt, no save times.", len(memory))

    messages = [
        {
            "role": "system",
            "content": system_text,
        },
        {
            "role": "system",
            "content": f"Known information about the user:\n{memory_text}",
        },
    ]
    if history:
        # Earlier assistant turns are external text re-entering the prompt (see
        # prompts.history_for_chat); the user's own turns stay as real messages.
        # The wrapped turns need the same spotlight rules every other pipeline
        # gives the model — the wrap's one-line preamble alone did not hold (3/3).
        messages.append({"role": "system", "content": SPOTLIGHT_INSTRUCTIONS})
        messages.extend(history_for_chat(history))
    messages.append({"role": "user", "content": user_input})

    if stream:
        logger.debug("answer_with_memory: starting streaming response for user=%s.", user_id)
        return _stream_tokens(messages, trace_id=trace_id, model=model)

    try:
        response = _get_client().chat.completions.create(
            model=model,
            messages=messages,
        )
        log_token_usage(response, "memory_answer", trace_id=trace_id)
        return response.choices[0].message.content
    except Exception:
        return "I ran into an error answering your question. Please try again."


def _stream_tokens(messages: list[dict], trace_id: str = None,
                   model: str = None) -> Iterator[str]:
    """Internal generator: streams tokens from the OpenAI API.

    Separated from answer_with_memory so the error-handling is clean:
    if the API call itself fails, the exception propagates to the CLI which
    catches it; if a mid-stream chunk is malformed, we skip it and continue.
    ``model`` (Step 28) is the routed model; None → OPENAI_MODEL.
    """
    response = _get_client().chat.completions.create(
        model=model or OPENAI_MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
    )
    token_count = 0
    for chunk in response:
        if chunk.usage:
            log_token_usage(chunk, "memory_answer_stream", trace_id=trace_id)
        if not chunk.choices:
            continue
        token = chunk.choices[0].delta.content
        if token:
            token_count += 1
            yield token
    logger.debug("_stream_tokens: streamed %d tokens.", token_count)
