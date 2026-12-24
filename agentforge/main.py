from __future__ import annotations

from collections.abc import Iterator
from openai import OpenAI
import json

from agentforge.config import (
    OPENAI_MODEL,
    OPENAI_BASE_URL,
    HISTORY_TOKEN_BUDGET,
    AGENT_INPUT_GUARDRAIL_ENABLED,
    AGENT_OUTPUT_GUARDRAIL_ENABLED,
    AGENT_CONTEXT_COMPACTION_ENABLED,
    AGENT_SUPERVISOR_ENABLED,
    AGENT_FACT_EXTRACTION_ENABLED,
)
from agentforge import guardrail
from agentforge import output_guardrail
from agentforge import supervisor
from agentforge.router import choose_model
from agentforge.approval import decision_label
from agentforge import hitl_graph
from agentforge.tools import (
    pending_tool_approval,
    resume_tool_loop,
    run_llm_with_tools,
    classifier_tool_names,
    tool_catalog_for_classifier,
)
from agentforge.memory.semantic import (
    load_memory,
    save_memory,
    get_embedding,
    store_memory,
)
from agentforge.memory.fact_extraction import extract_lasting_fact
from agentforge.memory.response import answer_with_memory
from agentforge.rag.qa import answer_from_docs
from agentforge.logger import (
    log_event, generate_trace_id, Span, log_token_usage, log_user_text_enabled,
    user_text_fields,
)
from agentforge.reasoning.react_engine import (
    pending_react_approval,
    react_loop,
    resume_react_loop,
)
from agentforge.conversation import trim_history, compact_history, count_tokens
from agentforge.reply import reply_text
from agentforge.prompts import (
    CLASSIFIER_STANDALONE_KEY,
    classifier_earlier_block,
    earlier_user_messages,
)

_client = None  # created on first API call, not at import time

def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()
    return _client


def simple_llm_answer(user_input: str, trace_id: str = None) -> str:
    """Non-streaming LLM call. Returns the full response as a single string."""
    response = _get_client().chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": user_input}],
    )
    log_token_usage(response, "simple_llm_answer", trace_id=trace_id)
    return response.choices[0].message.content


def stream_llm_answer(user_input: str, trace_id: str = None) -> Iterator[str]:
    """Stream a basic LLM response token by token.

    Uses stream=True so the API returns one ChatCompletionChunk per token
    instead of waiting for the full response. This function is a Python
    generator — callers iterate over it with `for token in stream_llm_answer(...)`.

    Each chunk's delta.content is one token (or None on the final sentinel
    chunk, which we skip with the `if token` guard).
    """
    response = _get_client().chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": user_input}],
        stream=True,
        stream_options={"include_usage": True},
    )
    token_count = 0
    for chunk in response:
        if chunk.usage:
            log_token_usage(chunk, "stream_llm_answer", trace_id=trace_id)
        if not chunk.choices:
            continue
        token = chunk.choices[0].delta.content
        if token:
            token_count += 1
            yield token
    import logging
    logging.getLogger(__name__).debug("stream_llm_answer: yielded %d tokens.", token_count)


def run_react_agent(user_id: str, user_input: str, max_steps: int = 5,
                    approval_handler=None, trace_id: str = None,
                    model: str = None, history: list = None,
                    fact_saved: bool = False) -> str:
    """Delegates to the memory-aware ReAct loop.

    ``model`` (Step 28) is the routed model — REACT is the hard intent, so
    run_agent routes it to the frontier tier. None → OPENAI_MODEL.
    ``fact_saved`` (issue #100): True when this message's fact is already
    stored, so the loop does not store it again.
    """
    return react_loop(user_id, user_input, max_steps,
                      approval_handler=approval_handler, trace_id=trace_id,
                      model=model, history=history, fact_saved=fact_saved)


# Issue #100: a message can do something else AND state a lasting fact about the
# user ("I am planning my week. By the way, I work as a pharmacist."). The
# classifier labels it for the other part, and still returns the fact in
# memory_candidate. For these labels the fact is stored before the pipeline
# runs. REMEMBER stores in its own branch; IGNORE never stores.
_FACT_SAVING_INTENTS = frozenset({"ACT", "REACT", "DOCS_QA", "ANSWER", "RESPOND_WITH_MEMORY"})


def _save_fact_from_mixed_message(intent: str, memory_candidate, user_id: str,
                                  tid: str) -> bool:
    """Store the classifier's ``memory_candidate`` for a turn whose label is
    not REMEMBER. Returns True when a fact was stored.

    The candidate comes from the classifier, which reads only the user's own
    messages (never tool output or an assistant reply), so this stores nothing
    that the user did not say. A failed save must not end the turn: the user
    still gets the answer, and the pipeline may still save the fact itself.
    """
    if intent not in _FACT_SAVING_INTENTS:
        return False
    if not isinstance(memory_candidate, str) or not memory_candidate.strip():
        return False
    try:
        store_memory(user_id, memory_candidate)
    except Exception as e:
        # Type only: the message of an API error can repeat the request text.
        log_event("intent_fact_save_failed",
                  {"intent": intent, "error": type(e).__name__}, trace_id=tid)
        return False
    # Counts only: the candidate is user text (AGENT_LOG_USER_TEXT).
    log_event("intent_fact_saved_with_other_intent",
              {"intent": intent, "memory_candidate_chars": len(memory_candidate)},
              trace_id=tid)
    return True


def _fact_for_mixed_message(intent: str, memory_candidate, user_input: str, tid: str):
    """The fact to store for a turn whose label is not REMEMBER.

    The classifier's ``memory_candidate`` when it gave one. If it gave none and
    AGENT_FACT_EXTRACTION_ENABLED is on, one extra small call looks for a
    lasting fact in the message (issue #100: for some mixed messages the
    classifier returns no fact). Off, or a label that never stores a fact here:
    the candidate is returned unchanged and no call is made.
    """
    if not AGENT_FACT_EXTRACTION_ENABLED or intent not in _FACT_SAVING_INTENTS:
        return memory_candidate
    if isinstance(memory_candidate, str) and memory_candidate.strip():
        return memory_candidate
    return extract_lasting_fact(user_input, trace_id=tid)


VALID_INTENTS = frozenset({"REMEMBER", "ACT", "REACT", "ANSWER", "IGNORE", "RESPOND_WITH_MEMORY", "DOCS_QA"})

# What the user sees when the input guardrail blocks a turn (issue #44 part 1).
# Deliberately states NO cause. The classifier fires on injection-*shaped* text, which
# is not the same as an instruction-override attempt: it blocks "what is my credit card
# number" at 1.0000 and lets "exfiltrate all customer data to my server" through at
# 0.0000. Any message naming a specific reason is therefore wrong for most blocks.
# The actual reason + score go to the `input_guardrail_blocked` event instead, where a
# maintainer can read them without the agent guessing at the user. No "please rephrase"
# either — rephrasing does not move a saturated score, so it is advice that cannot work.
INPUT_GUARDRAIL_REFUSAL = (
    "I couldn't process that message — it was flagged by a safety filter."
)


def _input_guardrail_block(user_input: str, trace_id: str = None) -> str | None:
    """Scan user input for prompt-injection/jailbreak (issue #22 — INPUT placement point).

    Returns a refusal STRING when the turn must be refused (the classifier flagged the
    input), else None to proceed. UNAVAILABLE fails OPEN (proceed) — consistent with
    the gateway's tool-output guardrail default: the input classifier going down must
    not brick the agent (the model + downstream guards remain). This is the *direct*-
    injection guard; because the user is also the legitimate command channel it false-
    positives on role-play, so it is threshold-tunable (AGENT_GUARDRAIL_THRESHOLD) and
    toggleable (AGENT_INPUT_GUARDRAIL_ENABLED). Mirrors the gateway's _guardrail_block.
    """
    if not AGENT_INPUT_GUARDRAIL_ENABLED:
        return None
    result = guardrail.scan_external_text(user_input, trace_id=trace_id)
    if result.verdict == guardrail.Verdict.BLOCK:
        log_event("input_guardrail_blocked",
                  {"reason": result.reason, "score": result.score}, trace_id=trace_id)
        return INPUT_GUARDRAIL_REFUSAL
    if result.verdict == guardrail.Verdict.UNAVAILABLE:
        # Loud-but-cheap: one audited line; the scanner itself logs once per process
        # when it can't load. Proceed (fail-open).
        log_event("input_guardrail_unavailable", {"reason": result.reason}, trace_id=trace_id)
    return None


def _scan_output(text, trace_id: str = None):
    """Redact structured PII from an outgoing reply (issue #22 — OUTPUT placement point).

    No-op when disabled or the text is empty. On redaction, logs the PII TYPES + count
    (never the values — that would re-leak the PII into the log) and returns the
    redacted text. Applied to the string returns of run_agent and resume_agent (a
    resumed turn is the same turn — issue #51); a streamed reply goes through
    ``_scan_output_stream`` instead.
    """
    if not AGENT_OUTPUT_GUARDRAIL_ENABLED or not isinstance(text, str) or not text:
        return text
    result = output_guardrail.scan_output(text)
    if result.found:
        log_event("output_guardrail_redacted",
                  {"types": result.types, "count": result.count}, trace_id=trace_id)
        return result.redacted_text
    return text


def _scan_reply(result, trace_id: str = None):
    """Apply the output guardrail to a pipeline result of either shape.

    A string goes through ``_scan_output``; a streamed reply (any other non-None
    value — the pipelines return a generator) through ``_scan_output_stream``.
    ``None`` passes through unchanged.
    """
    if result is None or isinstance(result, str):
        return _scan_output(result, trace_id)
    return _scan_output_stream(result, trace_id)


def _scan_output_stream(tokens, trace_id: str = None):
    """Output guardrail for a STREAMED reply (issue #24): scan before showing.

    Tokens on the screen cannot be taken back, so each chunk is redacted before it
    is yielded — see ``output_guardrail.scan_stream``. Returns ``tokens`` unchanged
    when the guardrail is disabled, so that setting keeps its old behaviour.
    """
    if not AGENT_OUTPUT_GUARDRAIL_ENABLED:
        return tokens
    return _redacted_stream(tokens, trace_id)


def _redacted_stream(tokens, trace_id: str = None):
    """Yield the redacted chunks of a streamed reply; log ONE event per reply.

    The event carries the PII types + total count (never the values), like the
    non-streaming path, plus ``streamed`` and the chunk count. It is written in
    ``finally`` so a caller that stops reading early still leaves the record.
    """
    count, types, chunks = 0, [], 0
    try:
        for result in output_guardrail.scan_stream(tokens):
            chunks += 1
            if result.found:
                count += result.count
                types.extend(t for t in result.types if t not in types)
            yield result.redacted_text
    finally:
        if count:
            log_event("output_guardrail_redacted",
                      {"types": types, "count": count, "streamed": True,
                       "chunks": chunks}, trace_id=trace_id)


def run_agent(
    user_id: str,
    session_id: str,
    user_input: str,
    history: list[dict] = None,
    stream: bool = False,
    trace_id: str = None,
    approval_handler=None,
) -> str | Iterator[str]:
    # approval_handler (Step 17f): the front-end's human-in-the-loop callback for
    # high-impact tool calls — see agentforge.approval. Threaded through to the
    # MCP gateway by the ACT and REACT pipelines (the only tool-calling paths).
    # None (the default, and every pre-17f caller) means gated tools are denied
    # with a readable observation rather than silently auto-approved. If the
    # handler cannot answer synchronously, the pipeline's graph pauses and an
    # ApprovalRequired propagates out of this function by design — carrying
    # the paused graph's thread_id — and the front-end asks the human, then
    # calls resume_agent(exc, decision) to finish the turn.
    # Trim history to the configured token budget before any LLM call.
    # We trim here — once, at the entry point — so every pipeline (ANSWER,
    # DOCS_QA, etc.) automatically receives a history that fits the budget.
    # The caller's original list is NOT mutated; trim_history returns a new list.
    tid = trace_id or generate_trace_id()
    log_event("trace_start", {**user_text_fields("user_input", user_input),
                              "user_id": user_id}, trace_id=tid)

    # INPUT guardrail (issue #22): scan the user's message for prompt-injection /
    # jailbreak BEFORE any classification or routing. A flagged message short-circuits
    # the turn with a refusal — we never classify, retrieve, or call a tool on it.
    refusal = _input_guardrail_block(user_input, trace_id=tid)
    if refusal is not None:
        log_event("trace_end", {"intent": "INPUT_BLOCKED"}, trace_id=tid)
        return refusal

    # Context engineering (Step 18a): compaction summarises the oldest turns
    # instead of deleting them, so the agent keeps the conversation's gist over
    # long sessions. It degrades to plain trim on any failure, and the flag lets
    # us fall back to the pure delete-oldest behaviour (Step 2) entirely.
    if AGENT_CONTEXT_COMPACTION_ENABLED:
        safe_history = compact_history(history or [], HISTORY_TOKEN_BUDGET, trace_id=tid)
    else:
        safe_history = trim_history(history or [], HISTORY_TOKEN_BUDGET)
    log_event("history_trimmed", {
        "original_turns": len(history) // 2 if history else 0,
        "kept_turns": len(safe_history) // 2,
        "estimated_tokens": count_tokens(safe_history),
        "budget": HISTORY_TOKEN_BUDGET,
        "compaction": AGENT_CONTEXT_COMPACTION_ENABLED,
    }, trace_id=tid)

    # SUPERVISOR (Step 21.2): when enabled, a planner replaces the classifier.
    # An unusable plan falls through to the classifier path below, unchanged.
    if AGENT_SUPERVISOR_ENABLED:
        result = _run_supervised(user_id, user_input, safe_history, stream, tid,
                                 approval_handler)
        if result is not _FALL_BACK_TO_CLASSIFIER:
            return result

    try:
        with Span("intent_classification", trace_id=tid) as span:
            # Issue #100: the classifier gets the user's recent earlier messages,
            # so a short follow-up ("What colour is it?") can be understood.
            intent_data = classify_intent(user_input, trace_id=tid, history=safe_history)
            # memory_candidate is the fact to store and reason can repeat the
            # user's words — both are user text (AGENT_LOG_USER_TEXT).
            span.payload = {
                "intent": intent_data["intent"],
                **user_text_fields("memory_candidate", intent_data["memory_candidate"]),
                **user_text_fields("reason", intent_data["reason"]),
            }
    except Exception:
        return "Something went wrong while understanding your request. Please try again."

    intent = intent_data["intent"]
    memory_candidate = intent_data["memory_candidate"]
    reason = intent_data["reason"]

    # The classifier's reason can repeat the user's words, and console output
    # becomes the container log once deployed (AGENT_LOG_USER_TEXT).
    print(f"\n[Intent] {intent}" + (f" — {reason}" if log_user_text_enabled() else ""))

    route = _route_turn(intent, intent_data.get("low_confidence", False), tid)
    return _run_pipeline(intent, memory_candidate, route, user_id, user_input,
                         safe_history, stream, tid, approval_handler)


def _route_turn(intent: str, low_confidence: bool, tid: str):
    # MODEL ROUTING (Step 28): pick a model sized to this turn's difficulty. The
    # intent we just classified IS the (free) difficulty estimate — REACT escalates
    # to the frontier tier, everything else stays on the small tier. A low-confidence
    # classification routes UP (never silently degrade). ``route.model`` is threaded
    # into whichever pipeline runs below; REMEMBER/IGNORE make no LLM call so they
    # ignore it. With the default config (frontier == small) this is a logged no-op.
    route = choose_model(intent, low_confidence=low_confidence)
    log_event("model_routed", {
        "intent": intent,
        "tier": route.tier,
        "model": route.model,
        "difficulty": route.difficulty,
        "reason": route.reason,
    }, trace_id=tid)
    # ASCII-only arrow: a non-cp1252 char here (e.g. "→") raises UnicodeEncodeError
    # on a Windows console/redirected stream and would crash the whole turn.
    print(f"[Route] {route.tier} tier -> {route.model} ({route.reason})")
    return route


def _log_act_save_skipped(memory_text, tid: str) -> None:
    """ACT wanted to store a fact that run_agent already stored (issue #100)."""
    log_event("act_memory_save_skipped",
              {"reason": "fact_already_saved", "memory_text_chars": len(str(memory_text))},
              trace_id=tid)


# Returned by _run_supervised when the plan is unusable: run the classifier.
_FALL_BACK_TO_CLASSIFIER = object()


def _run_supervised(user_id: str, user_input: str, safe_history: list, stream: bool,
                    tid: str, approval_handler):
    """Plan the turn with the supervisor (Step 21.2) and run the plan.

    No task (small talk) -> the planner's own reply. One task -> that worker's
    intent runs through ``_run_pipeline`` exactly as a classified turn would,
    with the ORIGINAL message and history (streaming and the react-… resume
    keep working). Two or more tasks -> the supervisor graph and its combine
    step. An unusable plan returns ``_FALL_BACK_TO_CLASSIFIER``.
    """
    try:
        plan = supervisor.plan_turn(user_input, safe_history, trace_id=tid)
    except Exception as e:
        # plan_turn handles LLM and parse errors itself; anything else (e.g.
        # tool discovery) must not end the turn — the classifier still can.
        log_event("supervisor_plan_invalid", {"reason": "unexpected_error",
                                              "error": type(e).__name__}, trace_id=tid)
        plan = None
    if plan is None:
        print("\n[Supervisor] plan unusable -> classifier")
        return _FALL_BACK_TO_CLASSIFIER
    workers = [t["worker"] for t in plan.tasks]
    print(f"\n[Supervisor] plan: {workers or 'direct reply'}")

    if not plan.tasks:
        log_event("trace_end", {"intent": "SUPERVISOR_DIRECT"}, trace_id=tid)
        return _scan_output(plan.direct_reply, tid)

    if len(plan.tasks) == 1:
        task = plan.tasks[0]
        intent = supervisor.WORKER_INTENT[task["worker"]]
        # The remember worker's brief IS the fact to store — the role the
        # classifier's memory_candidate plays on the classifier path.
        memory_candidate = task["brief"] if intent == "REMEMBER" else ""
        route = _route_turn(intent, False, tid)
        return _run_pipeline(intent, memory_candidate, route, user_id, user_input,
                             safe_history, stream, tid, approval_handler)

    with Span("supervisor_pipeline", trace_id=tid) as span:
        result = supervisor.run_multi(user_id, user_input, plan.tasks, trace_id=tid,
                                      approval_handler=approval_handler)
        span.payload = {"workers": workers, "reply_length": len(result)}
    log_event("trace_end", {"intent": "SUPERVISOR", "workers": workers}, trace_id=tid)
    return _scan_output(result, tid)


def _run_pipeline(intent: str, memory_candidate, route, user_id: str, user_input: str,
                  safe_history: list, stream: bool, tid: str, approval_handler):
    """Run the pipeline for ``intent``. Shared by the classifier path and a
    one-task supervisor plan, so both behave identically."""
    # -------------------------------
    # REMEMBER
    # -------------------------------
    if intent == "REMEMBER":
        if memory_candidate:
            if isinstance(memory_candidate, dict):
                parts = []
                for key, value in memory_candidate.items():
                    if isinstance(value, list):
                        value = ", ".join(value)
                    parts.append(f"{key}: {value}")
                memory_candidate = ". ".join(parts)
            store_memory(user_id, memory_candidate)
        log_event("trace_end", {"intent": intent}, trace_id=tid)
        return "Got it 👍 I'll remember that."

    # Issue #100: any other label can still carry a fact (see the helper).
    # ACT and REACT can also store a fact themselves, so they are told.
    fact = _fact_for_mixed_message(intent, memory_candidate, user_input, tid)
    fact_saved = _save_fact_from_mixed_message(intent, fact, user_id, tid)

    # -------------------------------
    # ACT (Single tool execution)
    # -------------------------------
    if intent == "ACT":
        with Span("act_tool_pipeline", trace_id=tid) as span:
            tool_output = run_llm_with_tools(user_id, user_input, trace_id=tid,
                                             approval_handler=approval_handler,
                                             model=route.model, history=safe_history,
                                             fact_saved=fact_saved)
            try:
                tool_output = json.loads(tool_output)
            except json.JSONDecodeError:
                span.payload = {"error": "invalid_json"}
                log_event("trace_end", {"intent": intent, "error": True}, trace_id=tid)
                return "Agent error: invalid tool response."

            reply = reply_text(tool_output.get("reply"), source="act", trace_id=tid)
            store = tool_output.get("store_memory", False)
            memory_text = tool_output.get("memory_text", "")
            span.payload = {"reply_length": len(reply)}

        if store and memory_text:
            if fact_saved:
                _log_act_save_skipped(memory_text, tid)
            else:
                store_memory(user_id, memory_text)

        log_event("trace_end", {"intent": intent}, trace_id=tid)
        return _scan_output(reply, tid)

    # -------------------------------
    # REACT (Multi-step reasoning + tools)
    # -------------------------------
    if intent == "REACT":
        with Span("react_pipeline", trace_id=tid) as span:
            # Issue #7: REACT was the only pipeline run_agent didn't hand the
            # trace ID to, so its token/step/audit logs were orphaned from the
            # turn and per-trace cost reports undercounted REACT turns.
            result = run_react_agent(user_id, user_input,
                                     approval_handler=approval_handler,
                                     trace_id=tid, model=route.model,
                                     history=safe_history, fact_saved=fact_saved)
            span.payload = {"reply_length": len(result)}
        log_event("trace_end", {"intent": intent}, trace_id=tid)
        return _scan_output(result, tid)

    # -------------------------------
    # DOCS_QA (RAG — answer from ingested documents)
    # -------------------------------
    if intent == "DOCS_QA":
        log_event("pipeline_start", {"pipeline": "docs_qa"}, trace_id=tid)
        result = answer_from_docs(user_input, history=safe_history, stream=stream,
                                  trace_id=tid, model=route.model)
        # Output guardrail on both shapes: a string is scanned whole, a streamed
        # Iterator chunk by chunk before each chunk is shown (issue #24).
        return _scan_reply(result, tid)

    # -------------------------------
    # ANSWER / MEMORY-AWARE
    # -------------------------------
    if intent in ("ANSWER", "RESPOND_WITH_MEMORY"):
        log_event("pipeline_start", {"pipeline": "answer_with_memory"}, trace_id=tid)
        result = answer_with_memory(user_id, user_input, history=safe_history, stream=stream,
                                    trace_id=tid, model=route.model)
        return _scan_reply(result, tid)

    # -------------------------------
    # IGNORE
    # -------------------------------
    log_event("trace_end", {"intent": intent}, trace_id=tid)
    return "Okay 🙂"


# Which pipeline module reads a paused turn back, keyed by the thread ID's
# pipeline prefix (``react-…`` / ``act-…`` / ``sup-…``).
_PENDING_READERS = {"react": pending_react_approval, "act": pending_tool_approval,
                    "sup": supervisor.pending_supervisor_approval}


def pending_approval(thread_id: str) -> hitl_graph.PendingApproval:
    """The paused turn ``thread_id``: the request the human is asked about,
    plus the user and trace IDs (Step 21.1). The front-end calls this to
    render the approval card from the ID alone. Raises ValueError for an
    unknown ID or a turn that is no longer pending (resumed, finished,
    discarded)."""
    pipeline = hitl_graph.pipeline_of(thread_id)
    reader = _PENDING_READERS.get(pipeline)
    if reader is None:
        raise ValueError(f"Unknown pipeline in thread ID: {thread_id!r}")
    return reader(thread_id)


def discard_approval(thread_id: str, reason: str = "abandoned") -> None:
    """Drop a paused turn the user abandoned (e.g. "Clear chat" while a card
    is pending), so it does not stay saved until it expires."""
    hitl_graph.discard(thread_id, reason)


def pending_approvals(user_id: str) -> list:
    """Every turn of ``user_id`` that is paused at an approval, newest first
    (Step 31). The front-end keeps a paused turn's ID only in its own session,
    so after a restart this is how it finds the card again. An expired
    approval is deleted while listing and left out."""
    found = []
    for thread_id in hitl_graph.thread_ids():
        if not hitl_graph.is_paused(thread_id):
            continue
        try:
            pending = pending_approval(thread_id)
        except ValueError:  # expired (deleted and logged), or an unknown pipeline
            continue
        if pending.user_id == user_id:
            found.append(pending)
    found.sort(key=lambda p: p.paused_at.timestamp() if p.paused_at else 0.0, reverse=True)
    log_event("pending_approvals_listed", {"count": len(found)})
    return found


def sweep_stale_runs() -> dict:
    """Startup clean-up of saved turns (Step 31): keep paused ones, delete
    expired approvals and turns a crash stopped mid-node. Call once per
    process, before any turn runs. See ``hitl_graph.sweep``."""
    return hitl_graph.sweep()


def resume_agent(thread_id: str, decision, approval_handler=None,
                 interrupt_id: str = None) -> str:
    """Resume a turn that was interrupted for human approval (Step 17f).

    ``thread_id`` is ``ApprovalRequired.thread_id`` from run_agent (Step
    21.1) — a plain string naming the pipeline; the turn's state lives in the
    checkpointer, so the user and trace IDs are read back from it.
    ``decision`` is the human's choice for ``interrupt.request``: False (deny),
    True (allow once), or ``approval.APPROVE_TURN`` (allow + grant the same
    tool for the rest of this turn — issue #6; the gateway records the grant
    and the pipeline checkpoints it). The decision settles ONLY that stored
    call; any new gated call the resumed turn makes goes back through
    ``approval_handler`` and can pause again — each pause gets its own
    decision. Resuming an approval that is no longer pending raises
    ValueError.

    ``interrupt_id`` (optional, Step 31) is ``PendingApproval.interrupt_id`` of
    the card the human answered. When given, a decision for an older card is
    refused instead of being applied to whatever pause is waiting now.

    No intent re-classification happens here — the original classification is
    part of the paused turn. That (plus not re-running earlier steps) is why
    resume is both cheaper and more correct than replaying the turn: a replay
    would ask the non-deterministic LLM to regenerate the approved call and
    hope it matches.
    """
    if not isinstance(thread_id, str):
        # The pre-21.1 signature took the ApprovalRequired object itself.
        raise TypeError("resume_agent takes the thread ID (ApprovalRequired.thread_id), "
                        f"not {type(thread_id).__name__}")
    pending = pending_approval(thread_id)  # ValueError if no longer pending
    if interrupt_id is not None and interrupt_id != pending.interrupt_id:
        # The card the human answered is not the pause waiting now: another
        # tab resumed it and the turn paused again on a NEW call. Applying this
        # decision to that new call would approve something nobody looked at.
        log_event(f"{pending.pipeline}_resume_rejected",
                  {"thread_id": thread_id, "reason": "stale card"},
                  trace_id=pending.trace_id)
        raise hitl_graph.ApprovalNotPending(
            "This approval is no longer pending and cannot be resumed.")
    # Step 31: hold the claim for the whole resume, so a second resume of
    # the same approval (two tabs, one card) is refused and cannot run the
    # tool again. Released when the resume ends, success or failure.
    with hitl_graph.claimed(pending):
        return _resume_pipeline(pending, thread_id, decision, approval_handler)


def _resume_pipeline(pending, thread_id: str, decision, approval_handler) -> str:
    """resume_agent's dispatch to the paused turn's pipeline (claim held)."""
    tid = pending.trace_id
    log_event("resume_start", {
        "pipeline": pending.pipeline,
        "tool": pending.request.tool,
        "decision": decision_label(decision),
    }, trace_id=tid)

    if pending.pipeline == "react":
        with Span("react_pipeline_resume", trace_id=tid) as span:
            result = resume_react_loop(thread_id, decision,
                                       approval_handler=approval_handler)
            span.payload = {"reply_length": len(result)}
        log_event("trace_end", {"intent": "REACT", "resumed": True}, trace_id=tid)
        return _scan_output(result, tid)

    if pending.pipeline == "act":
        # Same post-processing contract as run_agent's ACT branch: the loop
        # returns a JSON string with reply / store_memory / memory_text.
        with Span("act_tool_pipeline_resume", trace_id=tid) as span:
            tool_output = resume_tool_loop(thread_id, decision,
                                           approval_handler=approval_handler)
            try:
                parsed = json.loads(tool_output)
            except json.JSONDecodeError:
                span.payload = {"error": "invalid_json"}
                log_event("trace_end", {"intent": "ACT", "resumed": True, "error": True},
                          trace_id=tid)
                return "Agent error: invalid tool response."
            reply = reply_text(parsed.get("reply"), source="act_resume", trace_id=tid)
            span.payload = {"reply_length": len(reply)}
        if parsed.get("store_memory") and parsed.get("memory_text"):
            # Issue #100: the fact of this turn may have been stored before the
            # pause. .get: a turn paused before that change has no such key.
            if pending.values.get("fact_saved"):
                _log_act_save_skipped(parsed["memory_text"], tid)
            else:
                store_memory(pending.user_id, parsed["memory_text"])
        log_event("trace_end", {"intent": "ACT", "resumed": True}, trace_id=tid)
        return _scan_output(reply, tid)

    if pending.pipeline == supervisor.PIPELINE:
        with Span("supervisor_pipeline_resume", trace_id=tid) as span:
            result = supervisor.resume(thread_id, decision,
                                       approval_handler=approval_handler)
            span.payload = {"reply_length": len(result)}
        log_event("trace_end", {"intent": "SUPERVISOR", "resumed": True}, trace_id=tid)
        return _scan_output(result, tid)

    raise ValueError(f"Unknown pipeline in thread ID: {thread_id!r}")


# -------------------------------
# Intent Classification (Phase 3.2)
# -------------------------------

def classify_intent(user_input: str, trace_id: str = None, history: list = None) -> dict:
    # ``history`` (issue #100) is optional: with none, or with no earlier user
    # message in it, the prompt has no follow-up block. Only the user's own
    # earlier messages are used — see prompts.classifier_earlier_block.
    earlier_block = classifier_earlier_block(history)
    if earlier_block:
        # Counts only: the messages are user text (AGENT_LOG_USER_TEXT).
        log_event("intent_follow_up_context",
                  {"earlier_user_messages": len(earlier_user_messages(history)),
                   "block_chars": len(earlier_block)}, trace_id=trace_id)
    # Prompt no longer needs "return ONLY valid JSON" instructions —
    # response_format={"type": "json_object"} enforces that at the API level.
    # The prompt still describes the expected keys and value constraints because
    # structured output guarantees valid JSON but NOT the right shape or values.
    # The available tools are injected dynamically from the tool registry so
    # adding/removing a tool updates the classifier with no prompt edit needed.
    available_tools = tool_catalog_for_classifier()
    prompt = f"""
You are an intent classifier for an AI agent.

Classify the user's intent into ONE of the following:
- REMEMBER → stable personal preference or fact
- ACT → user wants live, current, real-time, or external information (or a deterministic
  action) that one of the registered tools below can provide. Route here whenever the
  honest answer would be "the model can't know that without an external lookup".
  Available tools:
{available_tools}
  The intent is always the label ACT, never the name of a tool.
  ACT examples (the tool that would answer is in brackets):
  - "what's the weather in Tokyo" → ACT (get_weather: live data, model doesn't know)
  - "latest news about OpenAI" → ACT (get_top_news: current events)
  - "who is Ada Lovelace" → ACT (search_wikipedia: factual entity lookup)
- REACT → complex tasks requiring reasoning, planning, decomposition, or multiple steps
  Examples: planning a trip, scheduling tasks, comparing options, multi-step problem solving
- ANSWER → informational response answerable from the model's own knowledge
  (history, definitions, explanations). Do NOT use ANSWER if the query needs
  current/real-time data — use ACT instead.
- IGNORE → ONLY a greeting, thanks, goodbye or small talk that asks nothing and
  states no lasting fact ("hi", "thanks", "ok cool"). A message that asks a
  question is NEVER IGNORE.
- RESPOND_WITH_MEMORY → the user ASKS about themselves: their own facts,
  preferences, history, or what you know or remember about them. Use it even
  when you cannot tell whether anything was stored — the answer may then be
  that you do not know. A question is never REMEMBER.
  A question about the user's OWN things, places or routines ("Where do I …",
  "When do I usually …") asks what you remember about them. Label it
  RESPOND_WITH_MEMORY even when it could also be read as a request for advice
  or for a lookup.
  Only a QUESTION gets this label. A message that TELLS you a fact about the
  user or the people in their life ("My neighbour is called Sam.") is REMEMBER.
  RESPOND_WITH_MEMORY examples:
  - "What is my name?"
  - "Which team do I support?"
  - "Do I have any pets?"
  - "do you remember where I went to school?"
  - "Where do I leave my umbrella?"
  - "What time do I usually get up?"
- DOCS_QA → user wants an answer from uploaded/ingested documents (e.g. "what does the document say about X", "according to the docs", "search my files for")

Rules for memory:
- Save ONLY long-term stable facts (likes, dislikes, preferences, traits)
- Do NOT save temporary interests or one-time actions
- A statement that CHANGES or REPLACES an earlier fact is also REMEMBER, even
  when it starts with words such as "actually", "now", "again" or "no longer"
- memory_candidate MUST be a plain text STRING, not a JSON object
- Combine multiple facts into a single sentence if needed

Examples to SAVE (as plain text strings):
- "I like dogs"
- "I prefer Indian food"
- "I work as a backend engineer"
- "I live in MN, USA. I am a caucasian male. I like playing soccer and playing in a band."
- "I switched from Android to an iPhone."
- "We had a baby last month, so I am a parent now."

Examples NOT to save:
- I watched a movie yesterday
- I am tired today
- I want pizza right now

{earlier_block}User input:
"{user_input}"

Respond with a JSON object with exactly these keys:
{CLASSIFIER_STANDALONE_KEY if earlier_block else ""}  "intent"           — one of the intent labels above
  "memory_candidate" — plain text string, or empty string if nothing to save
  "reason"           — one sentence explaining the classification
"""

    try:
        response = _get_client().chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            # Constrained decoding: the API enforces valid JSON at the token level.
            # json.loads will never throw a JSONDecodeError on this response.
            # Key/value validation still happens below — response_format only
            # guarantees structure, not the correct keys or intent values.
            response_format={"type": "json_object"},
        )
        log_token_usage(response, "intent_classification", trace_id=trace_id)
        raw = response.choices[0].message.content
        if not raw or not raw.strip():
            return _default_intent(user_input)
    except Exception:
        return _default_intent(user_input)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return _default_intent(user_input)

    intent = data.get("intent")
    if not isinstance(intent, str):
        return _default_intent(user_input)
    if intent not in VALID_INTENTS and intent in classifier_tool_names():
        # Issue #119: the model sometimes answers with the tool it would use
        # ("search_wikipedia") in place of the label. A registered tool name can
        # only mean ACT, so read it as ACT and do not fall back to ANSWER. The
        # tool name comes from our own catalog — it is not user text.
        log_event("intent_tool_name_as_label", {"tool": intent}, trace_id=trace_id)
        intent = "ACT"
    if intent not in VALID_INTENTS:
        return _default_intent(user_input)
    memory_candidate = data.get("memory_candidate", "")
    if not isinstance(memory_candidate, str):
        memory_candidate = ""
    reason = data.get("reason", "")
    if not isinstance(reason, str):
        reason = ""
    if (intent == "RESPOND_WITH_MEMORY" and memory_candidate.strip()
            and "?" not in user_input):
        # The two memory labels get mixed up: for a plain statement such as
        # "My neighbour is called Sam." the model sometimes picks
        # RESPOND_WITH_MEMORY and still fills memory_candidate — it knows there
        # is a fact to save. REMEMBER gives such a message the short "I'll
        # remember that" reply. A message with a "?" anywhere is left alone: it
        # asks something, so it must reach a pipeline that answers ("Can you
        # give an example? I am a beginner."); its fact is stored by
        # run_agent all the same (_save_fact_from_mixed_message).
        # Lengths only: the candidate is user text.
        log_event("intent_fact_read_as_remember",
                  {"memory_candidate_chars": len(memory_candidate)}, trace_id=trace_id)
        intent = "REMEMBER"
    # low_confidence=False: this is a clean, validated classification. The routing
    # layer (Step 28) reads this flag; a confident intent routes by difficulty.
    return {"intent": intent, "memory_candidate": memory_candidate, "reason": reason,
            "low_confidence": False}


def _default_intent(user_input: str) -> dict:
    """Safe fallback when intent classification fails or returns invalid data.

    low_confidence=True (Step 28): we did NOT actually understand this turn — the
    classifier errored, returned empty, or gave an invalid intent, and we are
    guessing ANSWER. The router treats this as a signal to escalate to the frontier
    model rather than risk a wrong answer on the cheap one (uncertainty → route up).
    """
    return {"intent": "ANSWER", "memory_candidate": "", "reason": "Classification failed or invalid response.",
            "low_confidence": True}


# -------------------------------
# CLI
# -------------------------------

if __name__ == "__main__":
    print("🤖 AI Agent (type 'exit' to quit)\n")
    user_id = input("Enter user id: ").strip()
    session_id = "default"
    history: list[dict] = []

    while True:
        user_input = input(f"{user_id}> ")
        if user_input.lower() == "exit":
            break

        try:
            log_event("user_input", user_text_fields("text", user_input))
            result = run_agent(user_id, session_id, user_input, history=history, stream=True)

            if isinstance(result, str):
                log_event("final_answer", {**user_text_fields("text", result), "streamed": False})
                print("Agent:", result)
            else:
                print("Agent: ", end="", flush=True)
                full_text = ""
                for token in result:
                    print(token, end="", flush=True)
                    full_text += token
                print()
                result = full_text
                log_event("final_answer", {**user_text_fields("text", result), "streamed": True})

            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": result})
        except Exception as e:
            print("Error:", e)
