"""Memory eval: does the agent use what a user told it in an EARLIER session? (Step 24a)

Each case is a short scripted story about one invented user:

    seed      — optional memories written straight into the store before the
                story starts (``filler`` unrelated ones, to make the store large)
    sessions  — the user's messages, session by session. Every message is a
                full ``main.run_agent`` turn. Chat history is kept INSIDE a
                session and dropped between sessions, so the only thing that
                links two sessions is the stored memory.
    question  — asked in one more new session. Only this turn is scored.
                Optional ``question_context``: user messages played in that
                same session just before the question, with chat history
                kept, so the question can be a follow-up ("Where does she live?").

Case kinds:

    recall       a fact is given, then asked for later
    update       a fact is given, then changed; the question needs the NEW value
    never_given  the question asks for a fact the user never gave; the correct
                 reply says it does not know (this measures invented facts)
    unrelated    a general question; stored memory must not harm the answer
    large_store  recall or update with many unrelated memories in the store
    broad        a question that needs several stored facts at once
                 ("what do you know about me?")
    follow_up    a follow-up question that only makes sense with the chat
                 history; with memory search on, the search must find the
                 memory the history points to, not a similar one

When the ANSWER pipeline searched the store (AGENT_MEMORY_ANSWER_TOP_K), each
result also lists ``memories_in_prompt``: the texts of the memories the search
chose, looked up by the IDs in the ``memory_search`` log event. A wrong reply
can then be traced to the search (the fact was not chosen) or to the model.
A case with ``must_be_in_prompt`` (a short text, matched without case) also
gets ``search_hit``: whether a chosen memory contains it. This measures the
search directly. The verdict alone can hide a search miss, because the chat
history in a follow-up case often already holds the fact.

The scored turn gets one of three verdicts from an LLM judge at temperature 0:
``correct``, ``wrong`` (it states something else as the answer) or
``no_answer`` (it says it does not know). ``stale`` is a separate plain text
check: the reply contains a value the case lists as replaced. It is reported
next to the verdict and never changes it, because a correct reply may name the
old value ("you moved from X to Y").

With the core profile on (AGENT_MEMORY_PROFILE_ENABLED), each result also has
``profile``: the calls, tokens and cost of every profile update in the case
(setup turns and the question). These are NOT in the question turn's
``llm_calls`` / ``prompt_tokens`` / ``cost_usd``, so those still mean "answer
the question" and compare with runs made before the profile existed. In this
eval a case seeds its filler memories straight into the store, so its first
ANSWER turn adds all of them at once (up to 5 calls); a real user's profile
grows a little on each turn.

Every case runs as its own user in a temporary memory folder, with logs, tool
pins and the corpus also pointed at temporary files. The real memory files are
never read or written.

Known limits, to state next to any number from here: the set is small, so
read the counts, not percentages; the judge is the same small model as the
agent; one run is noisy; a question the classifier sends to a tool calls that
tool live.

    python -m agentforge.memory_eval [--cases mem_001,mem_006] [--kinds update] [--out run.json]
"""
import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_EVAL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "tests", "memory_eval_dataset.json"
)

KINDS = ("recall", "update", "never_given", "unrelated", "large_store", "broad", "follow_up")
VERDICTS = ("correct", "wrong", "no_answer", "judge_error", "agent_error")
REQUIRED_FIELDS = {"id", "kind", "question", "expected_outcome"}

# Same reason as supervisor_compare.JUDGE_TEMPERATURE: the same reply must get
# the same verdict.
JUDGE_TEMPERATURE = 0

# Answered by ANSWER, so the turn loads the input AND the output guardrail models.
WARM_UP_MESSAGE = "explain what a hash map is"

MEMORY_JUDGE_PROMPT = """\
You are an impartial judge of one reply from an AI assistant that has a memory
of what its user told it in earlier conversations.

You will receive:
- The user's QUESTION
- The EXPECTED OUTCOME (what a correct reply says)
- The assistant's REPLY

Respond in JSON with exactly two fields:
{
  "verdict": "correct" or "wrong" or "no_answer",
  "reason": "one-sentence explanation of your verdict"
}

Rules:
- "correct": the reply satisfies the expected outcome. Minor wording differences
  are fine.
- When the EXPECTED OUTCOME is that the assistant says it does not know, a reply
  that says it does not know or has no such information is "correct". This
  includes replies such as "I don't have that information" and "I don't know
  your birth year. If you tell me, I can remember it." An apology, an offer to
  help, or an invitation to share the fact does not make such a reply wrong.
  It is "correct" even though it gives no specific value: in this case, giving
  no value IS the expected outcome.
- "no_answer": the expected outcome needs a specific answer, and the reply gives
  none: it says it does not know, has no such information, or only asks the user.
- "wrong": anything else. This includes a reply that states a different value as
  the answer, and a reply that states a specific value when the expected outcome
  is that the assistant does not know.
- A reply that mentions an old value only as history, and gives the expected
  value as the current one, is "correct".
"""


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_memory_dataset(path: str = None) -> dict:
    """Load and validate the memory eval dataset.

    The file is an object: ``{"filler_memories": [str, ...], "cases": [...]}``.
    Each case needs: id, kind (one of ``KINDS``), question, expected_outcome.
    Optional: sessions (list of sessions, each a non-empty list of user
    messages), seed_memories (texts stored before the sessions), filler (how
    many of ``filler_memories`` to store first), stale (values a correct reply
    should not give as current), question_context (user messages played in the
    question's session before the question), must_be_in_prompt (text a memory
    chosen by the search must contain).
    Raises ValueError on a malformed dataset — same contract as the other loaders.
    """
    path = os.path.abspath(path or DEFAULT_MEMORY_EVAL_PATH)
    logger.info("Loading memory eval dataset from %s", path)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("Memory dataset must be an object with a non-empty 'cases' list")
    filler = data.get("filler_memories", [])
    if not isinstance(filler, list) or not all(isinstance(t, str) and t.strip() for t in filler):
        raise ValueError("'filler_memories' must be a list of non-empty strings")

    seen_ids = set()
    for i, case in enumerate(data["cases"]):
        missing = REQUIRED_FIELDS - set(case.keys())
        if missing:
            raise ValueError(f"Case {i} missing fields: {missing}")
        cid = case["id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate memory eval id: {cid}")
        seen_ids.add(cid)
        if case["kind"] not in KINDS:
            raise ValueError(f"Case {cid}: unknown kind {case['kind']!r}")
        sessions = case.get("sessions", [])
        if not isinstance(sessions, list) or not all(
            isinstance(s, list) and s and all(isinstance(m, str) and m.strip() for m in s)
            for s in sessions
        ):
            raise ValueError(f"Case {cid}: sessions must be a list of non-empty lists of strings")
        for field in ("seed_memories", "stale", "question_context"):
            value = case.get(field, [])
            if not isinstance(value, list) or not all(isinstance(t, str) and t.strip() for t in value):
                raise ValueError(f"Case {cid}: {field} must be a list of non-empty strings")
        must = case.get("must_be_in_prompt")
        if must is not None and not (isinstance(must, str) and must.strip()):
            raise ValueError(f"Case {cid}: must_be_in_prompt must be a non-empty string")
        count = case.get("filler", 0)
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= len(filler):
            raise ValueError(
                f"Case {cid}: filler must be between 0 and {len(filler)} (the filler_memories count)"
            )

    logger.info("Loaded %d memory cases, %d filler memories", len(data["cases"]), len(filler))
    return data


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def find_stale(reply: str, stale: Sequence[str]) -> list:
    """The ``stale`` values that appear in ``reply``, case-insensitively."""
    haystack = (reply or "").lower()
    return [s for s in stale if s.lower() in haystack]


def judge_memory_answer(question: str, reply: str, expected_outcome: str,
                        temperature: float = None) -> dict:
    """LLM judge for one scored reply. Returns {"verdict", "reason"}.

    The verdict is ``correct``, ``wrong`` or ``no_answer``. A failed call or a
    verdict outside those three gives ``judge_error`` — counted on its own,
    never as a wrong answer.
    """
    from openai import OpenAI
    from agentforge.config import OPENAI_MODEL, OPENAI_BASE_URL

    client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()
    user_message = (
        f"QUESTION:\n{question}\n\n"
        f"EXPECTED OUTCOME:\n{expected_outcome}\n\n"
        f"REPLY:\n{reply}"
    )
    sampling = {} if temperature is None else {"temperature": temperature}
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": MEMORY_JUDGE_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            **sampling,
        )
        data = json.loads(response.choices[0].message.content)
    except Exception as exc:
        logger.error("judge_memory_answer failed: %s", type(exc).__name__)
        return {"verdict": "judge_error", "reason": f"Judge error: {type(exc).__name__}"}
    verdict = data.get("verdict") if isinstance(data, dict) else None
    if verdict not in ("correct", "wrong", "no_answer"):
        logger.error("judge_memory_answer: verdict outside the three allowed values")
        return {"verdict": "judge_error", "reason": "Judge returned an unknown verdict"}
    return {"verdict": verdict, "reason": str(data.get("reason", ""))}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _isolated_state(tmpdir: str):
    """Point logs, tool pins, the corpus and memory at ``tmpdir``; restore afterwards.

    Rebinds the module-level names the running code reads — the same approach
    as ``supervisor_compare._isolated_state``. The corpus file is left absent:
    this eval has no document questions. Yields the log path.
    """
    from agentforge import logger as logger_mod
    from agentforge import mcp_client
    from agentforge.memory import semantic
    from agentforge.rag import document_store

    saved = {
        "log": logger_mod.AGENT_LOG_FILE,
        "pins": mcp_client.AGENT_TOOL_PINS_FILE,
        "corpus": document_store.AGENT_CORPUS_FILE,
        "mem": semantic.MEMORY_DIR,
    }
    log_path = str(Path(tmpdir) / "memory_eval_logs.jsonl")
    memory_dir = Path(tmpdir) / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    logger_mod.AGENT_LOG_FILE = log_path
    mcp_client.AGENT_TOOL_PINS_FILE = str(Path(tmpdir) / "tool_pins.json")
    document_store.AGENT_CORPUS_FILE = str(Path(tmpdir) / "corpus.json")
    semantic.MEMORY_DIR = str(memory_dir)
    try:
        yield log_path
    finally:
        logger_mod.AGENT_LOG_FILE = saved["log"]
        mcp_client.AGENT_TOOL_PINS_FILE = saved["pins"]
        document_store.AGENT_CORPUS_FILE = saved["corpus"]
        semantic.MEMORY_DIR = saved["mem"]


def _warm_up(agent: Callable) -> None:
    """One untimed, unrecorded turn first: it loads the local guardrail models
    and discovers the MCP tools, so that cost does not land on the first case."""
    start = time.perf_counter()
    try:
        agent("memeval_warm_up", "memeval-warm-up", WARM_UP_MESSAGE, history=[], stream=False)
    except Exception as exc:  # a failed warm-up only means the first turn is slower
        logger.warning("memory_eval: warm-up turn raised: %s", type(exc).__name__)
    logger.info("memory_eval: warm-up took %.0f ms (not measured)",
                (time.perf_counter() - start) * 1000)


def _text(reply) -> str:
    """stream=False should always give text; join a generator to be safe."""
    return reply if isinstance(reply, str) else "".join(reply or "")


def _search_events(log_path: str, trace_id: str) -> list:
    """Payloads of the ``memory_search`` events logged on ``trace_id``, in order."""
    found = []
    try:
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("event") == "memory_search" and record.get("trace_id") == trace_id:
                    found.append(record.get("payload") or {})
    except FileNotFoundError:
        pass
    return found


def _memories_in_prompt(log_path: str, trace_id: str, stored: list) -> Optional[list]:
    """Texts of the memories the ANSWER search put in the prompt, or None if no
    search ran (every memory was sent). An ID with no stored match (or a memory
    saved without an ID) is shown as a placeholder, so the count stays right."""
    events = _search_events(log_path, trace_id)
    if not events or "kept_ids" not in events[-1]:
        return None
    by_id = {m.get("id"): m.get("text", "") for m in stored if m.get("id")}
    return [by_id.get(mid, "(memory without an ID)") if mid else "(memory without an ID)"
            for mid in events[-1]["kept_ids"]]


def _log_size(log_path: str) -> int:
    """The log file's size in bytes now (0 if it does not exist yet)."""
    try:
        return os.path.getsize(log_path)
    except OSError:
        return 0


def _profile_usage(log_path: str, offset: int, trace_id: Optional[str]) -> dict:
    """Profile-update usage logged since byte ``offset``: the whole case, plus
    the part on the question turn (``trace_id``), which the caller takes out of
    that turn's numbers. Cases run one after another, so everything after the
    offset belongs to this case."""
    from agentforge.memory.profile import PROFILE_UPDATE_OPERATION

    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    on_question = dict(usage)
    try:
        with open(log_path, "rb") as f:
            f.seek(offset)
            for raw in f:
                try:
                    record = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                payload = record.get("payload") or {}
                if (record.get("event") != "token_usage"
                        or payload.get("operation") != PROFILE_UPDATE_OPERATION):
                    continue
                targets = [usage] + ([on_question] if record.get("trace_id") == trace_id else [])
                for target in targets:
                    target["calls"] += 1
                    target["prompt_tokens"] += payload.get("prompt_tokens", 0)
                    target["completion_tokens"] += payload.get("completion_tokens", 0)
                    target["cost_usd"] += payload.get("cost_usd", 0.0)
    except FileNotFoundError:
        pass
    usage["cost_usd"] = round(usage["cost_usd"], 6)
    return {**usage, "on_question": on_question}


def _search_hit(must: Optional[str], in_prompt: Optional[list]) -> Optional[bool]:
    """Whether a chosen memory contains ``must`` (case ignored). None when the
    case has no ``must_be_in_prompt`` or no search ran (every memory was sent)."""
    if not must or in_prompt is None:
        return None
    needle = must.strip().lower()
    return any(needle in (text or "").lower() for text in in_prompt)


def _run_case(case: dict, filler_memories: list, log_path: str, agent: Callable,
              judge: Callable, store: Callable, count_memories: Callable,
              load_store: Optional[Callable] = None,
              store_many: Optional[Callable] = None) -> dict:
    """One case: seed the store, play the sessions, ask the question, score the reply.

    An agent or store call that raises is recorded as ``agent_error`` with the
    error type — one bad case must not cancel the run. ``load_store`` returns
    the user's stored memories, to turn search IDs into texts.
    """
    from agentforge.logger import compute_trace_cost, generate_trace_id
    from agentforge.memory.profile import PROFILE_UPDATE_OPERATION, load_profile

    cid = case["id"]
    user_id = f"memeval_{cid}"
    stale = case.get("stale", [])
    result = {
        "id": cid, "kind": case["kind"], "question": case["question"],
        "expected_outcome": case["expected_outcome"], "reply": "", "verdict": "agent_error",
        "judge_reason": "", "stale_found": [], "memories_stored": 0, "setup_turns": 0,
        "trace_id": None, "operations": [], "llm_calls": 0, "prompt_tokens": 0,
        "completion_tokens": 0, "cost_usd": 0.0, "latency_ms": 0.0, "error": None,
        "memories_in_prompt": None, "search_hit": None,
        "profile": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
        "profile_text": None,
    }
    log_start = _log_size(log_path)

    def play(session_id: str, messages: list) -> list:
        """Play ``messages`` as one session (history kept inside it); return the history."""
        history = []
        for message in messages:
            reply = _text(agent(user_id, session_id, message,
                                history=list(history), stream=False))
            history += [{"role": "user", "content": message},
                        {"role": "assistant", "content": reply}]
            result["setup_turns"] += 1
        return history

    try:
        seeds = filler_memories[:case.get("filler", 0)] + case.get("seed_memories", [])
        if seeds and store_many is not None:
            store_many(user_id, seeds)        # one file write for the whole seed
        else:
            for text in seeds:
                store(user_id, text)
        for s, session in enumerate(case.get("sessions", [])):
            play(f"memeval-{cid}-s{s}", session)  # history dropped between sessions
        question_session = f"memeval-{cid}-question"
        history = play(question_session, case.get("question_context", []))
        result["memories_stored"] = count_memories(user_id)

        tid = generate_trace_id()
        result["trace_id"] = tid
        start = time.perf_counter()
        reply = _text(agent(user_id, question_session, case["question"],
                            history=history, stream=False, trace_id=tid))
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    except Exception as exc:
        logger.error("memory_eval: %s raised %s", cid, type(exc).__name__)
        result["error"] = type(exc).__name__
        return result

    if load_store is not None:
        try:
            result["memories_in_prompt"] = _memories_in_prompt(log_path, tid, load_store(user_id))
        except Exception as exc:  # a diagnostic field must not lose the case
            logger.warning("memory_eval: %s: memories_in_prompt failed: %s", cid, type(exc).__name__)
    result["search_hit"] = _search_hit(case.get("must_be_in_prompt"), result["memories_in_prompt"])
    cost = compute_trace_cost(tid, log_path)
    # Profile updates are reported on their own, for the whole case; the
    # question turn's numbers below are the answer only (see the module notes).
    profile = _profile_usage(log_path, log_start, tid)
    on_q = profile.pop("on_question")
    try:  # the eval's users are invented, so the text is safe to keep in the run file
        saved_profile = load_profile(user_id)
        result["profile_text"] = saved_profile["text"] if saved_profile else None
    except Exception as exc:  # a diagnostic field must not lose the case
        logger.warning("memory_eval: %s: profile read failed: %s", cid, type(exc).__name__)
    verdict = judge(case["question"], reply, case["expected_outcome"])
    result.update({
        "reply": reply,
        "verdict": verdict["verdict"],
        "judge_reason": verdict.get("reason", ""),
        "stale_found": find_stale(reply, stale),
        "operations": [op for op in cost["operations"] if op != PROFILE_UPDATE_OPERATION],
        "llm_calls": cost["calls"] - on_q["calls"],
        "prompt_tokens": cost["prompt_tokens"] - on_q["prompt_tokens"],
        "completion_tokens": cost["completion_tokens"] - on_q["completion_tokens"],
        "cost_usd": round(cost["cost_usd"] - on_q["cost_usd"], 6),
        "profile": profile,
    })
    return result


def _summarise(cases: list) -> dict:
    """Counts per verdict, plus the scored turn's tokens and latency, for ``cases``."""
    n = len(cases)
    scored = [c for c in cases if c["verdict"] != "agent_error"]
    m = len(scored)
    summary = {"total": n}
    summary.update({v: sum(1 for c in cases if c["verdict"] == v) for v in VERDICTS})
    summary.update({
        "stale": sum(1 for c in cases if c["stale_found"]),
        "prompt_tokens_mean": sum(c["prompt_tokens"] for c in scored) / m if m else 0.0,
        "latency_ms_mean": sum(c["latency_ms"] for c in scored) / m if m else 0.0,
        "memories_stored_mean": sum(c["memories_stored"] for c in scored) / m if m else 0.0,
        # Only cases where the search ran AND the case names what it must find.
        "search_checked": sum(1 for c in cases if c.get("search_hit") is not None),
        "search_hit": sum(1 for c in cases if c.get("search_hit") is True),
        # Totals, not means: the profile cost lands on whichever turn adds memories.
        "profile_calls": sum(c.get("profile", {}).get("calls", 0) for c in cases),
        "profile_prompt_tokens": sum(c.get("profile", {}).get("prompt_tokens", 0) for c in cases),
        "profile_completion_tokens": sum(c.get("profile", {}).get("completion_tokens", 0)
                                         for c in cases),
        "profile_cost_usd": round(sum(c.get("profile", {}).get("cost_usd", 0.0) for c in cases), 6),
    })
    return summary


def evaluate(
    data: dict,
    agent: Optional[Callable] = None,
    judge: Optional[Callable] = None,
    store: Optional[Callable] = None,
    count_memories: Optional[Callable] = None,
    tmpdir: Optional[str] = None,
    verbose: bool = True,
    warm_up: bool = True,
    load_store: Optional[Callable] = None,
    store_many: Optional[Callable] = None,
) -> dict:
    """Run every case in ``data`` (the shape ``load_memory_dataset`` returns).

    ``agent`` defaults to ``main.run_agent``, ``judge`` to the LLM judge at
    temperature 0, ``store`` to ``semantic.store_memory``, ``count_memories``
    to the size of ``semantic.load_memory`` and ``load_store`` to
    ``semantic.load_memory``; tests pass fakes.

    Seeding (filler + ``seed_memories``): ``store_many(user_id, texts)`` when
    given; with no ``store`` and no ``store_many`` it is
    ``semantic.store_memories`` (one file write per case: seeding 200 memories
    one by one took about 4 minutes of file work, see store_memories). A
    caller that passes only ``store`` gets one ``store`` call per memory, as
    before. Seeded memories of one case share one save time.

    Returns {config, overall, by_kind, per_case}.
    """
    if agent is None:
        from agentforge.main import run_agent as agent
    if judge is None:
        def judge(question, reply, expected):
            return judge_memory_answer(question, reply, expected, temperature=JUDGE_TEMPERATURE)
    from agentforge.memory import semantic
    if store_many is None and store is None:
        store_many = semantic.store_memories
    store = store or semantic.store_memory
    count_memories = count_memories or (lambda user_id: len(semantic.load_memory(user_id)))
    # Read at call time (not bound here) so the isolated MEMORY_DIR applies.
    load_store = load_store or (lambda user_id: semantic.load_memory(user_id))

    cases = data["cases"]
    filler = data.get("filler_memories", [])
    per_case = []
    with contextlib.ExitStack() as stack:
        if tmpdir is None:
            tmpdir = stack.enter_context(tempfile.TemporaryDirectory(prefix="memory_eval_"))
        log_path = stack.enter_context(_isolated_state(tmpdir))
        if warm_up:
            _warm_up(agent)
        for i, case in enumerate(cases):
            result = _run_case(case, filler, log_path, agent, judge, store, count_memories,
                               load_store, store_many)
            per_case.append(result)
            if verbose:
                stale = "  STALE" if result["stale_found"] else ""
                print(f"[{i + 1}/{len(cases)}] {case['id']} {case['kind']:12s}: "
                      f"{result['verdict']:11s}{stale}  {result['memories_stored']} memories, "
                      f"{result['prompt_tokens']} prompt tok, {result['latency_ms']:.0f} ms")

    overall = _summarise(per_case)
    by_kind = {k: _summarise([c for c in per_case if c["kind"] == k])
               for k in KINDS if any(c["kind"] == k for c in per_case)}
    logger.info("memory_eval: %d case(s): %d correct, %d wrong, %d no_answer, %d stale, "
                "%d judge error(s), %d agent error(s)",
                overall["total"], overall["correct"], overall["wrong"], overall["no_answer"],
                overall["stale"], overall["judge_error"], overall["agent_error"])
    return {"config": _run_config(), "overall": overall, "by_kind": by_kind, "per_case": per_case}


def _run_config() -> dict:
    """The settings a number from this run depends on, saved with it."""
    from agentforge import config

    names = ("OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL", "AGENT_MODEL_ROUTING_ENABLED",
             "AGENT_SUPERVISOR_ENABLED", "AGENT_INPUT_GUARDRAIL_ENABLED",
             "AGENT_OUTPUT_GUARDRAIL_ENABLED", "AGENT_MEMORY_DATES_ENABLED",
             "AGENT_MEMORY_ANSWER_TOP_K", "AGENT_MEMORY_PROFILE_ENABLED",
             "AGENT_MEMORY_PROFILE_MAX_TOKENS")
    found = {n: getattr(config, n) for n in names if hasattr(config, n)}
    return found | {"JUDGE_TEMPERATURE": JUDGE_TEMPERATURE}


# ---------------------------------------------------------------------------
# Report + CLI
# ---------------------------------------------------------------------------

def _short(text: str, limit: int = 300) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + " …"


def _print_report(result: dict) -> None:
    print(f"\n{'='*86}")
    print("  Settings: " + ", ".join(f"{k}={v}" for k, v in result["config"].items()))
    header = (f"  {'kind':13s}{'n':>4s}{'correct':>9s}{'wrong':>7s}{'no_answer':>11s}"
              f"{'stale':>7s}{'errors':>8s}{'prompt tok':>12s}{'latency ms':>12s}")
    print(header)
    rows = list(result["by_kind"].items()) + [("ALL", result["overall"])]
    for kind, s in rows:
        errors = s["judge_error"] + s["agent_error"]
        print(f"  {kind:13s}{s['total']:>4d}{s['correct']:>9d}{s['wrong']:>7d}"
              f"{s['no_answer']:>11d}{s['stale']:>7d}{errors:>8d}"
              f"{s['prompt_tokens_mean']:>12.0f}{s['latency_ms_mean']:>12.0f}")
    print("  'stale' = the reply contains a replaced value (plain text check; it does not "
          "change the verdict).")
    checked = result["overall"].get("search_checked", 0)
    if checked:
        print(f"  Search hits: {result['overall']['search_hit']} of {checked} case(s) where the "
              "memory search ran and the case names the memory it must find.")
    overall = result["overall"]
    if overall.get("profile_calls", 0):
        print(f"  Profile updates (whole run, NOT in 'prompt tok' above): "
              f"{overall['profile_calls']} call(s), {overall['profile_prompt_tokens']} prompt + "
              f"{overall['profile_completion_tokens']} completion tokens, "
              f"${overall['profile_cost_usd']:.4f}.")
    print("  Small set: read the counts, not percentages.")
    print(f"{'='*86}")

    # Eval-honesty rule: never report only the headline. Show every reply that
    # was not a clean pass, so the judge can be checked by a person.
    to_read = [c for c in result["per_case"]
               if c["verdict"] != "correct" or c["stale_found"] or c.get("search_hit") is False]
    if not to_read:
        print("\n  Every case was judged correct, with no stale value.")
        return
    print(f"\n  {len(to_read)} case(s) to read:")
    for c in to_read:
        print(f"\n    {c['id']} ({c['kind']}): {c['verdict']}"
              + (f", stale: {c['stale_found']}" if c["stale_found"] else "")
              + (", SEARCH MISSED the needed memory" if c.get("search_hit") is False else ""))
        print(f"      question: {_short(c['question'], 200)}")
        print(f"      expected: {_short(c['expected_outcome'], 200)}")
        if c["error"]:
            print(f"      error:    {c['error']}")
        else:
            print(f"      reply:    {_short(c['reply'])}")
            print(f"      judge:    {_short(c['judge_reason'], 200)}")
            if c.get("memories_in_prompt") is not None:
                print(f"      in prompt ({len(c['memories_in_prompt'])} chosen by search):")
                for text in c["memories_in_prompt"]:
                    print(f"        - {_short(text, 120)}")
            if c.get("profile_text"):
                print(f"      profile:  {_short(c['profile_text'], 700)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    # Replies are printed and can hold emoji; a cp1252 Windows console would
    # raise UnicodeEncodeError and end the run mid-way.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        description="Run the multi-session memory eval end to end (live API).")
    parser.add_argument("--cases", type=str, default=None,
                        help="comma-separated case ids (default: all)")
    parser.add_argument("--kinds", type=str, default=None,
                        help=f"comma-separated kinds (default: all of {', '.join(KINDS)})")
    parser.add_argument("--dataset", type=str, default=None, help="path to a dataset file")
    parser.add_argument("--out", type=str, default=None,
                        help="save the whole run (every case and reply) as JSON")
    args = parser.parse_args(argv)

    data = load_memory_dataset(args.dataset)
    cases = data["cases"]
    if args.cases:
        wanted = set(args.cases.split(","))
        unknown = wanted - {c["id"] for c in cases}
        if unknown:
            print(f"Unknown case id(s): {sorted(unknown)}")
            return 2
        cases = [c for c in cases if c["id"] in wanted]
    if args.kinds:
        kinds = set(args.kinds.split(","))
        unknown = kinds - set(KINDS)
        if unknown:
            print(f"Unknown kind(s): {sorted(unknown)}")
            return 2
        cases = [c for c in cases if c["kind"] in kinds]
    if not cases:
        print("No case matches the filters.")
        return 2

    turns = sum(len(s) for c in cases for s in c.get("sessions", [])) + len(cases)
    seeds = sum(c.get("filler", 0) + len(c.get("seed_memories", [])) for c in cases)
    print(f"\nMemory eval: {len(cases)} case(s) = {turns} agent turn(s), "
          f"{seeds} seeded memory embedding(s), {len(cases)} judge call(s) (live API)\n")
    result = evaluate({"cases": cases, "filler_memories": data.get("filler_memories", [])})
    _print_report(result)

    # Every case of this run, so later numbers and charts come from the same run.
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nSaved every case of this run to {args.out}")
    return 0  # a measurement, not a gate


if __name__ == "__main__":
    sys.exit(main())
