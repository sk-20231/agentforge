"""
Evaluation utilities for measuring RAG quality.

Step 8: Dataset loader and validator.
Step 9: recall_at_k (retrieval quality).
Step 10: faithfulness scoring (answer quality via LLM-as-judge).
"""
import json
import logging
import os
import re

logger = logging.getLogger(__name__)

DEFAULT_EVAL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "tests", "eval_dataset.json"
)

REQUIRED_FIELDS = {"id", "question", "expected_facts", "expected_chunk_ids"}


def load_eval_dataset(path: str = None) -> list[dict]:
    """Load and validate the evaluation dataset from a JSON file.

    Each entry must have: id, question, expected_facts, expected_chunk_ids.
    Raises ValueError if any entry is missing required fields.
    """
    path = path or DEFAULT_EVAL_PATH
    path = os.path.abspath(path)

    logger.info("Loading eval dataset from %s", path)

    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)

    if not isinstance(dataset, list) or len(dataset) == 0:
        raise ValueError(f"Eval dataset must be a non-empty JSON array, got {type(dataset).__name__}")

    seen_ids = set()
    for i, entry in enumerate(dataset):
        missing = REQUIRED_FIELDS - set(entry.keys())
        if missing:
            raise ValueError(f"Entry {i} missing fields: {missing}")

        if entry["id"] in seen_ids:
            raise ValueError(f"Duplicate eval id: {entry['id']}")
        seen_ids.add(entry["id"])

        if not isinstance(entry["expected_facts"], list) or len(entry["expected_facts"]) == 0:
            raise ValueError(f"Entry {entry['id']}: expected_facts must be a non-empty list")

        if not isinstance(entry["expected_chunk_ids"], list) or len(entry["expected_chunk_ids"]) == 0:
            raise ValueError(f"Entry {entry['id']}: expected_chunk_ids must be a non-empty list")

    logger.info("Loaded %d eval examples (IDs: %s)", len(dataset), [e["id"] for e in dataset])
    return dataset


def validate_against_corpus(dataset: list[dict], corpus_path: str = None) -> dict:
    """Check that every expected_chunk_id in the dataset exists in the corpus.

    Returns a dict with 'valid' (bool) and 'missing' (list of {eval_id, chunk_id}).
    """
    from agentforge.config import AGENT_CORPUS_FILE

    corpus_path = corpus_path or AGENT_CORPUS_FILE
    with open(corpus_path, encoding="utf-8") as f:
        data = json.load(f)

    # Handle new format: {"embedding_model": "...", "chunks": [...]}
    if isinstance(data, dict):
        corpus = data.get("chunks", [])
    else:
        corpus = data

    corpus_ids = {c["id"] for c in corpus}
    missing = []

    for entry in dataset:
        for cid in entry["expected_chunk_ids"]:
            if cid not in corpus_ids:
                missing.append({"eval_id": entry["id"], "chunk_id": cid})

    if missing:
        logger.warning("Eval dataset references %d chunk IDs not found in corpus", len(missing))
    else:
        logger.info("All expected_chunk_ids validated against corpus (%d chunks)", len(corpus_ids))

    return {"valid": len(missing) == 0, "missing": missing}


# ---------------------------------------------------------------------------
# Step 9 — Retrieval quality (Recall@K)
# ---------------------------------------------------------------------------

def recall_at_k(expected_ids: list[str], retrieved_ids: list[str]) -> float:
    """Fraction of expected chunk IDs that appear anywhere in the retrieved list.

    Recall@K answers: "Of the chunks that *should* have been retrieved,
    how many actually were?"  A score of 1.0 means every expected chunk
    was found in the top-K results.
    """
    if not expected_ids:
        return 1.0
    expected = set(expected_ids)
    retrieved = set(retrieved_ids)
    return len(expected & retrieved) / len(expected)


def run_retrieval_eval(
    dataset: list[dict],
    top_k: int = 5,
    verbose: bool = True,
) -> dict:
    """Run every eval question through search_docs and compute Recall@K.

    Returns a dict with:
      - recall: overall Recall@K (float)
      - total_expected: total number of expected chunks across all questions
      - total_hits: how many were actually retrieved
      - per_question: list of per-question results (id, question, recall, missed)
      - by_difficulty: recall broken down by difficulty label
    """
    from agentforge.rag.document_store import search_docs

    per_question = []
    total_hits = 0
    total_expected = 0
    difficulty_buckets: dict[str, dict] = {}

    for entry in dataset:
        question = entry["question"]
        expected = entry["expected_chunk_ids"]
        difficulty = entry.get("difficulty", "unknown")

        results = search_docs(question, top_k=top_k)
        retrieved_ids = [r["id"] for r in results]

        q_recall = recall_at_k(expected, retrieved_ids)
        found = set(expected) & set(retrieved_ids)
        missed = sorted(set(expected) - set(retrieved_ids))
        hits = len(found)

        total_hits += hits
        total_expected += len(expected)

        detail = {
            "id": entry["id"],
            "question": question,
            "difficulty": difficulty,
            "recall": q_recall,
            "expected": expected,
            "retrieved": retrieved_ids,
            "scores": {r["id"]: round(r["score"], 3) for r in results},
            "missed": missed,
        }
        per_question.append(detail)

        if difficulty not in difficulty_buckets:
            difficulty_buckets[difficulty] = {"hits": 0, "expected": 0}
        difficulty_buckets[difficulty]["hits"] += hits
        difficulty_buckets[difficulty]["expected"] += len(expected)

        if verbose:
            status = "PASS" if not missed else "MISS"
            print(f"[{status}] {entry['id']} ({difficulty})")
            print(f"  Q: {question}")
            print(f"  Expected : {expected}")
            print(f"  Retrieved: {retrieved_ids}")
            scores_str = [f"{r['id']}={r['score']:.3f}" for r in results]
            print(f"  Scores   : {scores_str}")
            if missed:
                print(f"  MISSED   : {missed}")
            print()

    overall_recall = total_hits / total_expected if total_expected else 0.0
    by_difficulty = {
        d: b["hits"] / b["expected"] if b["expected"] else 0.0
        for d, b in difficulty_buckets.items()
    }

    logger.info(
        "Retrieval eval complete: Recall@%d = %.0f%% (%d/%d)",
        top_k, overall_recall * 100, total_hits, total_expected,
    )

    return {
        "recall": overall_recall,
        "top_k": top_k,
        "total_expected": total_expected,
        "total_hits": total_hits,
        "per_question": per_question,
        "by_difficulty": by_difficulty,
    }


# ---------------------------------------------------------------------------
# Step 10 — Answer faithfulness (LLM-as-judge)
# ---------------------------------------------------------------------------

# The judge checks the answer CLAIM BY CLAIM (issue #95). The first version
# asked for one overall verdict and passed answers that were mostly right with
# a few unsupported words inside ("accurately reflects the chunks"). Listing
# the claims first makes the judge look at each one before it decides.
# "claims" comes before "faithful" in the reply on purpose: the model writes
# the checks first and the verdict after them.
FAITHFULNESS_JUDGE_PROMPT = """\
You are an impartial judge evaluating whether an AI assistant's answer is \
faithful to the provided source chunks.

"Faithful" means the answer ONLY contains information that is supported by \
the chunks. It does NOT add facts, numbers, names, or claims that cannot be \
found in the chunks.

You will receive:
- The user's QUESTION
- The CHUNKS that were given to the assistant
- The assistant's ANSWER

Work in this order:
1. List every claim in the ANSWER, one at a time. A claim is one fact, number, \
name, place, condition, requirement or conclusion. Split a sentence that holds \
several facts into several claims. A conclusion (after "so", "therefore", \
"which means") is a claim of its own.
2. For each claim, look for the chunk text that states it, and decide \
"supported": true or false.
3. The answer is faithful only if EVERY claim is supported.

A claim IS supported when:
- a chunk states it, in the same or in different words (rephrasing and \
summarising are fine);
- it follows from a chunk by simple arithmetic or by restating a quantity \
(for example "$50 per day" for 3 days is "$150").

A claim is NOT supported when:
- it is true in the real world but no chunk says it (for example the country \
a city is in, when the chunks give only the city);
- a word or detail is replaced by one with a different meaning (for example \
"by email" where the chunk says "by phone", or a different number);
- it is a consequence or permission that the chunks do not state, even if it \
sounds reasonable.

These are NOT claims, so do not list them:
- citation markers such as [some_chunk_id];
- a statement that the documents do not contain something, or "I don't have \
enough information";
- anything the answer leaves out. A short or partial answer is still faithful.

Respond in JSON with exactly these fields, in this order:
{
  "claims": [{"claim": "the claim, in a few words", "supported": true or false}],
  "faithful": true or false,
  "reason": "one sentence; if not faithful, name the unsupported claim"
}
"""


def score_faithfulness(
    question: str,
    answer: str,
    chunks: list[dict],
    model: str = None,
    temperature: float = None,
) -> dict:
    """Use an LLM to judge whether the answer is faithful to the chunks.

    ``model`` and ``temperature`` pin the judge for a measured run (issue #95);
    left unset, the judge runs as before: on ``OPENAI_MODEL`` with the API's
    default sampling.

    Returns {"faithful": bool, "reason": str, "error": str | None}.
    On a judge failure (API error, reply that is not the expected JSON) the
    verdict falls back to ``faithful: False`` as before, and ``error`` says
    what failed — so a caller can tell "the answer is unfaithful" from "the
    judge failed".
    """
    from openai import OpenAI
    from agentforge.config import OPENAI_MODEL, OPENAI_BASE_URL

    _client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()
    sampling = {} if temperature is None else {"temperature": temperature}

    chunks_text = "\n\n---\n\n".join(
        f"[{c['id']}] {c['text']}" for c in chunks
    )

    user_message = (
        f"QUESTION:\n{question}\n\n"
        f"CHUNKS:\n{chunks_text}\n\n"
        f"ANSWER:\n{answer}"
    )

    try:
        response = _client.chat.completions.create(
            model=model or OPENAI_MODEL,
            messages=[
                {"role": "system", "content": FAITHFULNESS_JUDGE_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            **sampling,
        )
        data = json.loads(response.choices[0].message.content)
        # A reply without a true/false "faithful" field is a judge failure, not
        # an "unfaithful" verdict: bool("false") would be True, and a missing
        # field would silently count against the answer.
        if not isinstance(data, dict) or not isinstance(data.get("faithful"), bool):
            logger.error("score_faithfulness: judge reply has no boolean 'faithful' field")
            return {
                "faithful": False,
                "reason": "Judge error: reply has no boolean 'faithful' field",
                "error": "bad_verdict",
            }
        return {
            "faithful": data["faithful"],
            "reason": str(data.get("reason", "")),
            "error": None,
        }
    except Exception as exc:
        logger.error("score_faithfulness failed: %s", type(exc).__name__)
        return {
            "faithful": False,
            "reason": f"Judge error: {exc}",
            "error": type(exc).__name__,
        }


def run_faithfulness_eval(
    dataset: list[dict],
    top_k: int = 5,
    verbose: bool = True,
) -> dict:
    """Run the full RAG pipeline for each eval question, then judge faithfulness.

    For each question:
      1. search_docs → get retrieved chunks
      2. answer_from_docs → get the generated answer (non-streaming)
      3. score_faithfulness → LLM-as-judge verdict

    Returns a dict with:
      - faithfulness: overall score (float, 0.0–1.0)
      - total: number of questions evaluated
      - faithful_count: how many were faithful
      - per_question: list of per-question results
      - by_difficulty: faithfulness broken down by difficulty label
    """
    from agentforge.rag.document_store import search_docs
    from agentforge.rag.qa import answer_from_docs

    per_question = []
    faithful_count = 0
    difficulty_buckets: dict[str, dict] = {}

    for i, entry in enumerate(dataset):
        question = entry["question"]
        difficulty = entry.get("difficulty", "unknown")

        if verbose:
            print(f"[{i+1}/{len(dataset)}] {entry['id']} ({difficulty})")
            print(f"  Q: {question}")

        chunks = search_docs(question, top_k=top_k)
        answer = answer_from_docs(question, top_k=top_k, stream=False)

        verdict = score_faithfulness(question, answer, chunks)
        is_faithful = verdict["faithful"]

        if is_faithful:
            faithful_count += 1

        detail = {
            "id": entry["id"],
            "question": question,
            "difficulty": difficulty,
            "answer": answer,
            "faithful": is_faithful,
            "reason": verdict["reason"],
            "retrieved_ids": [c["id"] for c in chunks],
        }
        per_question.append(detail)

        if difficulty not in difficulty_buckets:
            difficulty_buckets[difficulty] = {"faithful": 0, "total": 0}
        difficulty_buckets[difficulty]["total"] += 1
        if is_faithful:
            difficulty_buckets[difficulty]["faithful"] += 1

        if verbose:
            status = "FAITHFUL" if is_faithful else "UNFAITHFUL"
            print(f"  A: {answer[:120]}{'...' if len(answer) > 120 else ''}")
            print(f"  [{status}] {verdict['reason']}")
            print()

    total = len(dataset)
    overall = faithful_count / total if total else 0.0
    by_difficulty = {
        d: b["faithful"] / b["total"] if b["total"] else 0.0
        for d, b in difficulty_buckets.items()
    }

    logger.info(
        "Faithfulness eval complete: %.0f%% (%d/%d)",
        overall * 100, faithful_count, total,
    )

    return {
        "faithfulness": overall,
        "total": total,
        "faithful_count": faithful_count,
        "per_question": per_question,
        "by_difficulty": by_difficulty,
    }


# ---------------------------------------------------------------------------
# Step 19 — Agent-trajectory evaluation (score the PATH, not just the answer)
# ---------------------------------------------------------------------------
#
# Phase 4 (above) grades RAG *answers*: Recall@K and faithfulness. Neither can
# see the agent layer — which tool it picked, whether it finished the task,
# whether the ReAct loop converged instead of spinning. Step 19 adds three
# scorers over the ReAct trajectory that ``logger.reconstruct_trajectory`` reads
# back from the trace log:
#
#   - score_tool_selection  — PURE. Did it call the right tools? (set-recall)
#   - score_loop_health     — PURE. Did the loop terminate, not hit the ceiling?
#   - score_task_completion — LLM-judge (like faithfulness), with a deterministic
#                             substring fallback so unit tests need no API.
#
# Why the split matters: the two pure scorers run free and deterministically in
# CI on every commit; only the judge is non-deterministic and costs tokens. The
# deterministic pair is the trustworthy CI backbone; the judge is isolated.

DEFAULT_TRAJECTORY_PATH = os.path.join(
    os.path.dirname(__file__), "..", "tests", "trajectory_eval_dataset.json"
)

TRAJECTORY_REQUIRED_FIELDS = {"id", "task", "expected_tools", "expected_outcome"}


def load_trajectory_dataset(path: str = None) -> list[dict]:
    """Load and validate the trajectory eval dataset.

    Each entry needs: id, task (the user input), expected_tools (list — may be
    empty for a no-tool task), expected_outcome (goal text for the judge).
    Optional: expected_substrings (deterministic completion check), difficulty.
    Raises ValueError on a malformed dataset — same contract as
    ``load_eval_dataset`` so the failure mode is familiar.
    """
    path = os.path.abspath(path or DEFAULT_TRAJECTORY_PATH)
    logger.info("Loading trajectory eval dataset from %s", path)

    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)

    if not isinstance(dataset, list) or len(dataset) == 0:
        raise ValueError(
            f"Trajectory dataset must be a non-empty JSON array, got {type(dataset).__name__}"
        )

    seen_ids = set()
    for i, entry in enumerate(dataset):
        missing = TRAJECTORY_REQUIRED_FIELDS - set(entry.keys())
        if missing:
            raise ValueError(f"Entry {i} missing fields: {missing}")
        if entry["id"] in seen_ids:
            raise ValueError(f"Duplicate trajectory eval id: {entry['id']}")
        seen_ids.add(entry["id"])
        # expected_tools may be empty (a no-tool task), but must be a list.
        if not isinstance(entry["expected_tools"], list):
            raise ValueError(f"Entry {entry['id']}: expected_tools must be a list")

    logger.info("Loaded %d trajectory examples (IDs: %s)",
                len(dataset), [e["id"] for e in dataset])
    return dataset


def score_tool_selection(expected_tools: list[str], tools_called: list[str]) -> dict:
    """PURE. Did the agent call the right tools? Set-recall + flag extras.

    We deliberately do NOT require exact order or forbid harmless extra steps —
    that mirrors ``recall_at_k`` and avoids over-fitting to one "correct" path.
      recall     = |expected ∩ called| / |expected|   (1.0 when nothing expected)
      missing    = expected tools that were never called
      unexpected = tools called that were not expected
      correct    = the strict view: nothing missing AND nothing unexpected
    """
    expected = set(expected_tools)
    called = set(tools_called)

    matched = sorted(expected & called)
    missing = sorted(expected - called)
    unexpected = sorted(called - expected)
    recall = 1.0 if not expected else len(expected & called) / len(expected)

    return {
        "recall": recall,
        "matched": matched,
        "missing": missing,
        "unexpected": unexpected,
        "correct": not missing and not unexpected,
    }


def score_loop_health(trajectory: dict, max_steps: int) -> dict:
    """PURE. Did the ReAct loop converge, or spin until it hit the ceiling?

    ``trajectory`` comes from ``logger.reconstruct_trajectory``. A healthy loop
    produced a final answer without exhausting ``max_steps``; hitting the ceiling
    means the agent never decided it was done — the classic runaway-cost /
    non-termination failure.
    """
    hit_ceiling = not trajectory.get("terminated_cleanly", False)
    return {
        "healthy": not hit_ceiling,
        "steps_taken": trajectory.get("steps_taken", 0),
        "max_steps": max_steps,
        "hit_ceiling": hit_ceiling,
    }


TASK_COMPLETION_JUDGE_PROMPT = """\
You are an impartial judge deciding whether an AI agent COMPLETED the user's task.

You will receive:
- The user's TASK (what they asked the agent to do)
- The EXPECTED OUTCOME (what a successful result looks like)
- The agent's FINAL ANSWER

Respond in JSON with exactly two fields:
{
  "completed": true or false,
  "reason": "one-sentence explanation of your verdict"
}

Rules:
- "completed" is true only if the final answer actually satisfies the task and
  is consistent with the expected outcome.
- A fluent answer that does NOT address the task is NOT complete.
- An answer that says it could not do the task is NOT complete.
- Minor wording differences from the expected outcome are fine.
"""


def score_task_completion(
    task: str,
    final_answer: str,
    expected_outcome: str,
    expected_substrings: list[str] = None,
    use_judge: bool = True,
    temperature: float = None,
) -> dict:
    """Did the agent finish the task? LLM-judge, or deterministic substrings.

    ``use_judge=True`` (default, the real metric) asks an LLM — same
    LLM-as-judge pattern as ``score_faithfulness``. ``use_judge=False`` runs a
    free, deterministic substring check instead (all ``expected_substrings``
    must appear, case-insensitively) — this is what the hermetic unit tests use
    so they never touch the API.

    ``temperature`` is passed to the judge only when set. ``0`` makes the
    verdict repeatable: in the supervisor comparison the default judge passed
    one reply and failed an almost identical one.

    Returns {"completed": bool, "reason": str, "method": "judge"|"substring"}.
    """
    if not use_judge:
        if not expected_substrings:
            return {"completed": False,
                    "reason": "deterministic check needs expected_substrings",
                    "method": "substring"}
        haystack = (final_answer or "").lower()
        missing = [s for s in expected_substrings if s.lower() not in haystack]
        completed = not missing
        reason = ("all expected substrings present" if completed
                  else f"missing substrings: {missing}")
        return {"completed": completed, "reason": reason, "method": "substring"}

    from openai import OpenAI
    from agentforge.config import OPENAI_MODEL, OPENAI_BASE_URL

    _client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()

    user_message = (
        f"TASK:\n{task}\n\n"
        f"EXPECTED OUTCOME:\n{expected_outcome}\n\n"
        f"FINAL ANSWER:\n{final_answer}"
    )
    sampling = {} if temperature is None else {"temperature": temperature}
    try:
        response = _client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": TASK_COMPLETION_JUDGE_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            **sampling,
        )
        data = json.loads(response.choices[0].message.content)
        return {
            "completed": bool(data.get("completed", False)),
            "reason": data.get("reason", ""),
            "method": "judge",
        }
    except Exception as exc:
        logger.error("score_task_completion failed: %s", exc)
        return {"completed": False, "reason": f"Judge error: {exc}", "method": "judge"}


def run_trajectory_eval(
    dataset: list[dict],
    max_steps: int = 5,
    verbose: bool = True,
) -> dict:
    """Run each task LIVE through the real ReAct loop, then score its trajectory.

    For each entry:
      1. mint a trace_id and run ``react_loop(..., trace_id=tid)``  (live)
      2. ``reconstruct_trajectory(tid)``  → the path it actually took
      3. score tool-selection (pure), loop-health (pure), completion (judge)

    A task that errors or interrupts (e.g. hits a human-approval gate) is
    recorded as a failed task rather than aborting the whole run — one bad task
    must not cancel the loop.

    Returns overall {tool_selection, task_completion, loop_health} plus
    per_task detail and by_difficulty breakdowns.
    """
    from agentforge.reasoning.react_engine import react_loop
    from agentforge.logger import generate_trace_id, reconstruct_trajectory

    per_task = []
    tool_recall_sum = 0.0
    completed_count = 0
    healthy_count = 0
    difficulty_buckets: dict[str, dict] = {}

    for i, entry in enumerate(dataset):
        task = entry["task"]
        expected_tools = entry["expected_tools"]
        expected_outcome = entry["expected_outcome"]
        difficulty = entry.get("difficulty", "unknown")
        tid = generate_trace_id()

        if verbose:
            print(f"[{i+1}/{len(dataset)}] {entry['id']} ({difficulty})")
            print(f"  Task: {task}")

        try:
            final_answer = react_loop(
                user_id="trajectory_eval", user_input=task,
                max_steps=max_steps, trace_id=tid,
            )
            error = None
        except Exception as exc:  # incl. ApprovalRequired if a task gates a tool
            logger.error("Trajectory task %s crashed: %s", entry["id"], exc)
            final_answer = ""
            error = str(exc)

        trajectory = reconstruct_trajectory(tid)
        tool = score_tool_selection(expected_tools, trajectory["tools_called"])
        loop = score_loop_health(trajectory, max_steps)
        completion = score_task_completion(task, final_answer, expected_outcome)

        tool_recall_sum += tool["recall"]
        if completion["completed"]:
            completed_count += 1
        if loop["healthy"]:
            healthy_count += 1

        b = difficulty_buckets.setdefault(
            difficulty, {"tool_recall": 0.0, "completed": 0, "healthy": 0, "total": 0})
        b["total"] += 1
        b["tool_recall"] += tool["recall"]
        b["completed"] += 1 if completion["completed"] else 0
        b["healthy"] += 1 if loop["healthy"] else 0

        detail = {
            "id": entry["id"],
            "task": task,
            "difficulty": difficulty,
            "trace_id": tid,
            "expected_tools": expected_tools,
            "tools_called": trajectory["tools_called"],
            "tool_selection": tool,
            "loop_health": loop,
            "completion": completion,
            "error": error,
        }
        per_task.append(detail)

        if verbose:
            flags = []
            flags.append("TOOLS OK" if tool["correct"] else f"TOOLS off ({tool['recall']:.0%})")
            flags.append("DONE" if completion["completed"] else "INCOMPLETE")
            flags.append("CONVERGED" if loop["healthy"] else "HIT CEILING")
            print(f"  Called: {trajectory['tools_called']}  [{' | '.join(flags)}]")
            if tool["missing"]:
                print(f"  MISSING tools: {tool['missing']}")
            if tool["unexpected"]:
                print(f"  UNEXPECTED tools: {tool['unexpected']}")
            if error:
                print(f"  ERROR: {error}")
            print()

    total = len(dataset)
    by_difficulty = {
        d: {
            "tool_selection": b["tool_recall"] / b["total"] if b["total"] else 0.0,
            "task_completion": b["completed"] / b["total"] if b["total"] else 0.0,
            "loop_health": b["healthy"] / b["total"] if b["total"] else 0.0,
            "total": b["total"],
        }
        for d, b in difficulty_buckets.items()
    }

    result = {
        "tool_selection": tool_recall_sum / total if total else 0.0,
        "task_completion": completed_count / total if total else 0.0,
        "loop_health": healthy_count / total if total else 0.0,
        "total": total,
        "per_task": per_task,
        "by_difficulty": by_difficulty,
    }
    logger.info(
        "Trajectory eval complete: tool-selection %.0f%%, completion %.0f%%, loop-health %.0f%% (n=%d)",
        result["tool_selection"] * 100, result["task_completion"] * 100,
        result["loop_health"] * 100, total,
    )
    return result


# ---------------------------------------------------------------------------
# Step 19 fast-follow — failing trace → permanent regression case
# ---------------------------------------------------------------------------
#
# ``run_trajectory_eval`` above goes forward: hand-written tasks -> run -> score.
# This reverses the flow: a real (usually FAILING) trace becomes a permanent
# eval case, so the dataset grows from production failures instead of guesses.
#
# The honest limitation is the design's safeguard: a trace records the task
# (``react_start.user_input``) and the tools actually called, but NOT the final
# answer text — only its length. So the success criterion (``expected_outcome``)
# cannot be auto-derived; a human must state it. That mandatory human step is
# exactly what stops a bad trace from silently poisoning the eval set.


def _next_trajectory_id(dataset: list[dict]) -> str:
    """Next unused ``traj_NNN`` id given the existing dataset entries.

    Scans for ids of the form ``traj_<digits>`` and returns max+1 zero-padded to
    three digits. Falls back to ``traj_001`` for an empty / unlabelled set. The
    human can rename it during review — this is only a sensible default.
    """
    max_n = 0
    for entry in dataset:
        match = re.fullmatch(r"traj_(\d+)", str(entry.get("id", "")))
        if match:
            max_n = max(max_n, int(match.group(1)))
    return f"traj_{max_n + 1:03d}"


def trace_to_eval_case(
    trace_id: str,
    log_path: str = None,
    dataset_path: str = None,
) -> dict | None:
    """Build a DRAFT trajectory eval entry from a real trace. Read-only + deterministic.

    Reuses ``logger.reconstruct_trajectory`` (the same reader Step 19 scores) to
    recover the task and the tools the agent actually called. Returns ``None`` if
    the trace has no ReAct events — there is nothing to convert.

    The draft is intentionally incomplete: ``expected_tools`` defaults to what was
    *observed* (a starting point a human must confirm — on a failing trace the
    observed tools may be exactly what was wrong), and ``expected_outcome`` is left
    empty on purpose so the human is forced to state what success looks like
    before ``append_eval_case`` will accept it.
    """
    from agentforge.logger import reconstruct_trajectory

    traj = reconstruct_trajectory(trace_id, log_path=log_path)
    if not traj.get("found"):
        logger.warning(
            "trace_to_eval_case: no ReAct trajectory for trace_id %s - nothing to convert",
            trace_id,
        )
        return None

    # De-duplicate the observed tools while preserving first-call order.
    seen: set[str] = set()
    observed_tools: list[str] = []
    for tool in traj.get("tools_called", []):
        if tool not in seen:
            seen.add(tool)
            observed_tools.append(tool)

    # Read existing ids so the auto-generated id does not clash. A missing or
    # malformed dataset just means "no ids yet" — never fatal at draft time.
    try:
        existing = load_trajectory_dataset(dataset_path)
    except (FileNotFoundError, ValueError):
        existing = []

    draft = {
        "id": _next_trajectory_id(existing),
        "task": traj.get("task", ""),
        "expected_tools": observed_tools,
        "expected_outcome": "",          # human must fill — the poisoning guard
        "expected_substrings": [],
        "difficulty": "unknown",
        "_source_trace_id": trace_id,     # provenance: which failure this came from
    }
    logger.info("Drafted eval case %s from trace %s (task=%r, tools=%s)",
                draft["id"], trace_id, draft["task"], observed_tools)
    return draft


def append_eval_case(entry: dict, path: str = None) -> dict:
    """Validate and append a reviewed trajectory eval case to the dataset JSON.

    Guards against poisoning the eval set:
      - ``expected_outcome`` must be non-empty — a human must state success.
      - all ``TRAJECTORY_REQUIRED_FIELDS`` present; ``expected_tools`` a list.
      - ``id`` must be unique — never silently overwrite an existing case.

    Writes the whole array back pretty-printed (the dataset is hand-edited too).
    Returns the appended entry.
    """
    path = os.path.abspath(path or DEFAULT_TRAJECTORY_PATH)

    if not (entry.get("expected_outcome") or "").strip():
        raise ValueError(
            "expected_outcome must be non-empty — a human must state what success "
            "looks like before a trace becomes an eval case (poisoning guard)."
        )
    missing = TRAJECTORY_REQUIRED_FIELDS - set(entry.keys())
    if missing:
        raise ValueError(f"entry missing required fields: {sorted(missing)}")
    if not isinstance(entry["expected_tools"], list):
        raise ValueError("expected_tools must be a list")

    try:
        with open(path, encoding="utf-8") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        dataset = []
    if not isinstance(dataset, list):
        raise ValueError(f"dataset at {path} is not a JSON array")

    if any(e.get("id") == entry["id"] for e in dataset):
        raise ValueError(
            f"duplicate id {entry['id']!r} — refusing to overwrite an existing eval case"
        )

    dataset.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        f.write("\n")

    logger.info("Appended trajectory eval case %s to %s (now %d cases)",
                entry["id"], path, len(dataset))
    return entry


def review_draft_interactive(draft: dict, input_fn=input) -> dict | None:
    """Walk a human through confirming/editing a draft before it is persisted.

    ``input_fn`` is injectable so tests can drive the review without real stdin.
    Returns the reviewed entry, or ``None`` if the human aborts (EOF, or declines
    the final confirmation). ``expected_outcome`` is required — the loop re-asks
    until it is non-empty, which is the same poisoning guard ``append_eval_case``
    enforces, surfaced at the point the human can fix it.
    """
    entry = dict(draft)

    print("\nDraft eval case reconstructed from the trace:")
    for key in ("id", "task", "expected_tools", "expected_outcome",
                "expected_substrings", "difficulty", "_source_trace_id"):
        print(f"  {key:20s}: {entry.get(key)!r}")
    print("\nPress Enter to keep a default, or type a new value.\n")

    def ask(prompt: str, default: str) -> str:
        raw = input_fn(f"{prompt} [{default}]: ").strip()
        return raw if raw else default

    try:
        entry["id"] = ask("id", entry["id"]) or entry["id"]
        entry["difficulty"] = ask("difficulty (easy/medium/hard)", entry["difficulty"])

        # The task text is empty when the trace was written with
        # AGENT_LOG_USER_TEXT off (the default): the log kept only its length.
        # A case without a task cannot be replayed, so ask for it.
        if not (entry.get("task") or "").strip():
            print("  The trace did not log the task text (AGENT_LOG_USER_TEXT is "
                  "off). Type the user's request.")
        while not (entry.get("task") or "").strip():
            entry["task"] = input_fn("task (REQUIRED — the user's request): ").strip()
            if not entry["task"]:
                print("  task cannot be empty.")

        tools_raw = ask("expected_tools (comma-separated)",
                        ", ".join(entry["expected_tools"]))
        entry["expected_tools"] = [t.strip() for t in tools_raw.split(",") if t.strip()]

        subs_raw = ask("expected_substrings (comma-separated, optional)",
                       ", ".join(entry["expected_substrings"]))
        entry["expected_substrings"] = [s.strip() for s in subs_raw.split(",") if s.strip()]

        # expected_outcome is mandatory — re-ask until non-empty.
        while not (entry.get("expected_outcome") or "").strip():
            entry["expected_outcome"] = input_fn(
                "expected_outcome (REQUIRED — what does success look like?): "
            ).strip()
            if not entry["expected_outcome"]:
                print("  expected_outcome cannot be empty.")

        confirm = input_fn(
            f"Append case {entry['id']!r} to the dataset? [y/N]: "
        ).strip().lower()
    except EOFError:
        print("\nAborted — no input; nothing written.")
        return None

    if confirm != "y":
        print("Aborted — nothing written.")
        return None
    return entry


# ---------------------------------------------------------------------------
# Step 21.2 part 2 — planner eval (the supervisor's ``plan_turn``)
# ---------------------------------------------------------------------------
#
# Scores the PLAN only — which workers, which briefs. No worker runs, so one
# case costs one planner call. An exact-match score was too strict (the first,
# scratch version: 82%): it counted plans the runtime already makes harmless
# as failures. So each case gets ONE outcome:
#
#   pass             — the planned workers are an accepted plan and the briefs
#                      keep the case's keywords
#   harmless         — different, but the runtime makes the difference harmless:
#                        * answer/research swapped in a 2+-task plan (in such a
#                          plan both run on REACT — supervisor.py)
#                        * research tasks MERGED — fewer than an accepted plan
#                          that has no ``answer`` part (one REACT run can call
#                          several tools). MORE research tasks than accepted is
#                          harmful: in the first live run the extra task was a
#                          lookup nobody asked for (the earlier turn's weather,
#                          repeated from history), not a split of a real part.
#   dependent_split  — a dependent request (part 2 needs part 1's result) split
#                      into several research tasks. A measured planner limit
#                      (0/10 on gpt-4o-mini). REACT may still finish it, so it
#                      is neither a pass nor harmful — reported on its own.
#   invalid          — ``plan_turn`` returned None; main.py falls back to the
#                      intent classifier (today's behaviour, not a crash)
#   harmful          — anything else: a part dropped, an extra task, a worker
#                      with the wrong effect, or a brief that lost its subject
#
# The gate metric is the harmful rate. Known blind spot: a swap that keeps the
# same worker list (``answer`` got the lookup, ``research`` the knowledge part)
# scores as a pass. In a 2+-task plan that swap is harmless anyway.

DEFAULT_PLANNER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "tests", "planner_eval_dataset.json"
)

PLANNER_REQUIRED_FIELDS = {"id", "message", "accept"}

PLANNER_OUTCOMES = ("pass", "harmless", "dependent_split", "invalid", "harmful")


def load_planner_dataset(path: str = None) -> list[dict]:
    """Load and validate the planner eval dataset.

    Each entry needs: id, message (the user input), accept (a non-empty list of
    accepted worker lists — ``[[]]`` means "no task, a direct reply").
    Optional: history (chat messages before ``message``), keywords (must all
    appear in the briefs, case-insensitively), group, dependent (bool).
    Raises ValueError on a malformed dataset — same contract as the other loaders.
    """
    path = os.path.abspath(path or DEFAULT_PLANNER_PATH)
    logger.info("Loading planner eval dataset from %s", path)

    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)

    if not isinstance(dataset, list) or len(dataset) == 0:
        raise ValueError(
            f"Planner dataset must be a non-empty JSON array, got {type(dataset).__name__}"
        )

    seen_ids = set()
    for i, entry in enumerate(dataset):
        missing = PLANNER_REQUIRED_FIELDS - set(entry.keys())
        if missing:
            raise ValueError(f"Entry {i} missing fields: {missing}")
        if entry["id"] in seen_ids:
            raise ValueError(f"Duplicate planner eval id: {entry['id']}")
        seen_ids.add(entry["id"])
        accept = entry["accept"]
        if (not isinstance(accept, list) or not accept
                or not all(isinstance(a, list) for a in accept)):
            raise ValueError(f"Entry {entry['id']}: accept must be a non-empty list of lists")

    logger.info("Loaded %d planner examples", len(dataset))
    return dataset


def _effective_workers(workers) -> tuple:
    """The workers that actually run: in a 2+-task plan ``answer`` runs as research."""
    if len(workers) >= 2:
        workers = ["research" if w == "answer" else w for w in workers]
    return tuple(sorted(workers))


def _merge_research(workers) -> tuple:
    """The worker list with any number of research tasks counted as one."""
    rest = [w for w in workers if w != "research"]
    return tuple(sorted(rest + (["research"] if "research" in workers else [])))


def score_plan(entry: dict, tasks) -> dict:
    """PURE. Give one plan exactly one outcome (see the section comment above).

    ``tasks`` is ``Plan.tasks`` (a list of ``{"worker", "brief"}``) — an empty
    list for a direct reply — or None for an invalid plan.
    Returns {"outcome": one of PLANNER_OUTCOMES, "reason": str}.
    """
    if tasks is None:
        return {"outcome": "invalid", "reason": "planner returned no usable plan"}

    briefs = " ".join(t["brief"] for t in tasks).lower()
    lost = [k for k in entry.get("keywords", []) if k.lower() not in briefs]
    if lost:
        return {"outcome": "harmful", "reason": f"briefs lost keyword(s): {lost}"}

    planned = tuple(sorted(t["worker"] for t in tasks))
    accepts = [tuple(sorted(a)) for a in entry["accept"]]
    if planned in accepts:
        return {"outcome": "pass", "reason": "accepted plan"}

    effective = _effective_workers(planned)
    if effective in {_effective_workers(a) for a in accepts}:
        return {"outcome": "harmless",
                "reason": "answer/research swap in a 2+-task plan (both run on REACT)"}

    if entry.get("dependent") and len(effective) > 1 and set(effective) == {"research"}:
        return {"outcome": "dependent_split",
                "reason": f"dependent request split into {len(effective)} research tasks"}

    same_shape = [a for a in accepts
                  if "answer" not in a and _merge_research(a) == _merge_research(effective)]
    if same_shape:
        if any(effective.count("research") < a.count("research") for a in same_shape):
            return {"outcome": "harmless", "reason": "research tasks merged"}
        return {"outcome": "harmful",
                "reason": f"extra research task(s): {effective.count('research')} planned, "
                          f"at most {max(a.count('research') for a in same_shape)} accepted"}

    return {"outcome": "harmful",
            "reason": f"workers {list(planned)} not in accepted {[list(a) for a in accepts]}"}


def run_planner_eval(
    dataset: list[dict],
    runs: int = 1,
    planner=None,
    verbose: bool = True,
) -> dict:
    """Run each case LIVE through the real planner ``runs`` times, then score it.

    ``planner`` defaults to ``supervisor.plan_turn`` (one LLM call per case);
    tests pass a fake. Each call is wrapped in ``token_meter`` and timed, so the
    result also reports the planner's token and latency cost. A planner that
    raises is recorded as an invalid plan — one bad case must not cancel the run.

    Returns {counts, rates, total, runs, tokens, latency_ms, by_group, per_case}.
    """
    import time
    from agentforge.logger import token_meter

    if planner is None:
        from agentforge.supervisor import plan_turn as planner
        from agentforge.tools import tool_catalog_for_classifier
        # The planner prompt lists the MCP tools. Discover them now, so the
        # first case's latency does not include starting the MCP servers.
        tool_catalog_for_classifier()

    per_case = []
    counts = {o: 0 for o in PLANNER_OUTCOMES}
    by_group: dict[str, dict] = {}
    total_tokens = 0
    latencies = []

    for run in range(runs):
        for i, entry in enumerate(dataset):
            group = entry.get("group", "unknown")
            error = None
            start = time.perf_counter()
            with token_meter() as meter:
                try:
                    plan = planner(entry["message"], entry.get("history") or [])
                except Exception as exc:
                    logger.error("Planner crashed on %s: %s", entry["id"], exc)
                    plan, error = None, str(exc)
            latency_ms = (time.perf_counter() - start) * 1000
            tasks = None if plan is None else list(plan.tasks)
            score = score_plan(entry, tasks)

            counts[score["outcome"]] += 1
            g = by_group.setdefault(group, {o: 0 for o in PLANNER_OUTCOMES} | {"total": 0})
            g[score["outcome"]] += 1
            g["total"] += 1
            total_tokens += meter.total
            latencies.append(latency_ms)

            per_case.append({
                "id": entry["id"],
                "run": run,
                "group": group,
                "message": entry["message"],
                "outcome": score["outcome"],
                "reason": score["reason"],
                "tasks": tasks,
                "tokens": meter.total,
                "latency_ms": round(latency_ms, 1),
                "error": error,
            })
            if verbose:
                print(f"[run {run + 1}/{runs}] [{i + 1}/{len(dataset)}] "
                      f"{entry['id']} ({group}): {score['outcome'].upper()}")

    total = len(per_case)
    latencies.sort()
    result = {
        "counts": counts,
        "rates": {o: (c / total if total else 0.0) for o, c in counts.items()},
        "total": total,
        "runs": runs,
        "tokens": {"total": total_tokens, "mean": total_tokens / total if total else 0.0},
        "latency_ms": {
            "mean": sum(latencies) / total if total else 0.0,
            "p50": latencies[total // 2] if total else 0.0,
            "max": latencies[-1] if total else 0.0,
        },
        "by_group": by_group,
        "per_case": per_case,
    }
    logger.info(
        "Planner eval complete: pass %d, harmless %d, dependent_split %d, invalid %d, "
        "harmful %d (n=%d, %d run(s))",
        counts["pass"], counts["harmless"], counts["dependent_split"],
        counts["invalid"], counts["harmful"], total, runs,
    )
    return result


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # --- Step 19 fast-follow: turn one real trace into a regression case ---
    if "--from-trace" in sys.argv:
        trace_id = None
        for i, arg in enumerate(sys.argv):
            if arg == "--from-trace" and i + 1 < len(sys.argv):
                trace_id = sys.argv[i + 1]
            elif arg.startswith("--from-trace="):
                trace_id = arg.split("=", 1)[1]
        if not trace_id or trace_id.startswith("--"):
            print("usage: python -m agentforge.evaluation --from-trace <trace_id>")
            sys.exit(2)

        draft = trace_to_eval_case(trace_id)
        if draft is None:
            print(f"No ReAct trajectory found for trace_id {trace_id!r}. "
                  f"Nothing to convert.")
            sys.exit(1)

        reviewed = review_draft_interactive(draft)
        if reviewed is None:
            sys.exit(1)
        try:
            append_eval_case(reviewed)
        except ValueError as exc:
            print(f"Not appended: {exc}")
            sys.exit(1)
        print(f"Appended {reviewed['id']} to the trajectory eval dataset.")
        sys.exit(0)

    # --- Issue #88: live Deny-honesty eval, a self-contained mode (no corpus) ---
    if "--deny-honesty" in sys.argv:
        from agentforge.deny_eval import main as deny_honesty_main
        sys.exit(deny_honesty_main(sys.argv))

    # --- Issue #95: check the faithfulness judge against human labels. Both
    #     commands read the frozen gold set, so no corpus is needed. ---
    if "--judge-agreement" in sys.argv or "--label-gold" in sys.argv:
        from agentforge.judge_eval import main as judge_eval_main
        sys.exit(judge_eval_main(sys.argv))

    # --- Step 21.2: planner eval is a self-contained mode (no corpus needed) ---
    if "--planner" in sys.argv:
        runs = 1
        out_path = None
        for arg in sys.argv:
            if arg.startswith("--runs="):
                runs = int(arg.split("=")[1])
            elif arg.startswith("--out="):
                out_path = arg.split("=", 1)[1]

        # Set after the first live run (3% harmful, 46 cases x 3): one flipped
        # plan moves the rate ~0.7%, so 5% allows noise but catches a planner
        # that got clearly worse.
        PLANNER_HARMFUL_MAX = 0.05

        planner_dataset = load_planner_dataset()
        print(f"\n{'='*60}")
        print(f"  Running Planner Eval (live plan_turn, {len(planner_dataset)} cases "
              f"x {runs} run(s))")
        print(f"{'='*60}\n")

        pe = run_planner_eval(planner_dataset, runs=runs, verbose=True)

        # Every plan of this run, so later numbers and charts come from the same run.
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(pe, f, indent=2, ensure_ascii=False)
            print(f"\nSaved every plan of this run to {out_path}")

        print(f"\n{'='*60}")
        for outcome in PLANNER_OUTCOMES:
            print(f"  {outcome:16s}: {pe['counts'][outcome]:3d}/{pe['total']} "
                  f"({pe['rates'][outcome]:.0%})")
        print(f"\n  Tokens: {pe['tokens']['total']} total, "
              f"{pe['tokens']['mean']:.0f} per plan")
        print(f"  Latency: mean {pe['latency_ms']['mean']:.0f} ms, "
              f"p50 {pe['latency_ms']['p50']:.0f} ms, max {pe['latency_ms']['max']:.0f} ms")
        print()
        print("  By group (pass / harmless / dependent_split / invalid / harmful):")
        for group, g in sorted(pe["by_group"].items()):
            print(f"    {group:24s}: {g['pass']} / {g['harmless']} / "
                  f"{g['dependent_split']} / {g['invalid']} / {g['harmful']}  (n={g['total']})")
        print(f"{'='*60}")

        # Read the misses — eval-honesty rule: never report only the headline.
        misses = [c for c in pe["per_case"] if c["outcome"] != "pass"]
        if misses:
            print(f"\n  {len(misses)} plan(s) that are not a plain pass:")
            for c in misses:
                print(f"    [{c['outcome']}] {c['id']} (run {c['run'] + 1}): {c['reason']}")
                print(f"      message: {c['message']}")
                for t in c["tasks"] or []:
                    print(f"      - {t['worker']}: {t['brief']}")
                if c["error"]:
                    print(f"      error: {c['error']}")

        failed = pe["rates"]["harmful"] > PLANNER_HARMFUL_MAX
        if failed:
            print(f"\nFAIL: harmful plans {pe['rates']['harmful']:.0%} "
                  f"above the {PLANNER_HARMFUL_MAX:.0%} limit.")
        else:
            print(f"\nPASS: harmful plans {pe['rates']['harmful']:.0%} "
                  f"within the {PLANNER_HARMFUL_MAX:.0%} limit.")
        sys.exit(1 if failed else 0)

    # --- Step 19: trajectory eval is a self-contained mode (no corpus needed) ---
    if "--trajectory" in sys.argv:
        max_steps = 5
        for arg in sys.argv:
            if arg.startswith("--max-steps="):
                max_steps = int(arg.split("=")[1])

        TOOL_SELECTION_THRESHOLD = 0.8
        COMPLETION_THRESHOLD = 0.8
        LOOP_HEALTH_THRESHOLD = 0.9

        traj_dataset = load_trajectory_dataset()
        print(f"\n{'='*60}")
        print(f"  Running Agent-Trajectory Eval (live ReAct, max_steps={max_steps})")
        print(f"{'='*60}\n")

        traj = run_trajectory_eval(traj_dataset, max_steps=max_steps, verbose=True)

        print(f"{'='*60}")
        print(f"  Tool-selection : {traj['tool_selection']:.0%}")
        print(f"  Task-completion: {traj['task_completion']:.0%}")
        print(f"  Loop-health    : {traj['loop_health']:.0%}")
        print()
        print("  By difficulty:")
        for diff, s in sorted(traj["by_difficulty"].items()):
            print(f"    {diff:8s}: tools {s['tool_selection']:.0%}, "
                  f"done {s['task_completion']:.0%}, loop {s['loop_health']:.0%} "
                  f"(n={s['total']})")
        print(f"{'='*60}")

        # Read the misses — eval-honesty rule: never report only the headline.
        misses = [t for t in traj["per_task"]
                  if not (t["tool_selection"]["correct"]
                          and t["completion"]["completed"]
                          and t["loop_health"]["healthy"])]
        if misses:
            print(f"\n  {len(misses)} task(s) with a miss:")
            for t in misses:
                bits = []
                if not t["tool_selection"]["correct"]:
                    bits.append(f"tools missing={t['tool_selection']['missing']} "
                                f"extra={t['tool_selection']['unexpected']}")
                if not t["completion"]["completed"]:
                    bits.append(f"incomplete: {t['completion']['reason']}")
                if not t["loop_health"]["healthy"]:
                    bits.append("hit step ceiling")
                if t["error"]:
                    bits.append(f"error: {t['error']}")
                print(f"    {t['id']}: {'; '.join(bits)}")

        failed = (
            traj["tool_selection"] < TOOL_SELECTION_THRESHOLD
            or traj["task_completion"] < COMPLETION_THRESHOLD
            or traj["loop_health"] < LOOP_HEALTH_THRESHOLD
        )
        if failed:
            print(f"\nFAIL: a trajectory metric is below threshold "
                  f"(tools≥{TOOL_SELECTION_THRESHOLD:.0%}, "
                  f"done≥{COMPLETION_THRESHOLD:.0%}, "
                  f"loop≥{LOOP_HEALTH_THRESHOLD:.0%}).")
        else:
            print(f"\nPASS: all trajectory metrics meet threshold.")
        sys.exit(1 if failed else 0)

    dataset = load_eval_dataset()
    print(f"\nLoaded {len(dataset)} eval examples:\n")
    for entry in dataset:
        diff = entry.get("difficulty", "?")
        n_chunks = len(entry["expected_chunk_ids"])
        n_facts = len(entry["expected_facts"])
        print(f"  {entry['id']} [{diff}]  {n_chunks} chunks, {n_facts} facts")
        print(f"    Q: {entry['question']}")

    corpus_result = validate_against_corpus(dataset)
    print()
    if corpus_result["valid"]:
        print("All expected_chunk_ids exist in corpus.")
    else:
        print("MISSING chunk IDs:")
        for m in corpus_result["missing"]:
            print(f"  {m['eval_id']}: {m['chunk_id']}")
        print("\nFix missing chunk IDs before running retrieval eval.")
        sys.exit(1)

    # --- Parse flags ---
    run_recall = "--eval" in sys.argv
    run_faith = "--faithfulness" in sys.argv

    if not run_recall and not run_faith:
        print("\nTo run evaluations, add flags:")
        print("  python -m agentforge.evaluation --eval              # Recall@K only")
        print("  python -m agentforge.evaluation --faithfulness      # Faithfulness only")
        print("  python -m agentforge.evaluation --eval --faithfulness  # Both")
        print("  Add --top-k=N to change K (default 5)")
        sys.exit(0)

    top_k = 5
    for arg in sys.argv:
        if arg.startswith("--top-k="):
            top_k = int(arg.split("=")[1])

    RECALL_THRESHOLD = 0.7
    FAITH_THRESHOLD = 0.8
    failed = False

    # --- Retrieval eval ---
    if run_recall:
        print(f"\n{'='*60}")
        print(f"  Running Retrieval Eval (Recall@{top_k})")
        print(f"{'='*60}\n")

        recall_result = run_retrieval_eval(dataset, top_k=top_k, verbose=True)

        print(f"{'='*60}")
        print(f"  Recall@{top_k}: {recall_result['recall']:.0%} ({recall_result['total_hits']}/{recall_result['total_expected']})")
        print()
        print("  By difficulty:")
        for diff, score in sorted(recall_result["by_difficulty"].items()):
            print(f"    {diff:8s}: {score:.0%}")
        print(f"{'='*60}")

        missed_questions = [q for q in recall_result["per_question"] if q["missed"]]
        if missed_questions:
            print(f"\n  {len(missed_questions)} question(s) with missed chunks:")
            for q in missed_questions:
                print(f"    {q['id']}: missed {q['missed']}")

        if recall_result["recall"] < RECALL_THRESHOLD:
            print(f"\nFAIL: Recall@{top_k} ({recall_result['recall']:.0%}) below threshold ({RECALL_THRESHOLD:.0%})")
            failed = True
        else:
            print(f"\nPASS: Recall@{top_k} ({recall_result['recall']:.0%}) meets threshold ({RECALL_THRESHOLD:.0%})")

    # --- Faithfulness eval ---
    if run_faith:
        print(f"\n{'='*60}")
        print(f"  Running Faithfulness Eval (LLM-as-judge)")
        print(f"{'='*60}\n")

        faith_result = run_faithfulness_eval(dataset, top_k=top_k, verbose=True)

        print(f"{'='*60}")
        print(f"  Faithfulness: {faith_result['faithfulness']:.0%} ({faith_result['faithful_count']}/{faith_result['total']})")
        print()
        print("  By difficulty:")
        for diff, score in sorted(faith_result["by_difficulty"].items()):
            print(f"    {diff:8s}: {score:.0%}")
        print(f"{'='*60}")

        unfaithful = [q for q in faith_result["per_question"] if not q["faithful"]]
        if unfaithful:
            print(f"\n  {len(unfaithful)} unfaithful answer(s):")
            for q in unfaithful:
                print(f"    {q['id']}: {q['reason']}")

        if faith_result["faithfulness"] < FAITH_THRESHOLD:
            print(f"\nFAIL: Faithfulness ({faith_result['faithfulness']:.0%}) below threshold ({FAITH_THRESHOLD:.0%})")
            failed = True
        else:
            print(f"\nPASS: Faithfulness ({faith_result['faithfulness']:.0%}) meets threshold ({FAITH_THRESHOLD:.0%})")

    sys.exit(1 if failed else 0)
