# agent/memory/semantic.py
from datetime import datetime, timezone
from openai import OpenAI
import json
import os
import uuid
import numpy as np

from agentforge.config import AGENT_MEMORY_DIR, OPENAI_EMBEDDING_MODEL, OPENAI_BASE_URL
from agentforge.logger import log_event, user_text_fields

_client = None  # created on first API call, not at import time

def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()
    return _client

MEMORY_DIR = AGENT_MEMORY_DIR
os.makedirs(MEMORY_DIR, exist_ok=True)


# ---------- Persistence ----------

def _get_user_memory_file(user_id: str):
    return os.path.join(MEMORY_DIR, f"user_{user_id}.json")

def load_memory(user_id: str):
    path = _get_user_memory_file(user_id)
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        content = f.read().strip()
        return json.loads(content) if content else []



def save_memory(user_id: str, memory):
    path = _get_user_memory_file(user_id)
    with open(path, "w") as f:
        json.dump(memory, f, indent=2)


# ---------- Vector Math ----------

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ---------- Embeddings ----------

def get_embedding(text: str):
    # Validate input before calling API
    if not text or not isinstance(text, str) or not text.strip():
        raise ValueError(f"Invalid input for embedding: {repr(text)}")
    
    response = _get_client().embeddings.create(
        model=OPENAI_EMBEDDING_MODEL,
        input=text.strip()
    )
    return response.data[0].embedding


# ---------- Public Memory API ----------

def get_relevant_memories(user_id: str, query: str, top_k: int = 3):
    memory = load_memory(user_id)
    if not memory:
        return []
    
    # Validate query before embedding
    if not query or not isinstance(query, str) or not query.strip():
        return []

    query_embedding = get_embedding(query.strip())

    scored = [
        (cosine_similarity(query_embedding, item["embedding"]), item["text"])
        for item in memory
    ]

    scored.sort(reverse=True)
    return [text for _, text in scored[:top_k]]


def top_k_in_save_order(memory: list[dict], query_embedding, top_k: int) -> list[dict]:
    """The ``top_k`` memories most similar to ``query_embedding``, in save order.

    Save order (the order in the file) is kept on purpose: the answer prompt
    lists memories oldest first, and the "newer one wins" rule relies on it.
    A tie in score keeps the earlier memory. Pure function: no API call.
    """
    if top_k <= 0 or len(memory) <= top_k:
        return list(memory)
    vectors = np.array([item["embedding"] for item in memory], dtype=float)
    query = np.array(query_embedding, dtype=float)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    scores = (vectors @ query) / np.where(norms == 0, 1.0, norms)
    # Stable sort on the negative score: equal scores keep save order.
    best = np.argsort(-scores, kind="stable")[:top_k]
    return [memory[i] for i in sorted(best.tolist())]


def search_memories(user_id: str, query: str, top_k: int,
                    memory: list[dict] = None) -> list[dict]:
    """Full memory items (text, id, created_at, ...) for ``query``, in save order.

    - ``top_k`` <= 0, or a store of ``top_k`` memories or fewer: every memory,
      with no embedding call.
    - Otherwise: the ``top_k`` most similar memories (one embedding call).
    - A blank ``query`` cannot be ranked, so every memory is returned rather
      than dropping any.

    ``memory`` lets a caller that already loaded the store skip a second read.
    Errors from the embedding call are raised; the caller decides the fallback.
    Unlike ``get_relevant_memories`` (text only, score order), this keeps the
    whole item so the caller can show save times.
    """
    if memory is None:
        memory = load_memory(user_id)
    if top_k <= 0 or len(memory) <= top_k:
        return list(memory)
    if not query or not isinstance(query, str) or not query.strip():
        return list(memory)
    return top_k_in_save_order(memory, get_embedding(query.strip()), top_k)


# Shown in place of the save time for a memory stored before memories had a
# ``created_at`` field, or with a value that does not parse.
MEMORY_DATE_UNKNOWN = "date unknown"


def saved_at_label(created_at) -> str:
    """A memory's save time as ``YYYY-MM-DD HH:MM:SS UTC``, or MEMORY_DATE_UNKNOWN.

    Used by the ANSWER prompt (``memory.response``) and the profile update
    (``memory.profile``), so both show the same time for the same memory.
    """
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


def store_memory(user_id: str, text: str):
    """Embed ``text`` and append it to the user's store.

    Each new memory gets an ``id`` and a ``created_at`` time (UTC, ISO 8601, to
    the second). Memories saved before this change have neither field; readers
    must treat both as optional. The list stays in save order (append only), so
    file order is also time order.
    """
    # Validate inputs
    if not text or not isinstance(text, str) or not text.strip():
        print(f"Warning: Skipping invalid memory text: {repr(text)}")
        return

    text = text.strip()
    memory = load_memory(user_id)
    embedding = get_embedding(text)
    memory_id = uuid.uuid4().hex
    log_event("memory_write", {"memory_id": memory_id, **user_text_fields("text", text)})

    memory.append({
        "id": memory_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "text": text,
        "embedding": embedding
    })

    save_memory(user_id, memory)
