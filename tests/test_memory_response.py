"""
Tests for answer_with_memory (agent.memory.response).
Mocks the OpenAI client and uses temp memory so no API calls or real disk.
"""
import pytest
from unittest.mock import patch, MagicMock

from agentforge.memory.response import answer_with_memory
from agentforge.memory.semantic import save_memory, load_memory


def _make_mock_llm_response(text: str):
    msg = MagicMock()
    msg.content = text
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    return response


@patch("agentforge.memory.response._client")
def test_answer_with_memory_no_stored_info_returns_llm_reply(mock_client, temp_memory_dir):
    mock_client.chat.completions.create.return_value = _make_mock_llm_response(
        "I don't have any information about you yet."
    )
    result = answer_with_memory("user_no_memory", "What do you know about me?")
    assert "don't" in result or "information" in result or "yet" in result
    mock_client.chat.completions.create.assert_called_once()


@patch("agentforge.memory.response._client")
def test_answer_with_memory_injects_stored_facts(mock_client, temp_memory_dir):
    # Pre-populate memory (no embedding needed for this test - we mock the LLM)
    user_id = "user_with_facts"
    memory = [
        {"text": "I like coffee", "embedding": [0.1] * 10},
        {"text": "I work in engineering", "embedding": [0.2] * 10},
    ]
    save_memory(user_id, memory)

    mock_client.chat.completions.create.return_value = _make_mock_llm_response(
        "You like coffee and work in engineering."
    )
    result = answer_with_memory(user_id, "What do you know about me?")
    assert result == "You like coffee and work in engineering."

    # Check that the call included the stored memory in the messages
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs.get("messages", [])
    system_contents = [m["content"] for m in messages if m.get("role") == "system"]
    combined = " ".join(system_contents)
    assert "coffee" in combined
    assert "engineering" in combined


# ---------- Conversation history tests ----------


@patch("agentforge.memory.response._client")
def test_history_is_included_in_messages(mock_client, temp_memory_dir):
    """When history is provided, prior turns should appear in the messages list."""
    history = [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
    ]
    mock_client.chat.completions.create.return_value = _make_mock_llm_response(
        "It was created by Guido van Rossum."
    )

    result = answer_with_memory("u1", "Who created it?", history=history)
    assert "Guido" in result

    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    roles = [m["role"] for m in messages]
    contents = [m["content"] for m in messages]

    assert "user" in roles
    assert "assistant" in roles
    assert any("What is Python?" in c for c in contents)
    assert any("programming language" in c for c in contents)
    assert messages[-1]["content"] == "Who created it?"


@patch("agentforge.memory.response._client")
def test_no_history_is_backward_compatible(mock_client, temp_memory_dir):
    """When history is None (default), messages should contain only system + user."""
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("Hi!")
    answer_with_memory("u1", "Hello")

    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    roles = [m["role"] for m in messages]
    assert roles == ["system", "system", "user"]


# ---------- Memory save times (Step 24a part A, AGENT_MEMORY_DATES_ENABLED) ----------

_OLD_SYSTEM_TEXT = (
    "You are a helpful assistant. Use the user's stored personal "
    "information to answer their question in a natural way. "
    "Do not invent facts."
)

_DATED_MEMORY = [
    {"text": "My favourite colour is blue", "embedding": [0.1]},  # saved before dates existed
    {"id": "a1", "created_at": "2026-12-01T09:30:05+00:00",
     "text": "I live in Madrid", "embedding": [0.1]},
    {"id": "b2", "created_at": "2026-12-05T14:03:21+00:00",
     "text": "My favourite colour is orange now", "embedding": [0.1]},
]


def _system_messages(mock_client):
    messages = mock_client.chat.completions.create.call_args[1]["messages"]
    return [m["content"] for m in messages if m["role"] == "system"]


@patch("agentforge.memory.response._client")
def test_setting_off_keeps_the_prompt_exactly_as_before(mock_client, temp_memory_dir):
    save_memory("u", _DATED_MEMORY)
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    answer_with_memory("u", "What is my favourite colour?")
    assert _system_messages(mock_client) == [
        _OLD_SYSTEM_TEXT,
        "Known information about the user:\n"
        "- My favourite colour is blue\n"
        "- I live in Madrid\n"
        "- My favourite colour is orange now",
    ]


@patch("agentforge.memory.response.AGENT_MEMORY_DATES_ENABLED", True)
@patch("agentforge.memory.response._client")
def test_setting_on_shows_save_times_oldest_first_and_the_rules(mock_client, temp_memory_dir):
    from agentforge.prompts import MEMORY_DATES_RULES

    save_memory("u", _DATED_MEMORY)
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    answer_with_memory("u", "What is my favourite colour?")
    system_text, memory_text = _system_messages(mock_client)
    assert system_text == f"{_OLD_SYSTEM_TEXT}\n\n{MEMORY_DATES_RULES}"
    assert memory_text == (
        "Known information about the user:\n"
        "- [date unknown] My favourite colour is blue\n"
        "- [2026-12-01 09:30:05 UTC] I live in Madrid\n"
        "- [2026-12-05 14:03:21 UTC] My favourite colour is orange now"
    )


@patch("agentforge.memory.response.AGENT_MEMORY_DATES_ENABLED", True)
@patch("agentforge.memory.response._client")
def test_setting_on_with_an_empty_store_adds_no_rules(mock_client, temp_memory_dir):
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    answer_with_memory("nobody", "What do you know about me?")
    assert _system_messages(mock_client) == [
        _OLD_SYSTEM_TEXT,
        "Known information about the user:\nNo stored personal information yet.",
    ]


@pytest.mark.parametrize("created_at, label", [
    ("2026-12-05T14:03:21+00:00", "2026-12-05 14:03:21 UTC"),
    ("2026-12-05T15:03:21+01:00", "2026-12-05 14:03:21 UTC"),  # converted to UTC
    ("2026-12-05T14:03:21", "2026-12-05 14:03:21 UTC"),        # no zone: taken as UTC
    (None, "date unknown"),
    ("", "date unknown"),
    ("not a date", "date unknown"),
    (12345, "date unknown"),
])
def test_saved_at_label(created_at, label):
    from agentforge.memory.response import _saved_at_label
    assert _saved_at_label(created_at) == label


def test_memory_dates_setting_is_on_by_default(monkeypatch):
    """Run config.py again with the variable unset and no .env file loaded."""
    import runpy
    import sys
    import types
    from agentforge import config

    monkeypatch.delenv("AGENT_MEMORY_DATES_ENABLED", raising=False)
    no_dotenv = types.ModuleType("dotenv")
    no_dotenv.load_dotenv = lambda *args, **kwargs: False
    monkeypatch.setitem(sys.modules, "dotenv", no_dotenv)
    assert runpy.run_path(config.__file__)["AGENT_MEMORY_DATES_ENABLED"] is True


# ---------- Memory search in the ANSWER prompt (Step 24a part B1, AGENT_MEMORY_ANSWER_TOP_K) ----------

def _store(n):
    """n memories; memory i has embedding [i, 1] so the query [1, 0] prefers later ones."""
    return [{"id": f"m{i}", "created_at": f"2026-12-05T10:00:{i:02d}+00:00",
             "text": f"fact {i}", "embedding": [float(i), 1.0]} for i in range(n)]


def _memory_message(mock_client):
    return _system_messages(mock_client)[1]


@patch("agentforge.memory.response._client")
def test_top_k_zero_sends_every_memory_and_makes_no_embedding_call(mock_client, temp_memory_dir):
    save_memory("u", _store(30))
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    with patch("agentforge.memory.semantic.get_embedding") as emb:
        answer_with_memory("u", "question")
    emb.assert_not_called()
    assert all(f"fact {i}" in _memory_message(mock_client) for i in range(30))


@patch("agentforge.memory.response.AGENT_MEMORY_ANSWER_TOP_K", 10)
@patch("agentforge.memory.response._client")
def test_small_store_is_sent_whole_without_a_search(mock_client, temp_memory_dir):
    save_memory("u", _store(10))
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    with patch("agentforge.memory.semantic.get_embedding") as emb:
        answer_with_memory("u", "question")
    emb.assert_not_called()
    assert all(f"fact {i}" in _memory_message(mock_client) for i in range(10))


@patch("agentforge.memory.response.AGENT_MEMORY_DATES_ENABLED", True)
@patch("agentforge.memory.response.AGENT_MEMORY_ANSWER_TOP_K", 3)
@patch("agentforge.memory.response._client")
def test_large_store_sends_only_the_top_k_in_save_order_with_dates(mock_client, temp_memory_dir):
    store = _store(6)
    # Put the best match FIRST in the file, to prove the prompt keeps file order.
    store[0]["embedding"] = [100.0, 0.0]
    save_memory("u", store)
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    with patch("agentforge.memory.semantic.get_embedding", return_value=[1.0, 0.0]):
        answer_with_memory("u", "question")
    assert _memory_message(mock_client) == (
        "Known information about the user:\n"
        "- [2026-12-05 10:00:00 UTC] fact 0\n"
        "- [2026-12-05 10:00:04 UTC] fact 4\n"
        "- [2026-12-05 10:00:05 UTC] fact 5"
    )


@patch("agentforge.memory.response.AGENT_MEMORY_ANSWER_TOP_K", 3)
@patch("agentforge.memory.response._client")
def test_search_is_logged_with_counts_only(mock_client, temp_memory_dir):
    save_memory("u", _store(6))
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    with patch("agentforge.memory.semantic.get_embedding", return_value=[1.0, 0.0]), \
         patch("agentforge.memory.response.log_event") as log:
        answer_with_memory("u", "my secret question", trace_id="t1")
    log.assert_called_once_with(
        "memory_search",
        {"stored": 6, "kept": 3, "top_k": 3, "joined_previous": False,
         "kept_ids": ["m3", "m4", "m5"]},
        trace_id="t1")
    assert "secret" not in str(log.call_args)


@patch("agentforge.memory.response.AGENT_MEMORY_ANSWER_TOP_K", 3)
@patch("agentforge.memory.response._client")
def test_kept_ids_show_none_for_a_memory_saved_before_ids(mock_client, temp_memory_dir):
    store = _store(6)
    del store[5]["id"]
    save_memory("u", store)
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    with patch("agentforge.memory.semantic.get_embedding", return_value=[1.0, 0.0]), \
         patch("agentforge.memory.response.log_event") as log:
        answer_with_memory("u", "question")
    assert log.call_args[0][1]["kept_ids"] == ["m3", "m4", None]


@patch("agentforge.memory.response.AGENT_MEMORY_ANSWER_TOP_K", 3)
@patch("agentforge.memory.response._client")
def test_follow_up_searches_with_the_previous_user_message_joined(mock_client, temp_memory_dir):
    save_memory("u", _store(6))
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("grey")
    history = [{"role": "user", "content": "What car do I drive?"},
               {"role": "assistant", "content": "You drive a van."}]
    with patch("agentforge.memory.semantic.get_embedding", return_value=[1.0, 0.0]) as emb, \
         patch("agentforge.memory.response.log_event") as log:
        answer_with_memory("u", "What colour is it?", history=history)
    emb.assert_called_once_with("What car do I drive? What colour is it?")
    assert log.call_args[0][1]["joined_previous"] is True
    # The prompt keeps the user's own words, not the search query.
    messages = mock_client.chat.completions.create.call_args[1]["messages"]
    assert messages[-1] == {"role": "user", "content": "What colour is it?"}


@patch("agentforge.memory.response.AGENT_MEMORY_ANSWER_TOP_K", 3)
@patch("agentforge.memory.response._client")
def test_search_failure_falls_back_to_every_memory(mock_client, temp_memory_dir):
    save_memory("u", _store(6))
    mock_client.chat.completions.create.return_value = _make_mock_llm_response("ok")
    with patch("agentforge.memory.semantic.get_embedding", side_effect=RuntimeError("api down")), \
         patch("agentforge.memory.response.log_event") as log:
        result = answer_with_memory("u", "question", trace_id="t1")
    assert result == "ok"
    assert all(f"fact {i}" in _memory_message(mock_client) for i in range(6))
    log.assert_called_once_with(
        "memory_search",
        {"stored": 6, "kept": 6, "top_k": 3, "joined_previous": False,
         "fallback": "RuntimeError"}, trace_id="t1")


@pytest.mark.parametrize("history, expected", [
    (None, "What colour is it?"),
    ([], "What colour is it?"),
    # The LAST user message is joined, not an earlier one.
    ([{"role": "user", "content": "first"}, {"role": "assistant", "content": "a"},
      {"role": "user", "content": " What car do I drive? "}, {"role": "assistant", "content": "b"}],
     "What car do I drive? What colour is it?"),
    # Assistant replies and the compaction summary (role system) are never used.
    ([{"role": "system", "content": "[Conversation summary so far]\nx"},
      {"role": "assistant", "content": "You drive a van."}], "What colour is it?"),
    # A last user message that is not usable text: nothing is joined.
    ([{"role": "user", "content": "older"}, {"role": "user", "content": "   "}],
     "What colour is it?"),
    ([{"role": "user", "content": None}], "What colour is it?"),
    ([{"role": "user", "content": ["not", "text"]}], "What colour is it?"),
])
def test_search_query(history, expected):
    from agentforge.memory.response import _search_query
    assert _search_query("What colour is it?", history) == expected


def test_search_query_keeps_a_blank_question_as_is():
    from agentforge.memory.response import _search_query
    assert _search_query("  ", [{"role": "user", "content": "x"}]) == "  "


@pytest.mark.parametrize("raw, expected", [(None, 10), ("0", 0), ("25", 25), ("-5", 0)])
def test_answer_top_k_setting(monkeypatch, raw, expected):
    """Run config.py again with the variable set as given and no .env file loaded."""
    import runpy
    import sys
    import types
    from agentforge import config

    if raw is None:
        monkeypatch.delenv("AGENT_MEMORY_ANSWER_TOP_K", raising=False)
    else:
        monkeypatch.setenv("AGENT_MEMORY_ANSWER_TOP_K", raw)
    no_dotenv = types.ModuleType("dotenv")
    no_dotenv.load_dotenv = lambda *args, **kwargs: False
    monkeypatch.setitem(sys.modules, "dotenv", no_dotenv)
    assert runpy.run_path(config.__file__)["AGENT_MEMORY_ANSWER_TOP_K"] == expected


@pytest.mark.parametrize("raw", ["false", "0"])
def test_memory_dates_setting_can_be_turned_off(monkeypatch, raw):
    """The old prompt (no save times) stays one setting away."""
    import runpy
    import sys
    import types
    from agentforge import config

    monkeypatch.setenv("AGENT_MEMORY_DATES_ENABLED", raw)
    no_dotenv = types.ModuleType("dotenv")
    no_dotenv.load_dotenv = lambda *args, **kwargs: False
    monkeypatch.setitem(sys.modules, "dotenv", no_dotenv)
    assert runpy.run_path(config.__file__)["AGENT_MEMORY_DATES_ENABLED"] is False
