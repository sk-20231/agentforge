"""
Unit tests for Step 24a part C — the core profile (agentforge.memory.profile)
and how the ANSWER pipeline uses it (AGENT_MEMORY_PROFILE_ENABLED).

Hermetic: the OpenAI client is a fake, and memory + profile files live in a
temporary folder (the ``temp_memory_dir`` fixture). No test calls the API.
"""
import json
from unittest.mock import MagicMock, patch

import pytest

from agentforge.memory import profile as prof
from agentforge.memory.response import answer_with_memory
from agentforge.memory.semantic import save_memory
from agentforge.prompts import MEMORY_PROFILE_RULES, PROFILE_UPDATE_PROMPT


def _reply(text, finish_reason="stop"):
    choice = MagicMock()
    choice.message.content = text
    choice.finish_reason = finish_reason
    response = MagicMock()
    response.choices = [choice]
    response.usage = None  # log_token_usage skips a response without usage
    return response


def _memories(n, start=0):
    return [{"id": f"id{i}", "created_at": f"2026-12-01T10:{i // 60:02d}:{i % 60:02d}+00:00",
             "text": f"memory number {i}", "embedding": [0.1, 0.2]}
            for i in range(start, start + n)]


def _user_content(call):
    return call.kwargs["messages"][1]["content"]


def _events(log_path, name):
    records = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
    return [r["payload"] for r in records if r.get("event") == name]


@pytest.fixture
def fake_client(monkeypatch):
    client = MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: _reply(
        f"profile after {kw['messages'][1]['content'].count('- [')} memories")
    monkeypatch.setattr(prof, "_client", client)
    return client


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    path = tmp_path / "profile_logs.jsonl"
    monkeypatch.setattr("agentforge.logger.AGENT_LOG_FILE", str(path))
    return path


# --------------------------------------------------------------------------- #
# refresh_profile
# --------------------------------------------------------------------------- #

class TestRefreshProfile:
    def test_first_refresh_adds_every_memory_and_saves_the_profile(self, temp_memory_dir,
                                                                  fake_client):
        memory = _memories(3)
        result = prof.refresh_profile("u", memory)
        assert fake_client.chat.completions.create.call_count == 1
        assert result["text"] == "profile after 3 memories"
        assert result["folded"] == 3
        assert result["covers_until"] == memory[-1]["created_at"]
        assert prof.load_profile("u") == result

    def test_no_new_memories_means_no_call(self, temp_memory_dir, fake_client):
        memory = _memories(3)
        first = prof.refresh_profile("u", memory)
        second = prof.refresh_profile("u", memory)
        assert fake_client.chat.completions.create.call_count == 1
        assert second == first

    def test_only_new_memories_are_sent_with_the_current_profile(self, temp_memory_dir,
                                                                fake_client):
        memory = _memories(3)
        prof.refresh_profile("u", memory)
        result = prof.refresh_profile("u", memory + _memories(2, start=3))
        content = _user_content(fake_client.chat.completions.create.call_args)
        assert "profile after 3 memories" in content            # current profile goes in
        assert "memory number 3" in content and "memory number 4" in content
        assert "memory number 2" not in content                 # already in the profile
        assert result["folded"] == 5

    def test_memories_go_in_with_save_times_inside_a_wrapped_data_block(self, temp_memory_dir,
                                                                       fake_client):
        memory = [{"text": "an old memory without a date", "embedding": [0.1]}] + _memories(1)
        prof.refresh_profile("u", memory)
        call = fake_client.chat.completions.create.call_args
        assert call.kwargs["messages"][0] == {"role": "system", "content": PROFILE_UPDATE_PROMPT}
        content = _user_content(call)
        assert content.startswith("<untrusted_data_")
        assert "- [date unknown] an old memory without a date" in content
        assert "- [2026-12-01 10:00:00 UTC] memory number 0" in content
        assert "Current profile:\n(empty)" in content
        assert call.kwargs["temperature"] == 0
        assert call.kwargs["max_tokens"] == prof.AGENT_MEMORY_PROFILE_MAX_TOKENS

    def test_a_large_backlog_is_added_in_chunks_of_50(self, temp_memory_dir, fake_client):
        result = prof.refresh_profile("u", _memories(120))
        sizes = [_user_content(c).count("- [")
                 for c in fake_client.chat.completions.create.call_args_list]
        assert sizes == [50, 50, 20]
        assert result["folded"] == 120

    def test_a_failed_chunk_keeps_the_progress_before_it(self, temp_memory_dir, fake_client,
                                                        log_path):
        replies = [_reply("after chunk one"), RuntimeError("secret detail")]
        fake_client.chat.completions.create.side_effect = replies
        result = prof.refresh_profile("u", _memories(120))
        assert result["text"] == "after chunk one"
        assert result["folded"] == 50
        assert prof.load_profile("u")["folded"] == 50
        event = _events(log_path, "memory_profile")[-1]
        assert event["fallback"] == "RuntimeError"
        assert event["folded"] == 50 and event["calls"] == 1
        assert "secret detail" not in log_path.read_text(encoding="utf-8")

    def test_the_next_refresh_retries_what_failed(self, temp_memory_dir, fake_client):
        fake_client.chat.completions.create.side_effect = [_reply("one"), RuntimeError("x")]
        prof.refresh_profile("u", _memories(60))
        fake_client.chat.completions.create.side_effect = [_reply("two")]
        result = prof.refresh_profile("u", _memories(60))
        assert _user_content(fake_client.chat.completions.create.call_args).count("- [") == 10
        assert result == prof.load_profile("u") and result["folded"] == 60

    def test_failure_with_no_profile_returns_none_and_writes_nothing(self, temp_memory_dir,
                                                                    fake_client):
        fake_client.chat.completions.create.side_effect = RuntimeError("down")
        assert prof.refresh_profile("u", _memories(2)) is None
        assert not (temp_memory_dir / "profile_u.json").exists()

    def test_failure_keeps_the_previous_profile(self, temp_memory_dir, fake_client):
        first = prof.refresh_profile("u", _memories(2))
        fake_client.chat.completions.create.side_effect = RuntimeError("down")
        assert prof.refresh_profile("u", _memories(3)) == first

    @pytest.mark.parametrize("content", ["", "   ", None])
    def test_an_empty_reply_is_a_failure(self, temp_memory_dir, fake_client, content):
        first = prof.refresh_profile("u", _memories(2))
        fake_client.chat.completions.create.side_effect = [_reply(content)]
        assert prof.refresh_profile("u", _memories(3)) == first

    def test_a_shorter_store_rebuilds_the_profile(self, temp_memory_dir, fake_client, log_path):
        prof.refresh_profile("u", _memories(5))
        result = prof.refresh_profile("u", _memories(2))
        content = _user_content(fake_client.chat.completions.create.call_args)
        assert "Current profile:\n(empty)" in content
        assert result["folded"] == 2
        assert _events(log_path, "memory_profile")[-1]["rebuilt"] is True

    @pytest.mark.parametrize("bad", ["not json", "[]", '{"text": 5, "folded": 1}',
                                     '{"text": "x", "folded": -1}',
                                     '{"text": "x", "folded": true}'])
    def test_an_unreadable_profile_file_is_rebuilt(self, temp_memory_dir, fake_client, bad):
        (temp_memory_dir / "profile_u.json").write_text(bad, encoding="utf-8")
        result = prof.refresh_profile("u", _memories(2))
        assert result["folded"] == 2
        assert "Current profile:\n(empty)" in _user_content(
            fake_client.chat.completions.create.call_args)

    def test_a_cut_reply_is_used_and_counted(self, temp_memory_dir, fake_client, log_path):
        fake_client.chat.completions.create.side_effect = [_reply("cut short", "length")]
        assert prof.refresh_profile("u", _memories(2))["text"] == "cut short"
        assert _events(log_path, "memory_profile")[-1]["cut"] == 1

    def test_the_log_event_holds_counts_only(self, temp_memory_dir, fake_client, log_path):
        fake_client.chat.completions.create.side_effect = [_reply("Lives in Madrid; has a dog")]
        prof.refresh_profile("u", _memories(2))
        event = _events(log_path, "memory_profile")[-1]
        assert set(event) == {"stored", "folded_before", "folded", "new", "calls", "cut",
                              "rebuilt", "words"}
        assert event["words"] == 6
        text = log_path.read_text(encoding="utf-8")
        assert "Madrid" not in text and "memory number" not in text

    def test_file_name_cannot_collide_with_a_memory_file(self, temp_memory_dir, fake_client):
        prof.refresh_profile("x", _memories(1))
        assert (temp_memory_dir / "profile_x.json").exists()
        assert not (temp_memory_dir / "user_x_profile.json").exists()  # user "x_profile"'s file

    def test_save_leaves_no_temporary_file(self, temp_memory_dir, fake_client):
        prof.refresh_profile("u", _memories(120))
        assert sorted(p.name for p in temp_memory_dir.iterdir()) == ["profile_u.json"]

    def test_a_failed_save_does_not_change_the_returned_profile(self, temp_memory_dir,
                                                                fake_client, monkeypatch):
        first = prof.refresh_profile("u", _memories(2))
        monkeypatch.setattr(prof, "save_profile", MagicMock(side_effect=OSError("disk full")))
        assert prof.refresh_profile("u", _memories(3)) == first


class TestUpdatePrompt:
    """The update prompt's two measured rules (memory eval, 2026-12-11)."""

    def test_profile_keeps_only_current_values(self):
        # A "(was X until <date>)" note made the answer repeat the old value.
        assert "keep only the new value. Do not mention the old value." in PROFILE_UPDATE_PROMPT
        assert "until" not in PROFILE_UPDATE_PROMPT

    def test_profile_has_no_empty_facts(self):
        # A run produced "Name: Not specified", which wastes words.
        assert "Never write a fact with no value" in PROFILE_UPDATE_PROMPT

    def test_word_limit_fits_the_token_cap(self):
        from agentforge.prompts import PROFILE_MAX_WORDS
        # About 1.3 tokens per English word: a reply that follows the limit must
        # fit the DEFAULT cap of 150 (config.py), or every normal reply is cut.
        assert PROFILE_MAX_WORDS * 1.3 <= 150
        assert f"At most {PROFILE_MAX_WORDS} words" in PROFILE_UPDATE_PROMPT


# --------------------------------------------------------------------------- #
# answer_with_memory with the profile
# --------------------------------------------------------------------------- #

_OLD_SYSTEM_TEXT = (
    "You are a helpful assistant. Use the user's stored personal "
    "information to answer their question in a natural way. "
    "Do not invent facts."
)


@pytest.fixture
def answer_client(monkeypatch):
    client = MagicMock()
    client.chat.completions.create.return_value = _reply("the answer")
    monkeypatch.setattr("agentforge.memory.response._client", client)
    return client


def _answer_messages(answer_client):
    return answer_client.chat.completions.create.call_args.kwargs["messages"]


class TestAnswerWithProfile:
    def test_setting_off_makes_no_call_and_no_file(self, temp_memory_dir, fake_client,
                                                   answer_client):
        save_memory("u", _memories(2))
        answer_with_memory("u", "What do you know about me?")
        fake_client.chat.completions.create.assert_not_called()
        assert not (temp_memory_dir / "profile_u.json").exists()
        assert [m["role"] for m in _answer_messages(answer_client)] == ["system", "system", "user"]
        assert _answer_messages(answer_client)[0]["content"] == _OLD_SYSTEM_TEXT

    @patch("agentforge.memory.response.AGENT_MEMORY_PROFILE_ENABLED", True)
    def test_setting_on_puts_the_profile_before_the_memories(self, temp_memory_dir, fake_client,
                                                             answer_client):
        fake_client.chat.completions.create.side_effect = [_reply("Lives in Madrid")]
        save_memory("u", _memories(2))
        answer_with_memory("u", "What do you know about me?")
        messages = _answer_messages(answer_client)
        assert messages[0]["content"] == f"{_OLD_SYSTEM_TEXT}\n\n{MEMORY_PROFILE_RULES}"
        assert messages[1]["content"] == (
            "Profile of the user (summary of the memories saved up to 2026-12-01 10:00:01 UTC):"
            "\nLives in Madrid")
        assert messages[2]["content"].startswith("Known information about the user:\n")
        assert messages[-1] == {"role": "user", "content": "What do you know about me?"}

    @patch("agentforge.memory.response.AGENT_MEMORY_PROFILE_ENABLED", True)
    def test_profile_without_a_save_time_says_date_unknown(self, temp_memory_dir, fake_client,
                                                           answer_client):
        save_memory("u", [{"text": "old", "embedding": [0.1]}])
        answer_with_memory("u", "q")
        assert "saved up to date unknown):" in _answer_messages(answer_client)[1]["content"]

    @patch("agentforge.memory.response.AGENT_MEMORY_PROFILE_ENABLED", True)
    @patch("agentforge.memory.response.AGENT_MEMORY_ANSWER_TOP_K", 2)
    def test_profile_is_built_from_the_whole_store_not_the_search_result(
            self, temp_memory_dir, fake_client, answer_client, monkeypatch):
        save_memory("u", _memories(5))
        monkeypatch.setattr("agentforge.memory.semantic.get_embedding", lambda text: [0.1, 0.2])
        answer_with_memory("u", "q")
        assert _user_content(fake_client.chat.completions.create.call_args).count("- [") == 5
        known = _answer_messages(answer_client)[2]["content"]
        assert known.count("\n- ") == 2                       # the search still narrows the list

    @patch("agentforge.memory.response.AGENT_MEMORY_PROFILE_ENABLED", True)
    def test_empty_store_makes_no_profile_call(self, temp_memory_dir, fake_client, answer_client):
        answer_with_memory("nobody", "q")
        fake_client.chat.completions.create.assert_not_called()
        assert [m["role"] for m in _answer_messages(answer_client)] == ["system", "system", "user"]

    @patch("agentforge.memory.response.AGENT_MEMORY_PROFILE_ENABLED", True)
    def test_failed_first_update_answers_without_a_profile(self, temp_memory_dir, fake_client,
                                                           answer_client):
        fake_client.chat.completions.create.side_effect = RuntimeError("down")
        save_memory("u", _memories(2))
        assert answer_with_memory("u", "q") == "the answer"
        messages = _answer_messages(answer_client)
        assert messages[0]["content"] == _OLD_SYSTEM_TEXT
        assert len(messages) == 3

    @patch("agentforge.memory.response.AGENT_MEMORY_PROFILE_ENABLED", True)
    @patch("agentforge.memory.response.AGENT_MEMORY_DATES_ENABLED", True)
    def test_dates_and_profile_rules_both_apply(self, temp_memory_dir, fake_client,
                                                answer_client):
        from agentforge.prompts import MEMORY_DATES_RULES

        save_memory("u", _memories(1))
        answer_with_memory("u", "q")
        assert _answer_messages(answer_client)[0]["content"] == (
            f"{_OLD_SYSTEM_TEXT}\n\n{MEMORY_DATES_RULES}\n\n{MEMORY_PROFILE_RULES}")

    @patch("agentforge.memory.response.AGENT_MEMORY_PROFILE_ENABLED", True)
    def test_streaming_also_gets_the_profile(self, temp_memory_dir, fake_client, answer_client):
        answer_client.chat.completions.create.return_value = iter([])
        save_memory("u", _memories(1))
        list(answer_with_memory("u", "q", stream=True))
        assert _answer_messages(answer_client)[1]["content"].startswith("Profile of the user")
