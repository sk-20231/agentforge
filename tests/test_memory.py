"""
Unit tests for agent.memory.semantic: load_memory, save_memory, cosine_similarity,
get_relevant_memories (with mocked get_embedding), store_memory (with mocked get_embedding).
"""
import json
from datetime import datetime, timedelta, timezone

import pytest
from unittest.mock import patch, MagicMock

from agentforge.memory.semantic import (
    load_memory,
    save_memory,
    cosine_similarity,
    get_relevant_memories,
    store_memory,
    _get_user_memory_file,
)


class TestCosineSimilarity:
    """Tests for cosine_similarity (pure math, no API)."""

    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-9

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        assert abs(cosine_similarity(a, b)) < 1e-9

    def test_opposite_vectors(self):
        a = [1.0, 0.0, 0.0]
        b = [-1.0, 0.0, 0.0]
        assert abs(cosine_similarity(a, b) - (-1.0)) < 1e-9


class TestLoadSaveMemory:
    """Tests for load_memory and save_memory with a temp directory."""

    def test_load_memory_empty_when_no_file(self, temp_memory_dir):
        assert load_memory("user_xyz") == []

    def test_save_and_load_memory_roundtrip(self, temp_memory_dir):
        user_id = "test_user_roundtrip"
        memory = [
            {"text": "I like dogs", "embedding": [0.1, 0.2, 0.3]},
        ]
        save_memory(user_id, memory)
        loaded = load_memory(user_id)
        assert len(loaded) == 1
        assert loaded[0]["text"] == "I like dogs"
        assert loaded[0]["embedding"] == [0.1, 0.2, 0.3]

    def test_get_user_memory_file(self, temp_memory_dir):
        path = _get_user_memory_file("alice")
        assert "alice" in path
        assert path.endswith(".json")


class TestGetRelevantMemories:
    """Tests for get_relevant_memories with mocked get_embedding."""

    def test_empty_memory_returns_empty_list(self, temp_memory_dir):
        with patch("agentforge.memory.semantic.get_embedding") as mock_emb:
            mock_emb.return_value = [0.1, 0.2]
            result = get_relevant_memories("user_empty", "some query")
        assert result == []

    def test_returns_top_k_by_similarity(self, temp_memory_dir):
        # Pre-populate memory file
        user_id = "user_with_memories"
        query_embedding = [1.0, 0.0, 0.0]
        memory = [
            {"text": "less relevant", "embedding": [0.0, 1.0, 0.0]},
            {"text": "most relevant", "embedding": [1.0, 0.0, 0.0]},
            {"text": "mid relevant", "embedding": [0.9, 0.1, 0.0]},
        ]
        save_memory(user_id, memory)

        with patch("agentforge.memory.semantic.get_embedding", return_value=query_embedding):
            result = get_relevant_memories(user_id, "query", top_k=2)
        assert len(result) == 2
        assert result[0] == "most relevant"
        assert result[1] == "mid relevant"

    def test_empty_query_returns_empty_list(self, temp_memory_dir):
        save_memory("u", [{"text": "x", "embedding": [0.1]}])
        result = get_relevant_memories("u", "   ")
        assert result == []


class TestStoreMemory:
    """Tests for store_memory with mocked get_embedding."""

    @patch("agentforge.memory.semantic.get_embedding")
    @patch("agentforge.memory.semantic.log_event")
    def test_store_memory_appends_and_persists(self, mock_log, mock_emb, temp_memory_dir):
        mock_emb.return_value = [0.5, 0.5]
        user_id = "store_test_user"
        store_memory(user_id, "I prefer tea")
        loaded = load_memory(user_id)
        assert len(loaded) == 1
        assert loaded[0]["text"] == "I prefer tea"
        assert loaded[0]["embedding"] == [0.5, 0.5]

    @patch("agentforge.memory.semantic.log_event")
    def test_store_memory_skips_empty_string(self, mock_log, temp_memory_dir):
        store_memory("u", "   ")
        assert load_memory("u") == []

    @patch("agentforge.memory.semantic.get_embedding", return_value=[0.5, 0.5])
    @patch("agentforge.memory.semantic.log_event")
    def test_new_memory_has_an_id_and_a_utc_save_time(self, mock_log, mock_emb, temp_memory_dir):
        before = datetime.now(timezone.utc).replace(microsecond=0)
        store_memory("u", "I prefer tea")
        after = datetime.now(timezone.utc)
        item = load_memory("u")[0]
        assert len(item["id"]) == 32 and int(item["id"], 16) >= 0  # uuid4 hex
        saved = datetime.fromisoformat(item["created_at"])
        assert saved.utcoffset() == timedelta(0)
        assert before <= saved <= after

    @patch("agentforge.memory.semantic.get_embedding", return_value=[0.5, 0.5])
    @patch("agentforge.memory.semantic.log_event")
    def test_each_memory_gets_its_own_id(self, mock_log, mock_emb, temp_memory_dir):
        store_memory("u", "fact one")
        store_memory("u", "fact two")
        ids = [item["id"] for item in load_memory("u")]
        assert len(set(ids)) == 2

    @patch("agentforge.memory.semantic.get_embedding", return_value=[0.5, 0.5])
    @patch("agentforge.memory.semantic.log_event")
    def test_old_memories_are_kept_unchanged_and_new_ones_go_last(self, mock_log, mock_emb,
                                                                 temp_memory_dir):
        old = {"text": "I like dogs", "embedding": [0.1, 0.2]}
        save_memory("u", [old])
        store_memory("u", "I like cats too")
        loaded = load_memory("u")
        assert loaded[0] == old  # no id or date added to a memory saved before
        assert loaded[1]["text"] == "I like cats too"

    @patch("agentforge.memory.semantic.get_embedding", return_value=[0.5, 0.5])
    @patch("agentforge.memory.semantic.log_event")
    def test_write_log_has_the_memory_id_but_not_the_text(self, mock_log, mock_emb,
                                                          temp_memory_dir):
        store_memory("u", "I have asthma")
        event, payload = mock_log.call_args[0]
        assert event == "memory_write"
        assert payload["memory_id"] == load_memory("u")[0]["id"]
        assert "asthma" not in json.dumps(payload)

    def test_search_still_works_on_memories_without_an_id_or_date(self, temp_memory_dir):
        save_memory("u", [
            {"text": "old", "embedding": [1.0, 0.0]},
            {"id": "abc", "created_at": "2026-12-05T10:00:00+00:00",
             "text": "new", "embedding": [0.0, 1.0]},
        ])
        with patch("agentforge.memory.semantic.get_embedding", return_value=[0.0, 1.0]):
            assert get_relevant_memories("u", "q", top_k=2) == ["new", "old"]
