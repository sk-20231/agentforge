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
    search_memories,
    store_memory,
    top_k_in_save_order,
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


class TestSearchMemories:
    """search_memories / top_k_in_save_order (Step 24a part B1)."""

    # Similarity to the query [1, 0]: m1 0.0, m2 1.0, m3 ~0.71, m4 ~0.99, m5 -1.0
    STORE = [
        {"id": "m1", "text": "one", "embedding": [0.0, 1.0]},
        {"id": "m2", "text": "two", "embedding": [1.0, 0.0]},
        {"id": "m3", "text": "three", "embedding": [1.0, 1.0]},
        {"id": "m4", "text": "four", "embedding": [1.0, 0.1]},
        {"id": "m5", "text": "five", "embedding": [-1.0, 0.0]},
    ]

    def test_top_k_keeps_save_order_not_score_order(self):
        chosen = top_k_in_save_order(self.STORE, [1.0, 0.0], 3)
        # Best three are m2 > m4 > m3; returned in file order.
        assert [m["id"] for m in chosen] == ["m2", "m3", "m4"]

    def test_top_k_returns_full_items(self):
        chosen = top_k_in_save_order(self.STORE, [1.0, 0.0], 1)
        assert chosen == [self.STORE[1]]

    def test_equal_scores_keep_the_earlier_memory(self):
        store = [{"text": "a", "embedding": [1.0, 0.0]},
                 {"text": "b", "embedding": [1.0, 0.0]},
                 {"text": "c", "embedding": [1.0, 0.0]}]
        assert [m["text"] for m in top_k_in_save_order(store, [1.0, 0.0], 2)] == ["a", "b"]

    def test_zero_vector_does_not_crash(self):
        store = [{"text": "zero", "embedding": [0.0, 0.0]},
                 {"text": "good", "embedding": [1.0, 0.0]}]
        assert [m["text"] for m in top_k_in_save_order(store, [1.0, 0.0], 1)] == ["good"]

    @pytest.mark.parametrize("top_k", [0, -1, 5, 10])
    def test_small_store_or_no_limit_returns_all_without_embedding(self, top_k, temp_memory_dir):
        save_memory("u", self.STORE)
        with patch("agentforge.memory.semantic.get_embedding") as emb:
            assert search_memories("u", "q", top_k) == self.STORE
        emb.assert_not_called()

    def test_large_store_is_searched_once(self, temp_memory_dir):
        save_memory("u", self.STORE)
        with patch("agentforge.memory.semantic.get_embedding", return_value=[1.0, 0.0]) as emb:
            chosen = search_memories("u", "  my question  ", 2)
        emb.assert_called_once_with("my question")
        assert [m["id"] for m in chosen] == ["m2", "m4"]

    def test_given_memory_is_used_without_reading_the_file(self, temp_memory_dir):
        with patch("agentforge.memory.semantic.load_memory") as load, \
             patch("agentforge.memory.semantic.get_embedding", return_value=[1.0, 0.0]):
            chosen = search_memories("u", "q", 1, memory=self.STORE)
        load.assert_not_called()
        assert [m["id"] for m in chosen] == ["m2"]

    def test_blank_query_returns_all_and_makes_no_call(self, temp_memory_dir):
        with patch("agentforge.memory.semantic.get_embedding") as emb:
            assert search_memories("u", "   ", 2, memory=self.STORE) == self.STORE
        emb.assert_not_called()

    def test_empty_store(self, temp_memory_dir):
        assert search_memories("nobody", "q", 3) == []

    def test_embedding_error_is_raised_to_the_caller(self, temp_memory_dir):
        with patch("agentforge.memory.semantic.get_embedding", side_effect=RuntimeError("down")):
            with pytest.raises(RuntimeError):
                search_memories("u", "q", 2, memory=self.STORE)


# ---------- store_memories: many memories, one file write ----------

class TestStoreMemories:
    def _embeddings(self, texts):
        return [[float(i), 1.0] for i, _ in enumerate(texts)]

    def test_records_match_store_memory_and_keep_order(self, temp_memory_dir, monkeypatch):
        from agentforge.memory.semantic import store_memories
        monkeypatch.setattr("agentforge.memory.semantic.get_embedding", lambda t: [9.0, 9.0])
        monkeypatch.setattr("agentforge.memory.semantic.get_embeddings", self._embeddings)
        store_memory("u", "first, saved alone")
        assert store_memories("u", [" a ", "b", "c"]) == 3
        memory = load_memory("u")
        assert [m["text"] for m in memory] == ["first, saved alone", "a", "b", "c"]
        assert [m["embedding"] for m in memory[1:]] == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
        assert set(memory[0]) == set(memory[1]) == {"id", "created_at", "text", "embedding"}
        assert len({m["id"] for m in memory}) == 4
        assert len({m["created_at"] for m in memory[1:]}) == 1     # one save time per call

    def test_one_embedding_batch_and_one_file_write(self, temp_memory_dir, monkeypatch):
        from agentforge.memory import semantic
        batches, writes = [], []
        monkeypatch.setattr(semantic, "get_embeddings",
                            lambda texts: batches.append(list(texts)) or self._embeddings(texts))
        real_save = semantic.save_memory
        monkeypatch.setattr(semantic, "save_memory",
                            lambda user_id, memory: writes.append(len(memory))
                            or real_save(user_id, memory))
        semantic.store_memories("u", [f"m{i}" for i in range(5)])
        assert len(batches) == 1 and writes == [5]

    def test_invalid_texts_are_skipped(self, temp_memory_dir, monkeypatch, capsys):
        from agentforge.memory.semantic import store_memories
        monkeypatch.setattr("agentforge.memory.semantic.get_embeddings", self._embeddings)
        assert store_memories("u", ["ok", "", "   ", None, 5]) == 1
        assert [m["text"] for m in load_memory("u")] == ["ok"]
        assert "Skipping 4 invalid" in capsys.readouterr().out

    def test_nothing_valid_means_no_call_and_no_file(self, temp_memory_dir, monkeypatch):
        from agentforge.memory.semantic import store_memories
        emb = MagicMock()
        monkeypatch.setattr("agentforge.memory.semantic.get_embeddings", emb)
        assert store_memories("u", []) == 0
        assert store_memories("u", ["  "]) == 0
        emb.assert_not_called()
        assert not (temp_memory_dir / "user_u.json").exists()

    @pytest.mark.parametrize("embeddings", [RuntimeError("down"), [[0.1, 0.2]]])
    def test_embedding_error_or_short_reply_writes_nothing(self, temp_memory_dir, monkeypatch,
                                                           embeddings):
        from agentforge.memory.semantic import store_memories
        effect = MagicMock(side_effect=embeddings) if isinstance(embeddings, Exception) \
            else MagicMock(return_value=embeddings)
        monkeypatch.setattr("agentforge.memory.semantic.get_embeddings", effect)
        save_memory("u", [{"text": "kept", "embedding": [0.0]}])
        with pytest.raises((RuntimeError, ValueError)):
            store_memories("u", ["a", "b"])
        assert [m["text"] for m in load_memory("u")] == ["kept"]

    def test_logs_one_write_per_memory_without_text(self, temp_memory_dir, monkeypatch):
        from agentforge.memory import semantic
        events = []
        monkeypatch.setattr(semantic, "log_event", lambda name, payload, **kw:
                            events.append((name, payload)))
        monkeypatch.setattr(semantic, "get_embeddings", self._embeddings)
        semantic.store_memories("u", ["secret one", "secret two"])
        assert [name for name, _ in events] == ["memory_write", "memory_write"]
        assert "secret" not in repr(events)


class TestGetEmbeddings:
    def _client(self, monkeypatch, shuffle=False):
        from agentforge.memory import semantic
        client = MagicMock()

        def create(model, input):
            data = [MagicMock(index=i, embedding=[float(text[1:])]) for i, text in enumerate(input)]
            response = MagicMock()
            response.data = list(reversed(data)) if shuffle else data
            return response
        client.embeddings.create.side_effect = create
        monkeypatch.setattr(semantic, "_client", client)
        return client

    def test_batches_of_100_in_order(self, monkeypatch):
        from agentforge.memory.semantic import get_embeddings
        client = self._client(monkeypatch)
        vectors = get_embeddings([f"t{i}" for i in range(250)])
        sizes = [len(c.kwargs["input"]) for c in client.embeddings.create.call_args_list]
        assert sizes == [100, 100, 50]
        assert vectors == [[float(i)] for i in range(250)]

    def test_order_follows_the_index_not_the_reply_order(self, monkeypatch):
        from agentforge.memory.semantic import get_embeddings
        self._client(monkeypatch, shuffle=True)
        assert get_embeddings(["t0", "t1", "t2"]) == [[0.0], [1.0], [2.0]]
