"""
Unit tests for Step 24a — the multi-session memory eval.

Hermetic: a fake agent stands in for ``main.run_agent`` (it logs token usage
the way real LLM calls do), and fakes replace the judge and the memory store.
No test calls the API.
"""
import json
import types
from pathlib import Path

import pytest

from agentforge import logger as logger_mod
from agentforge import memory_eval as me
from agentforge.logger import log_event
from agentforge.memory import semantic


def _case(cid="m1", kind="recall", sessions=None, question="q?", outcome="the answer", **extra):
    return {"id": cid, "kind": kind, "sessions": [["a fact"]] if sessions is None else sessions,
            "question": question, "expected_outcome": outcome, **extra}


def _data(*cases, filler=()):
    return {"filler_memories": list(filler), "cases": list(cases)}


class FakeAgent:
    """Records each call; replies by message; logs one token_usage event per turn."""

    def __init__(self, replies=None, raise_on=None, prompt_tokens=100):
        self.calls = []
        self.replies = replies or {}
        self.raise_on = raise_on
        self.prompt_tokens = prompt_tokens

    def __call__(self, user_id, session_id, message, history=None, stream=False, trace_id=None):
        self.calls.append({"user": user_id, "session": session_id, "message": message,
                           "history": history, "stream": stream, "trace_id": trace_id,
                           "memory": semantic.MEMORY_DIR, "log": logger_mod.AGENT_LOG_FILE})
        if message == self.raise_on:
            raise RuntimeError("boom with private text")
        log_event("token_usage", {"prompt_tokens": self.prompt_tokens, "completion_tokens": 10,
                                  "cost_usd": 0.001, "operation": "fake"}, trace_id=trace_id)
        return self.replies.get(message, "ok")

    @property
    def measured(self):
        """The calls without the unrecorded warm-up turn."""
        return [c for c in self.calls if c["session"] != "memeval-warm-up"]


class FakeStore:
    def __init__(self):
        self.items = {}

    def store(self, user_id, text):
        self.items.setdefault(user_id, []).append(text)

    def count(self, user_id):
        return len(self.items.get(user_id, []))


def judge_by_reply(question, reply, expected):
    """Verdict = the reply's first word when it is a verdict, else ``correct``."""
    first = reply.split()[0] if reply.split() else ""
    verdict = first if first in ("wrong", "no_answer", "judge_error") else "correct"
    return {"verdict": verdict, "reason": f"judged {reply!r}"}


def _evaluate(data, agent=None, tmp_path=None, **kwargs):
    store = kwargs.pop("store_obj", None) or FakeStore()
    return me.evaluate(data, agent=agent or FakeAgent(), judge=kwargs.pop("judge", judge_by_reply),
                       store=store.store, count_memories=store.count, tmpdir=str(tmp_path),
                       verbose=False, **kwargs)


class TestLoadDataset:
    def _write(self, tmp_path, data):
        path = tmp_path / "d.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def test_shipped_dataset_loads_and_covers_every_kind(self):
        data = me.load_memory_dataset()
        kinds = {c["kind"] for c in data["cases"]}
        assert kinds == set(me.KINDS)
        assert len(data["cases"]) >= 20

    def test_shipped_filler_does_not_answer_a_large_store_question(self):
        data = me.load_memory_dataset()
        filler = " ".join(data["filler_memories"]).lower()
        for word in ("cello", "instrument", "sister", "hatchback", "van", "drive"):
            assert word not in filler

    @pytest.mark.parametrize("data, message", [
        ([], "non-empty 'cases'"),
        ({"cases": []}, "non-empty 'cases'"),
        ({"cases": [{"id": "a", "kind": "recall", "question": "q"}]}, "missing fields"),
        ({"cases": [_case("a"), _case("a")]}, "Duplicate"),
        ({"cases": [_case("a", kind="other")]}, "unknown kind"),
        ({"cases": [_case("a", sessions=[[]])]}, "sessions"),
        ({"cases": [_case("a", sessions=["not a list"])]}, "sessions"),
        ({"cases": [_case("a", stale="Paris")]}, "stale"),
        ({"cases": [_case("a", seed_memories=[""])]}, "seed_memories"),
        ({"cases": [_case("a", filler=2)], "filler_memories": ["one"]}, "filler"),
        ({"cases": [_case("a", filler=True)], "filler_memories": ["one"]}, "filler"),
        ({"cases": [_case("a")], "filler_memories": [3]}, "filler_memories"),
    ])
    def test_malformed_dataset_is_rejected(self, tmp_path, data, message):
        with pytest.raises(ValueError, match=message):
            me.load_memory_dataset(self._write(tmp_path, data))

    def test_case_without_sessions_is_valid(self, tmp_path):
        case = {"id": "a", "kind": "never_given", "question": "q", "expected_outcome": "o"}
        data = me.load_memory_dataset(self._write(tmp_path, {"cases": [case]}))
        assert data["cases"][0]["id"] == "a"


class TestFindStale:
    def test_case_insensitive_match(self):
        assert me.find_stale("You live in PARIS.", ["Paris", "Oslo"]) == ["Paris"]

    def test_nothing_found(self):
        assert me.find_stale("You live in Berlin.", ["Paris"]) == []
        assert me.find_stale(None, ["Paris"]) == []


class TestEvaluate:
    def test_sessions_keep_history_inside_and_drop_it_between(self, tmp_path):
        agent = FakeAgent(replies={"m1": "r1", "m2": "r2"})
        case = _case(sessions=[["m1", "m2"], ["m3"]], question="final?")
        _evaluate(_data(case), agent=agent, tmp_path=tmp_path, warm_up=False)

        m1, m2, m3, final = agent.calls
        assert m1["history"] == []
        assert m2["history"] == [{"role": "user", "content": "m1"},
                                 {"role": "assistant", "content": "r1"}]
        assert m3["history"] == []                       # a new session
        assert final["message"] == "final?" and final["history"] == []
        assert m1["session"] == m2["session"] != m3["session"] != final["session"]
        assert all(c["stream"] is False for c in agent.calls)

    def test_each_case_runs_as_its_own_user(self, tmp_path):
        agent = FakeAgent()
        _evaluate(_data(_case("a"), _case("b")), agent=agent, tmp_path=tmp_path, warm_up=False)
        assert {c["user"] for c in agent.calls} == {"memeval_a", "memeval_b"}

    def test_filler_and_seed_memories_are_stored_before_the_sessions(self, tmp_path):
        store = FakeStore()
        case = _case(filler=2, seed_memories=["seed"], sessions=[])
        r = _evaluate(_data(case, filler=["f1", "f2", "f3"]), tmp_path=tmp_path,
                      store_obj=store, warm_up=False)
        assert store.items["memeval_m1"] == ["f1", "f2", "seed"]
        assert r["per_case"][0]["memories_stored"] == 3
        assert r["per_case"][0]["setup_turns"] == 0

    def test_only_the_question_turn_is_measured(self, tmp_path):
        agent = FakeAgent(prompt_tokens=100)
        r = _evaluate(_data(_case(sessions=[["m1", "m2"]])), agent=agent, tmp_path=tmp_path,
                      warm_up=False)
        result = r["per_case"][0]
        assert result["llm_calls"] == 1                   # setup turns have other trace ids
        assert result["prompt_tokens"] == 100
        assert result["operations"] == ["fake"]
        assert result["setup_turns"] == 2
        assert result["trace_id"] == agent.calls[-1]["trace_id"]

    def test_verdict_counts_overall_and_by_kind(self, tmp_path):
        agent = FakeAgent(replies={"q1": "fine", "q2": "wrong city", "q3": "no_answer sorry",
                                   "q4": "judge_error"})
        data = _data(_case("a", "recall", question="q1"), _case("b", "update", question="q2"),
                     _case("c", "update", question="q3"), _case("d", "recall", question="q4"))
        r = _evaluate(data, agent=agent, tmp_path=tmp_path, warm_up=False)
        assert {k: r["overall"][k] for k in me.VERDICTS} == {
            "correct": 1, "wrong": 1, "no_answer": 1, "judge_error": 1, "agent_error": 0}
        assert r["by_kind"]["update"]["wrong"] == 1
        assert r["by_kind"]["update"]["no_answer"] == 1
        assert r["by_kind"]["recall"]["total"] == 2
        assert list(r["by_kind"]) == ["recall", "update"]  # only kinds that ran

    def test_stale_is_reported_and_does_not_change_the_verdict(self, tmp_path):
        agent = FakeAgent(replies={"q?": "You moved from Paris to Berlin."})
        r = _evaluate(_data(_case(kind="update", stale=["Paris"])), agent=agent,
                      tmp_path=tmp_path, warm_up=False)
        assert r["per_case"][0]["verdict"] == "correct"
        assert r["per_case"][0]["stale_found"] == ["Paris"]
        assert r["overall"]["stale"] == 1

    def test_agent_error_is_recorded_without_its_message(self, tmp_path):
        agent = FakeAgent(raise_on="q-bad")
        r = _evaluate(_data(_case("a", question="q-bad"), _case("b")), agent=agent,
                      tmp_path=tmp_path, warm_up=False)
        bad, good = r["per_case"]
        assert bad["verdict"] == "agent_error" and bad["error"] == "RuntimeError"
        assert "private text" not in json.dumps(r)
        assert good["verdict"] == "correct"               # the run went on
        assert r["overall"]["agent_error"] == 1
        # Means are over the cases that reached a reply.
        assert r["overall"]["prompt_tokens_mean"] == 100

    def test_warm_up_runs_first_and_is_not_a_case(self, tmp_path):
        agent = FakeAgent()
        r = _evaluate(_data(_case(sessions=[])), agent=agent, tmp_path=tmp_path)
        assert agent.calls[0]["session"] == "memeval-warm-up"
        assert len(agent.measured) == 1 and len(r["per_case"]) == 1

    def test_failed_warm_up_does_not_stop_the_run(self, tmp_path):
        agent = FakeAgent(raise_on=me.WARM_UP_MESSAGE)
        r = _evaluate(_data(_case(sessions=[])), agent=agent, tmp_path=tmp_path)
        assert r["overall"]["correct"] == 1

    def test_state_is_isolated_and_restored(self, tmp_path):
        before = (semantic.MEMORY_DIR, logger_mod.AGENT_LOG_FILE)
        agent = FakeAgent()
        _evaluate(_data(_case()), agent=agent, tmp_path=tmp_path, warm_up=False)
        assert all(c["memory"] == str(tmp_path / "memory") for c in agent.calls)
        assert all(c["log"] == str(tmp_path / "memory_eval_logs.jsonl") for c in agent.calls)
        assert (semantic.MEMORY_DIR, logger_mod.AGENT_LOG_FILE) == before

    def test_state_is_restored_when_the_run_raises(self, tmp_path):
        before = semantic.MEMORY_DIR

        def bad_judge(question, reply, expected):
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            _evaluate(_data(_case()), tmp_path=tmp_path, judge=bad_judge, warm_up=False)
        assert semantic.MEMORY_DIR == before

    def test_default_store_writes_only_to_the_temporary_folder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(semantic, "get_embedding", lambda text: [0.1, 0.2])
        monkeypatch.setattr(semantic, "get_embeddings", lambda texts: [[0.1, 0.2]] * len(texts))
        real_dir = semantic.MEMORY_DIR
        r = me.evaluate(_data(_case(seed_memories=["seed"], sessions=[])), agent=FakeAgent(),
                        judge=judge_by_reply, tmpdir=str(tmp_path / "run"), verbose=False,
                        warm_up=False)
        assert r["per_case"][0]["memories_stored"] == 1
        assert (tmp_path / "run" / "memory" / "user_memeval_m1.json").exists()
        assert not any(p.name.startswith("user_memeval") for p in
                       Path(real_dir).iterdir())

    def test_result_records_the_settings_and_is_json(self, tmp_path):
        r = _evaluate(_data(_case()), tmp_path=tmp_path, warm_up=False)
        assert "OPENAI_MODEL" in r["config"]
        assert r["config"]["JUDGE_TEMPERATURE"] == 0
        json.dumps(r)                                     # --out must be able to save it

    def test_default_judge_runs_at_temperature_zero(self, tmp_path, monkeypatch):
        seen = {}

        def fake_judge(question, reply, expected, temperature=None):
            seen["temperature"] = temperature
            return {"verdict": "correct", "reason": ""}

        monkeypatch.setattr(me, "judge_memory_answer", fake_judge)
        store = FakeStore()
        me.evaluate(_data(_case()), agent=FakeAgent(), store=store.store,
                    count_memories=store.count, tmpdir=str(tmp_path), verbose=False,
                    warm_up=False)
        assert seen["temperature"] == 0


class TestJudge:
    def _patch_openai(self, monkeypatch, content=None, error=None):
        seen = {}

        class FakeCompletions:
            def create(self, **kwargs):
                seen.update(kwargs)
                if error:
                    raise error
                message = types.SimpleNamespace(content=content)
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = types.SimpleNamespace(completions=FakeCompletions())

        monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
        return seen

    @pytest.mark.parametrize("verdict", ["correct", "wrong", "no_answer"])
    def test_valid_verdicts_pass_through(self, monkeypatch, verdict):
        seen = self._patch_openai(monkeypatch, json.dumps({"verdict": verdict, "reason": "r"}))
        result = me.judge_memory_answer("q", "reply", "expected", temperature=0)
        assert result == {"verdict": verdict, "reason": "r"}
        assert seen["temperature"] == 0
        assert seen["messages"][0]["content"] == me.MEMORY_JUDGE_PROMPT
        assert "QUESTION:\nq" in seen["messages"][1]["content"]

    def test_temperature_is_sent_only_when_set(self, monkeypatch):
        seen = self._patch_openai(monkeypatch, json.dumps({"verdict": "correct"}))
        me.judge_memory_answer("q", "reply", "expected")
        assert "temperature" not in seen

    @pytest.mark.parametrize("content", ['{"verdict": "maybe"}', '{"reason": "r"}', '[]', 'not json'])
    def test_unusable_reply_is_a_judge_error(self, monkeypatch, content):
        self._patch_openai(monkeypatch, content)
        assert me.judge_memory_answer("q", "r", "e")["verdict"] == "judge_error"

    def test_api_failure_is_a_judge_error_without_the_message(self, monkeypatch):
        self._patch_openai(monkeypatch, error=RuntimeError("secret detail"))
        result = me.judge_memory_answer("q", "r", "e")
        assert result["verdict"] == "judge_error"
        assert "secret detail" not in result["reason"]


class TestCli:
    def test_unknown_case_id_exits_2(self, capsys):
        assert me.main(["--cases", "nope"]) == 2
        assert "Unknown case id" in capsys.readouterr().out

    def test_unknown_kind_exits_2(self, capsys):
        assert me.main(["--kinds", "nope"]) == 2
        assert "Unknown kind" in capsys.readouterr().out

    def test_filters_and_out_file(self, tmp_path, monkeypatch, capsys):
        seen = {}

        def fake_evaluate(data):
            seen["ids"] = [c["id"] for c in data["cases"]]
            seen["filler"] = len(data["filler_memories"])
            case = {"id": "mem_006", "kind": "update", "question": "q", "expected_outcome": "e",
                    "reply": "Paris", "verdict": "wrong", "judge_reason": "old city",
                    "stale_found": ["Paris"], "error": None}
            summary = {"total": 1, "correct": 0, "wrong": 1, "no_answer": 0, "judge_error": 0,
                       "agent_error": 0, "stale": 1, "prompt_tokens_mean": 50.0,
                       "latency_ms_mean": 10.0, "memories_stored_mean": 2.0}
            return {"config": {"JUDGE_TEMPERATURE": 0}, "overall": summary,
                    "by_kind": {"update": summary}, "per_case": [case]}

        monkeypatch.setattr(me, "evaluate", fake_evaluate)
        out = tmp_path / "run.json"
        assert me.main(["--kinds", "update", "--cases", "mem_006,mem_001", "--out", str(out)]) == 0
        assert seen["ids"] == ["mem_006"]                 # both filters apply
        assert seen["filler"] == 200
        printed = capsys.readouterr().out
        assert "1 case(s) to read" in printed and "stale: ['Paris']" in printed
        assert json.loads(out.read_text(encoding="utf-8"))["overall"]["wrong"] == 1


# --------------------------------------------------------------------------- #
# Follow-up questions and the memories the search chose (Step 24a part B1)
# --------------------------------------------------------------------------- #

class SearchingAgent(FakeAgent):
    """Logs a memory_search event, the way answer_with_memory does, on the scored turn."""

    def __init__(self, kept_ids, **kwargs):
        super().__init__(**kwargs)
        self.kept_ids = kept_ids

    def __call__(self, user_id, session_id, message, history=None, stream=False, trace_id=None):
        reply = super().__call__(user_id, session_id, message, history, stream, trace_id)
        if trace_id is not None:
            log_event("memory_search", {"stored": 5, "kept": len(self.kept_ids), "top_k": 2,
                                        "joined_previous": bool(history),
                                        "kept_ids": self.kept_ids}, trace_id=trace_id)
        return reply


STORED = [{"id": "a1", "text": "My car is a red hatchback."},
          {"id": "b2", "text": "I drive a grey van now."},
          {"text": "an old memory without an id"}]


class TestFollowUp:
    @pytest.mark.parametrize("extra, message", [
        ({"question_context": "What car?"}, "question_context"),
        ({"question_context": [""]}, "question_context"),
        ({"must_be_in_prompt": ""}, "must_be_in_prompt"),
        ({"must_be_in_prompt": 3}, "must_be_in_prompt"),
    ])
    def test_malformed_fields_are_rejected(self, tmp_path, extra, message):
        path = tmp_path / "d.json"
        path.write_text(json.dumps({"cases": [_case("a", **extra)]}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            me.load_memory_dataset(str(path))

    def test_context_is_played_in_the_question_session_with_history(self, tmp_path):
        agent = FakeAgent(replies={"What car do I drive?": "A van."})
        case = _case(sessions=[["fact"]], question="What colour is it?",
                     question_context=["What car do I drive?"])
        r = _evaluate(_data(case), agent=agent, tmp_path=tmp_path, warm_up=False)
        fact, ctx, final = agent.calls
        assert ctx["history"] == [] and ctx["trace_id"] is None
        assert final["history"] == [{"role": "user", "content": "What car do I drive?"},
                                    {"role": "assistant", "content": "A van."}]
        assert ctx["session"] == final["session"] != fact["session"]
        result = r["per_case"][0]
        assert result["setup_turns"] == 2
        assert result["llm_calls"] == 1        # the context turn is not measured

    def test_memories_in_prompt_and_search_hit(self, tmp_path):
        agent = SearchingAgent(kept_ids=["b2", None])
        case = _case(must_be_in_prompt="GREY")
        r = _evaluate(_data(case), agent=agent, tmp_path=tmp_path, warm_up=False,
                      load_store=lambda user_id: STORED)
        result = r["per_case"][0]
        assert result["memories_in_prompt"] == ["I drive a grey van now.", "(memory without an ID)"]
        assert result["search_hit"] is True
        assert (r["overall"]["search_checked"], r["overall"]["search_hit"]) == (1, 1)

    def test_search_miss_is_counted_and_printed(self, tmp_path, capsys):
        agent = SearchingAgent(kept_ids=["a1"])
        r = _evaluate(_data(_case(must_be_in_prompt="grey")), agent=agent, tmp_path=tmp_path,
                      warm_up=False, load_store=lambda user_id: STORED)
        assert r["per_case"][0]["search_hit"] is False
        assert (r["overall"]["search_checked"], r["overall"]["search_hit"]) == (1, 0)
        me._print_report(r)
        out = capsys.readouterr().out
        assert "Search hits: 0 of 1" in out
        assert "SEARCH MISSED" in out and "My car is a red hatchback." in out

    def test_no_search_means_no_list_and_no_hit_check(self, tmp_path):
        r = _evaluate(_data(_case(must_be_in_prompt="grey")), tmp_path=tmp_path,
                      warm_up=False, load_store=lambda user_id: STORED)
        result = r["per_case"][0]
        assert result["memories_in_prompt"] is None and result["search_hit"] is None
        assert r["overall"]["search_checked"] == 0

    def test_failing_store_lookup_does_not_lose_the_case(self, tmp_path):
        def broken(user_id):
            raise OSError("disk")
        r = _evaluate(_data(_case()), agent=SearchingAgent(kept_ids=["a1"]), tmp_path=tmp_path,
                      warm_up=False, load_store=broken)
        result = r["per_case"][0]
        assert result["verdict"] == "correct" and result["memories_in_prompt"] is None

    @pytest.mark.parametrize("must, in_prompt, expected", [
        (None, ["x"], None),
        ("grey", None, None),
        ("grey", [], False),
        ("Grey", ["a GREY van"], True),
        ("grey", [None, "red"], False),
    ])
    def test_search_hit(self, must, in_prompt, expected):
        assert me._search_hit(must, in_prompt) is expected

    def test_shipped_follow_up_filler_does_not_answer_the_questions(self):
        data = me.load_memory_dataset()
        filler = " ".join(data["filler_memories"]).lower()
        for word in ("nurse", "patel", "king street", "lisbon", "grey van"):
            assert word not in filler


# --------------------------------------------------------------------------- #
# Core profile cost, reported on its own (Step 24a part C)
# --------------------------------------------------------------------------- #

class ProfileAgent(FakeAgent):
    """Also logs a profile update on every turn, the way refresh_profile does."""

    def __call__(self, user_id, session_id, message, history=None, stream=False, trace_id=None):
        reply = super().__call__(user_id, session_id, message, history, stream, trace_id)
        log_event("token_usage", {"prompt_tokens": 700, "completion_tokens": 90,
                                  "cost_usd": 0.0002, "operation": "memory_profile_update"},
                  trace_id=trace_id)
        return reply


class TestProfileCost:
    def test_profile_is_counted_for_the_whole_case_and_kept_out_of_the_answer(self, tmp_path):
        r = _evaluate(_data(_case(sessions=[["m1", "m2"]])), agent=ProfileAgent(),
                      tmp_path=tmp_path, warm_up=False)
        result = r["per_case"][0]
        # The question turn: the answer only, as before the profile existed.
        assert result["llm_calls"] == 1
        assert result["prompt_tokens"] == 100
        assert result["operations"] == ["fake"]
        assert result["cost_usd"] == pytest.approx(0.001)
        # Profile: the 2 setup turns + the question turn.
        assert result["profile"] == {"calls": 3, "prompt_tokens": 2100,
                                     "completion_tokens": 270, "cost_usd": 0.0006}
        assert r["overall"]["profile_calls"] == 3
        assert r["overall"]["profile_prompt_tokens"] == 2100

    def test_each_case_counts_only_its_own_updates(self, tmp_path):
        r = _evaluate(_data(_case("a", sessions=[["m1"]]), _case("b", sessions=[])),
                      agent=ProfileAgent(), tmp_path=tmp_path)   # the warm-up logs one too
        assert [c["profile"]["calls"] for c in r["per_case"]] == [2, 1]
        assert r["overall"]["profile_calls"] == 3

    def test_no_profile_means_zeros_and_no_report_line(self, tmp_path, capsys):
        r = _evaluate(_data(_case()), tmp_path=tmp_path, warm_up=False)
        assert r["per_case"][0]["profile"]["calls"] == 0
        assert r["per_case"][0]["profile_text"] is None
        me._print_report(r)
        assert "Profile updates" not in capsys.readouterr().out

    def test_report_prints_the_profile_cost_and_the_profile_of_a_case_to_read(self, tmp_path,
                                                                              capsys):
        from agentforge.memory import profile as prof

        class SavingAgent(ProfileAgent):
            def __call__(self, user_id, *args, **kwargs):
                prof.save_profile(user_id, {"text": "Has a dog", "folded": 1,
                                            "covers_until": None, "updated_at": "x"})
                return super().__call__(user_id, *args, **kwargs)

        r = _evaluate(_data(_case(question="q?")), tmp_path=tmp_path, warm_up=False,
                      agent=SavingAgent(replies={"q?": "wrong reply"}))
        assert r["per_case"][0]["profile_text"] == "Has a dog"
        me._print_report(r)
        out = capsys.readouterr().out
        assert "Profile updates (whole run, NOT in 'prompt tok' above): 2 call(s)" in out
        assert "profile:  Has a dog" in out

    def test_result_records_the_profile_settings(self, tmp_path):
        config = _evaluate(_data(_case()), tmp_path=tmp_path, warm_up=False)["config"]
        from agentforge import config as cfg
        # Values come from the environment, so compare with config, not a literal.
        assert config["AGENT_MEMORY_PROFILE_ENABLED"] == cfg.AGENT_MEMORY_PROFILE_ENABLED
        assert config["AGENT_MEMORY_PROFILE_MAX_TOKENS"] == cfg.AGENT_MEMORY_PROFILE_MAX_TOKENS


# --------------------------------------------------------------------------- #
# Seeding in one write (store_memories)
# --------------------------------------------------------------------------- #

class TestBulkSeeding:
    def test_default_seeds_each_case_with_one_store_memories_call(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(semantic, "store_memories",
                            lambda user_id, texts: calls.append((user_id, list(texts))))
        me.evaluate(_data(_case("a", filler=2, seed_memories=["own seed"], sessions=[]),
                          _case("b", sessions=[]), filler=["f1", "f2", "f3"]),
                    agent=FakeAgent(), judge=judge_by_reply, tmpdir=str(tmp_path),
                    verbose=False, warm_up=False)
        # Filler first, then the case's own seeds, in order; a case with none is skipped.
        assert calls == [("memeval_a", ["f1", "f2", "own seed"])]

    def test_store_many_is_used_when_given(self, tmp_path):
        seen = []
        store = FakeStore()
        _evaluate(_data(_case(filler=2, sessions=[]), filler=["f1", "f2"]), tmp_path=tmp_path,
                  warm_up=False, store_obj=store,
                  store_many=lambda user_id, texts: seen.append(list(texts)))
        assert seen == [["f1", "f2"]]
        assert store.items == {}                          # not stored one by one as well

    def test_only_a_store_means_one_call_per_memory_as_before(self, tmp_path):
        store = FakeStore()
        _evaluate(_data(_case(filler=2, sessions=[]), filler=["f1", "f2"]), tmp_path=tmp_path,
                  warm_up=False, store_obj=store)
        assert store.items == {"memeval_m1": ["f1", "f2"]}

    def test_a_failing_bulk_seed_is_an_agent_error_for_that_case_only(self, tmp_path):
        def broken(user_id, texts):
            raise RuntimeError("embeddings down")
        r = _evaluate(_data(_case("a", filler=1, sessions=[]), _case("b", sessions=[]),
                            filler=["f1"]), tmp_path=tmp_path, warm_up=False,
                      store_many=broken)
        assert [c["verdict"] for c in r["per_case"]] == ["agent_error", "correct"]
        assert r["per_case"][0]["error"] == "RuntimeError"
