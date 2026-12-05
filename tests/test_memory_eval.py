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
