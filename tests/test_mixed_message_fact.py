"""Issue #100: a lasting fact inside a longer message is stored.

"I am planning my week. By the way, I work as a pharmacist." gets the label of
its request (REACT), and the classifier returns the fact in memory_candidate.
run_agent stores that fact for every label except IGNORE, and tells ACT and
REACT, which can also store a fact, so that one fact is not stored twice.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agentforge import guardrail
from agentforge import main as main_mod
from agentforge.approval import ApprovalRequest
from agentforge.main import classify_intent, run_agent

FACT = "I work as a pharmacist."
MESSAGE = "I am planning my week. By the way, I work as a pharmacist."
ACT_REPLY = json.dumps({"reply": "done", "store_memory": False, "memory_text": ""})

# The function each label's pipeline calls, as main.py names it.
PIPELINE = {
    "ACT": "run_llm_with_tools",
    "REACT": "react_loop",
    "DOCS_QA": "answer_from_docs",
    "ANSWER": "answer_with_memory",
    "RESPOND_WITH_MEMORY": "answer_with_memory",
}


@pytest.fixture(autouse=True)
def _guardrails_off(monkeypatch):
    # These tests cover what is stored, not scanning or redaction.
    monkeypatch.setattr("agentforge.main.AGENT_OUTPUT_GUARDRAIL_ENABLED", False)
    monkeypatch.setattr("agentforge.main.guardrail.scan_external_text",
                        lambda *a, **k: guardrail.GuardrailResult(guardrail.Verdict.ALLOW))


def _run(intent, candidate, pipeline_return=None, store_side_effect=None):
    """One run_agent turn with the classifier and the pipeline replaced.
    Returns (reply, store_memory mock, pipeline mock, log_event mock)."""
    if pipeline_return is None:
        pipeline_return = ACT_REPLY if intent == "ACT" else "done"
    classified = {"intent": intent, "memory_candidate": candidate, "reason": "r"}
    with patch.object(main_mod, "classify_intent", return_value=classified), \
         patch.object(main_mod, PIPELINE[intent], return_value=pipeline_return) as pipeline, \
         patch.object(main_mod, "store_memory", side_effect=store_side_effect) as store, \
         patch.object(main_mod, "log_event") as log:
        reply = run_agent("u1", "s1", MESSAGE)
    return reply, store, pipeline, log


def _events(log, name):
    return [c for c in log.call_args_list if c.args[0] == name]


class TestFactIsStoredWithAnotherLabel:
    @pytest.mark.parametrize("intent", sorted(PIPELINE))
    def test_the_fact_is_stored_and_the_request_still_runs(self, intent):
        reply, store, pipeline, log = _run(intent, FACT)
        store.assert_called_once_with("u1", FACT)
        pipeline.assert_called_once()
        assert reply == "done"
        events = _events(log, "intent_fact_saved_with_other_intent")
        assert len(events) == 1
        # Counts only: the fact is user text and must not reach the log.
        assert events[0].args[1] == {"intent": intent, "memory_candidate_chars": len(FACT)}

    @pytest.mark.parametrize("intent", sorted(PIPELINE))
    @pytest.mark.parametrize("candidate", ["", "   ", None, {"job": "pharmacist"}, ["x"]])
    def test_no_usable_candidate_stores_nothing(self, intent, candidate):
        _, store, pipeline, log = _run(intent, candidate)
        store.assert_not_called()
        pipeline.assert_called_once()
        assert not _events(log, "intent_fact_saved_with_other_intent")

    def test_ignore_never_stores(self):
        classified = {"intent": "IGNORE", "memory_candidate": FACT, "reason": "r"}
        with patch.object(main_mod, "classify_intent", return_value=classified), \
             patch.object(main_mod, "store_memory") as store:
            run_agent("u1", "s1", "thanks")
        store.assert_not_called()

    def test_remember_is_unchanged(self):
        classified = {"intent": "REMEMBER", "memory_candidate": FACT, "reason": "r"}
        with patch.object(main_mod, "classify_intent", return_value=classified), \
             patch.object(main_mod, "store_memory") as store, \
             patch.object(main_mod, "log_event") as log:
            reply = run_agent("u1", "s1", FACT)
        store.assert_called_once_with("u1", FACT)
        assert "remember" in reply.lower()
        assert not _events(log, "intent_fact_saved_with_other_intent")

    def test_a_failed_save_does_not_end_the_turn(self):
        reply, store, pipeline, log = _run("REACT", FACT,
                                           store_side_effect=RuntimeError("secret detail"))
        assert reply == "done"
        # The loop may still store the fact itself.
        assert pipeline.call_args.kwargs["fact_saved"] is False
        events = _events(log, "intent_fact_save_failed")
        assert len(events) == 1
        assert events[0].args[1] == {"intent": "REACT", "error": "RuntimeError"}


class TestNoSecondSave:
    def test_act_does_not_store_its_own_fact_after_the_classifier_fact(self):
        payload = json.dumps({"reply": "done", "store_memory": True,
                              "memory_text": "User is a pharmacist."})
        _, store, pipeline, log = _run("ACT", FACT, pipeline_return=payload)
        store.assert_called_once_with("u1", FACT)
        assert pipeline.call_args.kwargs["fact_saved"] is True
        skipped = _events(log, "act_memory_save_skipped")
        assert len(skipped) == 1
        assert skipped[0].args[1] == {"reason": "fact_already_saved",
                                      "memory_text_chars": len("User is a pharmacist.")}

    def test_act_still_stores_its_own_fact_without_a_candidate(self):
        payload = json.dumps({"reply": "done", "store_memory": True,
                              "memory_text": "User is a pharmacist."})
        _, store, pipeline, _ = _run("ACT", "", pipeline_return=payload)
        store.assert_called_once_with("u1", "User is a pharmacist.")
        assert pipeline.call_args.kwargs["fact_saved"] is False

    @pytest.mark.parametrize("candidate, expected", [(FACT, True), ("", False)])
    def test_react_is_told_whether_the_fact_is_stored(self, candidate, expected):
        _, _, pipeline, _ = _run("REACT", candidate)
        assert pipeline.call_args.kwargs["fact_saved"] is expected

    @staticmethod
    def _pending_act(values):
        from agentforge.hitl_graph import PendingApproval
        return PendingApproval(
            thread_id="act-t1", pipeline="act",
            request=ApprovalRequest("fetch", "ext", {"url": "http://x.com"}),
            user_id="u1", trace_id="tid1", values=values)

    # {} is a turn that was paused before this change: no such key in its state.
    @pytest.mark.parametrize("values, stored", [({"fact_saved": True}, False),
                                                ({"fact_saved": False}, True),
                                                ({}, True)])
    def test_a_resumed_act_turn_reads_the_value_from_the_saved_state(self, values, stored):
        payload = json.dumps({"reply": "hi", "store_memory": True, "memory_text": "likes Greece"})
        with patch.object(main_mod, "pending_approval", return_value=self._pending_act(values)), \
             patch.object(main_mod, "resume_tool_loop", return_value=payload), \
             patch.object(main_mod, "store_memory") as store, \
             patch.object(main_mod, "log_event"):
            assert main_mod.resume_agent("act-t1", True) == "hi"
        assert store.call_count == (1 if stored else 0)


class TestSavedGraphState:
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    def test_react_state_keeps_the_value(self, _mem, _log):
        from agentforge.reasoning.react_engine import build_react_input
        gw = SimpleNamespace(catalog=[])
        assert build_react_input("u1", "q", gw, fact_saved=True)["fact_saved"] is True
        # The supervisor's research worker passes nothing: its loop saves as before.
        assert build_react_input("u1", "q", gw)["fact_saved"] is False

    @pytest.mark.parametrize("kwargs, expected", [({"fact_saved": True}, True), ({}, False)])
    @patch("agentforge.tools.get_relevant_memories", return_value="")
    def test_act_state_keeps_the_value(self, _mem, kwargs, expected):
        from agentforge import tools
        seen = {}

        async def fake_run_act(initial, thread_id, gw, trace_id):
            seen.update(initial)
            return "{}"

        class _Gateway:
            async def __aenter__(self):
                return SimpleNamespace()

            async def __aexit__(self, *exc):
                return False

        with patch.object(tools, "mcp_gateway", return_value=_Gateway()), \
             patch.object(tools, "_run_act", fake_run_act), \
             patch.object(tools, "log_event"):
            tools.run_llm_with_tools("u1", "weather?", **kwargs)
        assert seen["fact_saved"] is expected


def _classifier_reply(payload):
    message = MagicMock()
    message.content = json.dumps(payload)
    return MagicMock(choices=[MagicMock(message=message)])


class TestClassifierSide:
    @pytest.mark.parametrize("message", [
        "Can you give an example? I am a beginner.",
        "I am a beginner. Can you give an example?",
    ])
    @patch("agentforge.main._client")
    def test_a_message_that_also_asks_keeps_its_label(self, mock_client, message):
        # It must reach a pipeline that answers; run_agent stores its fact.
        mock_client.chat.completions.create.return_value = _classifier_reply(
            {"memory_candidate": "I am a beginner.", "intent": "RESPOND_WITH_MEMORY",
             "reason": "r"})
        result = classify_intent(message)
        assert result["intent"] == "RESPOND_WITH_MEMORY"
        assert result["memory_candidate"] == "I am a beginner."
