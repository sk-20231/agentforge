"""Issue #100: fact extraction for mixed messages (AGENT_FACT_EXTRACTION_ENABLED).

For some messages that ask for something AND state a lasting fact, the
classifier returns no memory_candidate. With the setting on, run_agent makes
one extra small call that looks for the fact. Off (the default), nothing
changes and no call is made.
"""
import json
from unittest.mock import MagicMock, patch

import pytest

from agentforge import config
from agentforge import guardrail
from agentforge import main as main_mod
from agentforge.main import run_agent
from agentforge.memory import fact_extraction
from agentforge.memory.fact_extraction import extract_lasting_fact, mentions_the_user
from agentforge.prompts import FACT_EXTRACTION_PROMPT

MESSAGE = "Explain what a pension is. I am 58 and I retire in a few years."
STATEMENT = "I am 58 and I retire in a few years."
FACT = "I am 58 years old."
ACT_REPLY = json.dumps({"reply": "done", "store_memory": False, "memory_text": ""})

PIPELINE = {
    "ACT": "run_llm_with_tools",
    "REACT": "react_loop",
    "DOCS_QA": "answer_from_docs",
    "ANSWER": "answer_with_memory",
    "RESPOND_WITH_MEMORY": "answer_with_memory",
}


def _reply(content):
    message = MagicMock()
    message.content = content if isinstance(content, str) else json.dumps(content)
    return MagicMock(choices=[MagicMock(message=message)])


def _extract(content, message=MESSAGE, side_effect=None):
    """One extract_lasting_fact call with the model replaced.
    Returns (fact, client mock, log_event mock)."""
    client = MagicMock()
    if side_effect is not None:
        client.chat.completions.create.side_effect = side_effect
    else:
        client.chat.completions.create.return_value = _reply(content)
    with patch.object(fact_extraction, "_client", client), \
         patch.object(fact_extraction, "log_event") as log, \
         patch.object(fact_extraction, "log_token_usage"):
        fact = extract_lasting_fact(message, trace_id="t1")
    return fact, client, log


def _outcome(log):
    assert log.call_count == 1
    name, payload = log.call_args.args[:2]
    assert name == "fact_extraction"
    return payload


class TestMentionsTheUser:
    @pytest.mark.parametrize("text", [
        "I am a nurse", "i'm vegan", "Im vegan", "What about my dog?", "We moved last year",
        "It belongs to me", "Our flat is small", "That one is mine", "Tell us more",
    ])
    def test_a_first_person_word_is_found(self, text):
        assert mentions_the_user(text) is True

    @pytest.mark.parametrize("text", [
        "what's the weather in Lima", "who is Ada Lovelace", "Explain inflation", "",
        "Compare Miami and Weimar", None, 42,
    ])
    def test_no_first_person_word(self, text):
        assert mentions_the_user(text) is False


class TestExtractLastingFact:
    def test_the_fact_is_returned(self):
        fact, client, log = _extract({"statement": STATEMENT, "fact": FACT})
        assert fact == FACT
        assert _outcome(log) == {"outcome": "fact_found", "user_input_chars": len(MESSAGE),
                                 "fact_chars": len(FACT)}
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["temperature"] == 0
        assert kwargs["response_format"] == {"type": "json_object"}
        system, user = kwargs["messages"]
        assert system == {"role": "system", "content": FACT_EXTRACTION_PROMPT}
        # The message is wrapped as data, with a fresh marker.
        assert MESSAGE in user["content"]
        assert user["content"].lstrip().startswith("<untrusted_data_")

    def test_no_first_person_word_makes_no_call(self):
        fact, client, log = _extract({"statement": "x", "fact": "y"},
                                     message="what's the weather in Lima")
        assert fact == ""
        client.chat.completions.create.assert_not_called()
        assert _outcome(log)["outcome"] == "skipped_no_first_person"

    @pytest.mark.parametrize("statement", [
        "i am 58 and i retire in a few years",        # case and punctuation differ
        "I am 58  and I retire\nin a few years.",     # white space differs
        '"I am 58 and I retire in a few years."',     # quoted
    ])
    def test_the_copied_words_are_compared_loosely(self, statement):
        fact, _, _ = _extract({"statement": statement, "fact": FACT})
        assert fact == FACT

    @pytest.mark.parametrize("statement", [
        "I am a millionaire.",                         # not in the message
        "I am 58 and I retire next year.",             # changed
        "I am",                                        # too short to prove anything
    ])
    def test_a_statement_that_is_not_in_the_message_saves_nothing(self, statement):
        fact, _, log = _extract({"statement": statement, "fact": "I am a millionaire."})
        assert fact == ""
        assert _outcome(log)["outcome"] == "statement_not_in_message"

    @pytest.mark.parametrize("content", [
        {"statement": "", "fact": ""},
        {"statement": STATEMENT, "fact": "  "},
        {"statement": "", "fact": FACT},
    ])
    def test_an_empty_reply_means_no_fact(self, content):
        fact, _, log = _extract(content)
        assert fact == ""
        assert _outcome(log)["outcome"] == "no_fact"

    @pytest.mark.parametrize("content", [
        {"fact": FACT},                                # no statement key
        {"statement": STATEMENT},                      # no fact key
        {"statement": STATEMENT, "fact": {"age": 58}},
        {"statement": ["x"], "fact": FACT},
        ["not", "an", "object"],
    ])
    def test_a_reply_of_the_wrong_shape_saves_nothing(self, content):
        fact, _, log = _extract(content)
        assert fact == ""
        assert _outcome(log)["outcome"] == "invalid_reply"

    @pytest.mark.parametrize("content", ["not json", "", '{"statement": "cut'])
    def test_a_reply_that_is_not_json_saves_nothing(self, content):
        fact, _, log = _extract(content)
        assert fact == ""
        assert _outcome(log) == {"outcome": "failed", "user_input_chars": len(MESSAGE),
                                 "error": "JSONDecodeError"}

    def test_an_api_error_saves_nothing_and_logs_the_type_only(self):
        fact, _, log = _extract(None, side_effect=RuntimeError(f"bad request: {MESSAGE}"))
        assert fact == ""
        assert _outcome(log) == {"outcome": "failed", "user_input_chars": len(MESSAGE),
                                 "error": "RuntimeError"}

    def test_a_fact_that_is_too_long_saves_nothing(self):
        fact, _, log = _extract({"statement": STATEMENT,
                                 "fact": "x" * (fact_extraction.FACT_MAX_CHARS + 1)})
        assert fact == ""
        assert _outcome(log)["outcome"] == "fact_too_long"

    @pytest.mark.parametrize("content, side_effect", [
        ({"statement": STATEMENT, "fact": FACT}, None),
        ({"statement": "I own a yacht called Secret.", "fact": "I own a yacht called Secret."}, None),
        (None, RuntimeError(MESSAGE)),
    ])
    def test_no_user_text_reaches_the_log(self, content, side_effect):
        _, _, log = _extract(content, side_effect=side_effect)
        logged = json.dumps([c.args for c in log.call_args_list])
        for text in ("58", "retire", "pension", "yacht", "Secret"):
            assert text not in logged


@pytest.fixture
def _guardrails_off(monkeypatch):
    monkeypatch.setattr("agentforge.main.AGENT_OUTPUT_GUARDRAIL_ENABLED", False)
    monkeypatch.setattr("agentforge.main.guardrail.scan_external_text",
                        lambda *a, **k: guardrail.GuardrailResult(guardrail.Verdict.ALLOW))


def _run(intent, candidate, enabled, extracted=FACT, pipeline_return=None, message=MESSAGE):
    """One run_agent turn with the classifier, the extractor and the pipeline
    replaced. Returns (reply, store mock, pipeline mock, extractor mock, log mock)."""
    if pipeline_return is None:
        pipeline_return = ACT_REPLY if intent == "ACT" else "done"
    classified = {"intent": intent, "memory_candidate": candidate, "reason": "r"}
    with patch.object(main_mod, "AGENT_FACT_EXTRACTION_ENABLED", enabled), \
         patch.object(main_mod, "classify_intent", return_value=classified), \
         patch.object(main_mod, "extract_lasting_fact", return_value=extracted) as extractor, \
         patch.object(main_mod, PIPELINE.get(intent, "answer_with_memory"),
                      return_value=pipeline_return) as pipeline, \
         patch.object(main_mod, "store_memory") as store, \
         patch.object(main_mod, "log_event") as log:
        reply = run_agent("u1", "s1", message)
    return reply, store, pipeline, extractor, log


@pytest.mark.usefixtures("_guardrails_off")
class TestRunAgent:
    def test_the_setting_is_off_by_default(self):
        assert config.AGENT_FACT_EXTRACTION_ENABLED is False
        assert main_mod.AGENT_FACT_EXTRACTION_ENABLED is False

    @pytest.mark.parametrize("intent", sorted(PIPELINE))
    def test_off_makes_no_call_and_stores_nothing(self, intent):
        reply, store, pipeline, extractor, _ = _run(intent, "", enabled=False)
        extractor.assert_not_called()
        store.assert_not_called()
        pipeline.assert_called_once()
        assert reply == "done"

    @pytest.mark.parametrize("intent", sorted(PIPELINE))
    @pytest.mark.parametrize("candidate", ["", "   ", None])
    def test_on_stores_the_extracted_fact_and_the_request_still_runs(self, intent, candidate):
        reply, store, pipeline, extractor, log = _run(intent, candidate, enabled=True)
        extractor.assert_called_once()
        assert extractor.call_args.args == (MESSAGE,)
        store.assert_called_once_with("u1", FACT)
        pipeline.assert_called_once()
        assert reply == "done"
        saved = [c for c in log.call_args_list
                 if c.args[0] == "intent_fact_saved_with_other_intent"]
        assert [c.args[1] for c in saved] == [{"intent": intent,
                                               "memory_candidate_chars": len(FACT)}]

    @pytest.mark.parametrize("intent", sorted(PIPELINE))
    def test_on_keeps_the_classifier_fact_and_makes_no_call(self, intent):
        _, store, _, extractor, _ = _run(intent, "I work as a pharmacist.", enabled=True)
        extractor.assert_not_called()
        store.assert_called_once_with("u1", "I work as a pharmacist.")

    @pytest.mark.parametrize("extracted", ["", "   "])
    def test_on_with_no_fact_found_stores_nothing(self, extracted):
        reply, store, pipeline, extractor, _ = _run("ANSWER", "", enabled=True,
                                                    extracted=extracted)
        extractor.assert_called_once()
        store.assert_not_called()
        assert reply == "done"

    def test_ignore_makes_no_call(self):
        _, store, _, extractor, _ = _run("IGNORE", "", enabled=True, message="thanks, my friend")
        extractor.assert_not_called()
        store.assert_not_called()

    def test_remember_makes_no_call(self):
        reply, store, _, extractor, _ = _run("REMEMBER", "I am 58.", enabled=True)
        extractor.assert_not_called()
        store.assert_called_once_with("u1", "I am 58.")
        assert "remember" in reply.lower()

    def test_act_does_not_store_its_own_fact_after_the_extracted_fact(self):
        payload = json.dumps({"reply": "done", "store_memory": True,
                              "memory_text": "User is 58."})
        _, store, pipeline, _, log = _run("ACT", "", enabled=True, pipeline_return=payload)
        store.assert_called_once_with("u1", FACT)
        assert pipeline.call_args.kwargs["fact_saved"] is True
        assert [c for c in log.call_args_list if c.args[0] == "act_memory_save_skipped"]

    @pytest.mark.parametrize("extracted, expected", [(FACT, True), ("", False)])
    def test_react_is_told_whether_the_fact_is_stored(self, extracted, expected):
        _, _, pipeline, _, _ = _run("REACT", "", enabled=True, extracted=extracted)
        assert pipeline.call_args.kwargs["fact_saved"] is expected

    def test_a_message_with_no_first_person_word_reaches_the_extractor_but_not_the_model(self):
        # The first-person check lives in extract_lasting_fact itself.
        client = MagicMock()
        classified = {"intent": "ACT", "memory_candidate": "", "reason": "r"}
        with patch.object(main_mod, "AGENT_FACT_EXTRACTION_ENABLED", True), \
             patch.object(main_mod, "classify_intent", return_value=classified), \
             patch.object(fact_extraction, "_client", client), \
             patch.object(main_mod, "run_llm_with_tools", return_value=ACT_REPLY), \
             patch.object(main_mod, "store_memory") as store:
            assert run_agent("u1", "s1", "what's the weather in Lima") == "done"
        client.chat.completions.create.assert_not_called()
        store.assert_not_called()
