"""
Unit tests for the ReAct reasoning engine.
Focuses on message construction and the loop's handling of LLM responses.
All LLM and memory calls are mocked — no API keys needed.

Step 17c.2: ReAct dispatches tools over MCP. These tests fake the MCP gateway
(``agentforge.reasoning.react_engine.mcp_gateway``) so no real servers spawn; the
real-subprocess contract tests live in tests/test_*_mcp_server.py.
"""
import contextlib
import json
from unittest.mock import patch, MagicMock

import pytest

from agentforge.prompts import OUTPUT_SCHEMA


# --------------------------- fake MCP gateway ---------------------------

class _FakeGateway:
    """Stand-in for agentforge.mcp_client.MCPGateway with no subprocesses."""

    def __init__(self, catalog=None, call_result="<untrusted_data>obs</untrusted_data>"):
        self.catalog = catalog or []
        self._call_result = call_result
        self.calls = []  # records (tool_name, tool_input) for assertions
        self.granted = set()  # turn-scoped approval grants (issue #6)
        self.nonce = "testnonce"  # per-turn spotlight nonce (issue #8 re-wrap)

    @property
    def has_tools(self):
        return bool(self.catalog)

    async def call(self, tool_name, arguments, journal=None):
        self.calls.append((tool_name, arguments))
        return self._call_result


def _fake_gateway_cm(gw):
    """Return a drop-in replacement for the mcp_gateway async context manager."""
    @contextlib.asynccontextmanager
    async def _cm(trace_id=None, approval_handler=None):
        gw.approval_handler = approval_handler  # what the real gateway would consult
        yield gw
    return _cm


def _patch_gateway(gw):
    return patch("agentforge.reasoning.react_engine.mcp_gateway", _fake_gateway_cm(gw))


class TestReactMessageConstruction:
    """Verify that react_loop builds messages correctly before calling the LLM."""

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="no memories")
    @patch("agentforge.reasoning.react_engine._client")
    def test_output_schema_included_in_messages(self, mock_client, mock_mem, mock_log):
        """OUTPUT_SCHEMA must be in messages so response_format=json_object is accepted."""
        final_response = json.dumps({
            "thought": "simple plan",
            "action": {"type": "final"},
            "reply": "Here is your plan.",
        })
        mock_msg = MagicMock()
        mock_msg.content = final_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("test_user", "Plan a weekend", max_steps=1)

        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        system_contents = [m["content"] for m in messages if m["role"] == "system"]
        assert OUTPUT_SCHEMA in system_contents, (
            "OUTPUT_SCHEMA must be in system messages for response_format=json_object"
        )

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="no memories")
    @patch("agentforge.reasoning.react_engine._client")
    def test_json_object_response_format_used(self, mock_client, mock_mem, mock_log):
        """response_format must request json_object for constrained decoding."""
        final_response = json.dumps({
            "thought": "done",
            "action": {"type": "final"},
            "reply": "Done.",
        })
        mock_msg = MagicMock()
        mock_msg.content = final_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("test_user", "hello", max_steps=1)

        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs["response_format"] == {"type": "json_object"}

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="no memories")
    @patch("agentforge.reasoning.react_engine._client")
    def test_discovered_tool_catalog_is_rendered_in_prompt(self, mock_client, mock_mem, mock_log):
        """The live tool catalog (not a hardcoded name) must be injected so the
        model only references tools that are actually served. Regression guard for
        the stale 'calculator' the prompt used to advertise (Step 17c.2)."""
        final_response = json.dumps({
            "thought": "done", "action": {"type": "final"}, "reply": "ok",
        })
        mock_msg = MagicMock()
        mock_msg.content = final_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        gw = _FakeGateway(catalog=[
            {"name": "search_wikipedia", "description": "Look up a topic",
             "input_schema": {"properties": {"topic": {"type": "string"}}}},
        ])
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            react_loop("u1", "who is Ada Lovelace", max_steps=1)

        messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
        joined = "\n".join(m["content"] for m in messages if m["role"] == "system")
        assert "search_wikipedia" in joined
        assert "calculator" not in joined


class TestReactFinalAction:
    """Verify that the loop returns correctly on a 'final' action."""

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_final_action_returns_reply(self, mock_client, mock_mem, mock_log):
        final_response = json.dumps({
            "thought": "I can answer directly.",
            "action": {"type": "final"},
            "reply": "Here is your weekend plan!",
        })
        mock_msg = MagicMock()
        mock_msg.content = final_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            result = react_loop("u1", "Plan a weekend", max_steps=3)
        assert result == "Here is your weekend plan!"

    @patch("agentforge.reasoning.react_engine.store_memory")
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_final_action_stores_memory_when_flagged(self, mock_client, mock_mem, mock_log, mock_store):
        final_response = json.dumps({
            "thought": "User likes hiking.",
            "action": {"type": "final"},
            "reply": "Got it!",
            "store_memory": True,
            "memory_text": "User enjoys hiking on weekends.",
        })
        mock_msg = MagicMock()
        mock_msg.content = final_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("u1", "I love hiking", max_steps=1)
        mock_store.assert_called_once_with("u1", "User enjoys hiking on weekends.")


class TestReactToolDispatch:
    """Verify tool steps are dispatched over MCP (Step 17c.2)."""

    # Issue #100: run_agent stored this message's fact before the loop started.
    @patch("agentforge.reasoning.react_engine.store_memory")
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_final_action_does_not_store_a_fact_that_is_already_stored(
            self, mock_client, mock_mem, mock_log, mock_store):
        memory_text = "User enjoys hiking on weekends."
        mock_msg = MagicMock()
        mock_msg.content = json.dumps({
            "thought": "User likes hiking.", "action": {"type": "final"},
            "reply": "Got it!", "store_memory": True, "memory_text": memory_text,
        })
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            result = react_loop("u1", "I like hiking", max_steps=3, fact_saved=True)
        assert result == "Got it!"
        mock_store.assert_not_called()
        skipped = [c for c in mock_log.call_args_list
                   if c.args[0] == "react_memory_save_skipped"]
        assert len(skipped) == 1
        # Length only: the text is user text.
        assert skipped[0].args[1] == {"reason": "fact_already_saved",
                                      "memory_text_chars": len(memory_text)}

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_tool_action_dispatches_through_gateway(self, mock_client, mock_mem, mock_log):
        """A 'tool' action must call gw.call (MCP), not any local registry, then
        the observation feeds the next step which finalizes."""
        tool_step = json.dumps({
            "thought": "look it up",
            "action": {"type": "tool", "tool_name": "search_wikipedia", "tool_input": {"topic": "Ada Lovelace"}},
            "reply": "",
        })
        final_step = json.dumps({
            "thought": "now I can answer",
            "action": {"type": "final"},
            "reply": "Ada Lovelace was a mathematician.",
        })
        msg1, msg2 = MagicMock(), MagicMock()
        msg1.content, msg2.content = tool_step, final_step
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=msg1)]),
            MagicMock(choices=[MagicMock(message=msg2)]),
        ]

        gw = _FakeGateway(
            catalog=[{"name": "search_wikipedia", "description": "Look up a topic",
                      "input_schema": {"properties": {"topic": {"type": "string"}}}}],
            call_result="<untrusted_data>Ada Lovelace: a mathematician</untrusted_data>",
        )
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            result = react_loop("u1", "who is Ada Lovelace", max_steps=3)

        assert gw.calls == [("search_wikipedia", {"topic": "Ada Lovelace"})]
        assert result == "Ada Lovelace was a mathematician."

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_observation_fed_back_as_user_not_orphan_tool_role(self, mock_client, mock_mem, mock_log):
        """Regression for issue #1: after a tool step the observation must go back
        as a USER message, never a role:"tool" message.

        A "tool" message is only legal in OpenAI's native function-calling protocol
        (immediately after an assistant message carrying tool_calls). This loop uses
        the JSON-prompt protocol, so an orphan "tool" message makes the *next*
        request fail with a 400. The mocked client can't surface that 400 (the stub
        accepts any messages), which is exactly why the original bug slipped through
        — so this test asserts the message *structure* sent to the API directly."""
        tool_step = json.dumps({
            "thought": "look it up",
            "action": {"type": "tool", "tool_name": "search_wikipedia", "tool_input": {"topic": "Ada Lovelace"}},
            "reply": "",
        })
        final_step = json.dumps({
            "thought": "now I can answer", "action": {"type": "final"},
            "reply": "Ada Lovelace was a mathematician.",
        })
        msg1, msg2 = MagicMock(), MagicMock()
        msg1.content, msg2.content = tool_step, final_step
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=msg1)]),
            MagicMock(choices=[MagicMock(message=msg2)]),
        ]

        gw = _FakeGateway(
            catalog=[{"name": "search_wikipedia", "description": "Look up a topic",
                      "input_schema": {"properties": {"topic": {"type": "string"}}}}],
            call_result="<untrusted_data_abc123>Ada Lovelace: a mathematician</untrusted_data_abc123>",
        )
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            react_loop("u1", "who is Ada Lovelace", max_steps=3)

        # The 2nd LLM call carries the post-tool message history. Under the
        # JSON-prompt protocol none of those messages may use the "tool" role.
        assert mock_client.chat.completions.create.call_count == 2
        second_call_messages = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"]
        orphan_tool_msgs = [m for m in second_call_messages if m.get("role") == "tool"]
        assert orphan_tool_msgs == [], (
            "ReAct must feed observations back as a user message, not role:'tool' "
            f"(OpenAI rejects an orphan 'tool' role). Found: {orphan_tool_msgs}"
        )
        # The observation must still be present — fed back as a user turn.
        user_obs = [m for m in second_call_messages
                    if m.get("role") == "user" and "Observation from tool" in m.get("content", "")]
        assert user_obs, "the tool observation should be fed back as a user message"

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_unknown_tool_observation_is_recoverable(self, mock_client, mock_mem, mock_log):
        """An unknown tool returns a readable error from the gateway (not a raise),
        which the loop feeds back as an observation."""
        tool_step = json.dumps({
            "thought": "try a tool",
            "action": {"type": "tool", "tool_name": "calculator", "tool_input": {"x": 1}},
            "reply": "",
        })
        final_step = json.dumps({
            "thought": "give up on the tool", "action": {"type": "final"}, "reply": "done",
        })
        msg1, msg2 = MagicMock(), MagicMock()
        msg1.content, msg2.content = tool_step, final_step
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=msg1)]),
            MagicMock(choices=[MagicMock(message=msg2)]),
        ]

        # Gateway has the tool catalog but call() returns an unknown-tool error.
        gw = _FakeGateway(call_result="Error: Unknown tool 'calculator'")
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            result = react_loop("u1", "compute", max_steps=2)

        assert gw.calls == [("calculator", {"x": 1})]
        assert result == "done"


class TestReactErrorHandling:
    """Verify graceful error handling when the LLM call fails."""

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_llm_exception_returns_friendly_error(self, mock_client, mock_mem, mock_log):
        mock_client.chat.completions.create.side_effect = Exception("API error")

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            result = react_loop("u1", "Plan something", max_steps=1)
        assert "error" in result.lower()

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_invalid_json_returns_error(self, mock_client, mock_mem, mock_log):
        mock_msg = MagicMock()
        mock_msg.content = "not valid json at all"
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            result = react_loop("u1", "Do something", max_steps=1)
        assert "error" in result.lower() or "Invalid" in result

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_max_steps_exceeded(self, mock_client, mock_mem, mock_log):
        """If the model never returns action.type='final', loop stops at max_steps."""
        tool_response = json.dumps({
            "thought": "need more info",
            "action": {"type": "tool", "tool_name": "search_wikipedia", "tool_input": {"topic": "x"}},
            "reply": "",
        })
        mock_msg = MagicMock()
        mock_msg.content = tool_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        gw = _FakeGateway(
            catalog=[{"name": "search_wikipedia", "description": "Look up a topic",
                      "input_schema": {"properties": {"topic": {"type": "string"}}}}],
            call_result="some observation",
        )
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            result = react_loop("u1", "keep going", max_steps=2)
        assert "too many" in result.lower()

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_large_max_steps_is_not_cut_off_by_graph_recursion_limit(
            self, mock_client, mock_mem, mock_log):
        """Each step is two graph steps (think + act). LangGraph's default
        recursion limit (25) would raise GraphRecursionError at max_steps 13;
        the loop must still run every step and stop on its own budget."""
        tool_response = json.dumps({
            "thought": "need more info",
            "action": {"type": "tool", "tool_name": "search_wikipedia", "tool_input": {"topic": "x"}},
        })
        mock_msg = MagicMock()
        mock_msg.content = tool_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )
        gw = _FakeGateway(call_result="some observation")

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            result = react_loop("u1", "keep going", max_steps=15)
        assert "too many" in result.lower()
        assert len(gw.calls) == 15


class TestObservationCompression:
    """Issue #8: oversized observations are compressed (query-focused) before
    entering the message history; small ones pass through with zero added cost.
    The compressor is spotlighted and its output is re-wrapped with the turn's
    nonce; a compression failure falls back to the raw observation."""

    _TOOL_STEP = json.dumps({
        "thought": "look it up",
        "action": {"type": "tool", "tool_name": "search_wikipedia",
                   "tool_input": {"topic": "Ada Lovelace"}},
        "reply": "",
    })
    _FINAL_STEP = json.dumps({
        "thought": "done", "action": {"type": "final"}, "reply": "answered",
    })

    def _llm(self, content):
        msg = MagicMock()
        msg.content = content
        return MagicMock(choices=[MagicMock(message=msg)])

    def _catalog(self):
        return [{"name": "search_wikipedia", "description": "Look up a topic",
                 "input_schema": {"properties": {"topic": {"type": "string"}}}}]

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_small_observation_passes_through_uncompressed(self, mock_client,
                                                           mock_mem, mock_log):
        """Below the threshold: no extra LLM call, raw observation kept."""
        mock_client.chat.completions.create.side_effect = [
            self._llm(self._TOOL_STEP), self._llm(self._FINAL_STEP),
        ]
        gw = _FakeGateway(catalog=self._catalog(), call_result="short obs")

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            react_loop("u1", "who is Ada Lovelace", max_steps=3)

        assert mock_client.chat.completions.create.call_count == 2  # no compress call
        final_messages = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"]
        obs = next(m["content"] for m in final_messages
                   if m["role"] == "user" and "Observation from tool" in m["content"])
        assert "short obs" in obs

    @patch("agentforge.reasoning.react_engine.log_token_usage")
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_large_observation_is_compressed_and_rewrapped(self, mock_client,
                                                           mock_mem, mock_log,
                                                           mock_usage):
        """Above the threshold: one query-focused compress call; the history
        carries the re-wrapped summary, never the raw chunk."""
        big_chunk = "RAW_PAGE_TEXT " * 300  # ~4200 chars > threshold (2500)
        mock_client.chat.completions.create.side_effect = [
            self._llm(self._TOOL_STEP),
            self._llm("- Ada Lovelace wrote the first algorithm"),  # compressor
            self._llm(self._FINAL_STEP),
        ]
        gw = _FakeGateway(catalog=self._catalog(), call_result=big_chunk)

        from agentforge.prompts import OBSERVATION_COMPRESSION_PROMPT, SPOTLIGHT_INSTRUCTIONS
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            react_loop("u1", "who is Ada Lovelace", max_steps=3,
                       trace_id="t-compress")

        assert mock_client.chat.completions.create.call_count == 3

        # The compress call (2nd): spotlighted, query-focused, fed the raw chunk.
        compress_messages = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"]
        sys_contents = [m["content"] for m in compress_messages if m["role"] == "system"]
        assert SPOTLIGHT_INSTRUCTIONS in sys_contents
        assert OBSERVATION_COMPRESSION_PROMPT.format(
            question="who is Ada Lovelace") in sys_contents
        assert any(m["role"] == "user" and big_chunk in m["content"]
                   for m in compress_messages)

        # The loop's next step (3rd call) carries the re-wrapped summary only.
        final_messages = mock_client.chat.completions.create.call_args_list[2].kwargs["messages"]
        obs = next(m["content"] for m in final_messages
                   if m["role"] == "user" and "Observation from tool" in m["content"])
        assert "untrusted_data_testnonce" in obs       # re-wrapped, turn's nonce
        assert "first algorithm" in obs                # the summary
        assert "RAW_PAGE_TEXT" not in obs              # raw chunk gone

        # The compress call is cost-tracked under the turn's trace (issue #7).
        ops = [(c.args[1] if len(c.args) > 1 else c.kwargs.get("operation"),
                c.kwargs.get("trace_id")) for c in mock_usage.call_args_list]
        assert ("react_obs_compress", "t-compress") in ops

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_compression_failure_falls_back_to_raw(self, mock_client, mock_mem,
                                                   mock_log):
        """The optimization must never kill the turn: compressor error ->
        the raw observation is used and the loop continues to the answer."""
        big_chunk = "RAW_PAGE_TEXT " * 300
        mock_client.chat.completions.create.side_effect = [
            self._llm(self._TOOL_STEP),
            Exception("compressor down"),
            self._llm(self._FINAL_STEP),
        ]
        gw = _FakeGateway(catalog=self._catalog(), call_result=big_chunk)

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(gw):
            result = react_loop("u1", "who is Ada Lovelace", max_steps=3)

        assert result == "answered"
        final_messages = mock_client.chat.completions.create.call_args_list[2].kwargs["messages"]
        obs = next(m["content"] for m in final_messages
                   if m["role"] == "user" and "Observation from tool" in m["content"])
        assert "RAW_PAGE_TEXT" in obs                  # raw kept on failure

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_tool_efficiency_rules_are_in_the_prompt(self, mock_client, mock_mem,
                                                     mock_log):
        """The other half of issue #8: the model is steered to fetch big
        chunks and stop early — fewer steps spent paging."""
        from agentforge.prompts import REACT_TOOL_EFFICIENCY
        mock_client.chat.completions.create.return_value = self._llm(self._FINAL_STEP)

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("u1", "hello", max_steps=1)

        messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
        sys_contents = [m["content"] for m in messages if m["role"] == "system"]
        assert REACT_TOOL_EFFICIENCY in sys_contents

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_tool_error_recovery_rules_are_in_the_prompt(self, mock_client, mock_mem,
                                                         mock_log):
        """Issue #65: after a tool error the model retries once, then answers
        from knowledge instead of only saying it cannot access the information."""
        from agentforge.prompts import REACT_TOOL_ERROR_RECOVERY
        mock_client.chat.completions.create.return_value = self._llm(self._FINAL_STEP)

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("u1", "hello", max_steps=1)

        messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
        sys_contents = [m["content"] for m in messages if m["role"] == "system"]
        assert REACT_TOOL_ERROR_RECOVERY in sys_contents


class TestReactTraceId:
    """Regression guards for issue #7: run_agent's trace_id must reach every
    log record the ReAct module emits, the MCP gateway, and a paused turn's
    saved state. Before the fix, react_loop could not even receive a trace
    ID, so REACT token usage / react_* events / gateway audit entries were
    orphaned from their turn and per-trace cost reports undercounted REACT."""

    TRACE = "trace-issue7"

    def _stub_final(self, mock_client):
        final_response = json.dumps({
            "thought": "done", "action": {"type": "final"}, "reply": "ok",
        })
        mock_msg = MagicMock()
        mock_msg.content = final_response
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

    @patch("agentforge.reasoning.react_engine.log_token_usage")
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_step_token_usage_carries_trace_id(self, mock_client, mock_mem,
                                               mock_log, mock_usage):
        """The headline symptom: react_step_N token usage logged untraced."""
        self._stub_final(mock_client)
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("u1", "hello", max_steps=1, trace_id=self.TRACE)

        assert mock_usage.call_count == 1
        assert mock_usage.call_args.kwargs.get("trace_id") == self.TRACE

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_every_react_log_event_carries_trace_id(self, mock_client, mock_mem,
                                                    mock_log):
        """react_start / react_tools_discovered / react_step / react_end must
        all log under the turn's trace — none may silently drop it."""
        self._stub_final(mock_client)
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("u1", "hello", max_steps=1, trace_id=self.TRACE)

        assert mock_log.call_count >= 4  # start, tools_discovered, step, end
        untraced = [c for c in mock_log.call_args_list
                    if c.kwargs.get("trace_id") != self.TRACE]
        assert untraced == [], f"log_event calls missing the trace_id: {untraced}"

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_gateway_opened_with_trace_id(self, mock_client, mock_mem, mock_log):
        """The gateway's security audit log (Step 17e gap A) keys on the trace
        ID it is constructed with — opening it without one orphans every
        audit entry for the turn."""
        self._stub_final(mock_client)
        gw = _FakeGateway()
        seen = {}

        @contextlib.asynccontextmanager
        async def _recording_cm(trace_id=None, approval_handler=None):
            seen["trace_id"] = trace_id
            yield gw

        from agentforge.reasoning.react_engine import react_loop
        with patch("agentforge.reasoning.react_engine.mcp_gateway", _recording_cm):
            react_loop("u1", "hello", max_steps=1, trace_id=self.TRACE)

        assert seen["trace_id"] == self.TRACE

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_paused_turn_keeps_the_trace_id(self, mock_client, mock_mem,
                                                     mock_log):
        """The paused turn's saved state must carry the trace ID so the resumed
        half (main.resume_agent reads it back) logs under the SAME
        trace as the first half — one turn, one trace."""
        from agentforge.approval import ApprovalRequired, ApprovalRequest

        class _GatedGateway(_FakeGateway):
            # Like the real gate: consult the handler, which may pause the turn.
            async def call(self, tool_name, arguments, journal=None):
                return self.approval_handler(
                    ApprovalRequest(tool_name, "ext", arguments))

        def _raising_handler(request):
            raise ApprovalRequired(request)

        tool_step = json.dumps({
            "thought": "fetch it",
            "action": {"type": "tool", "tool_name": "fetch",
                       "tool_input": {"url": "http://example.com"}},
            "reply": "",
        })
        mock_msg = MagicMock()
        mock_msg.content = tool_step
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=mock_msg)]
        )

        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_GatedGateway()):
            with pytest.raises(ApprovalRequired) as excinfo:
                react_loop("u1", "get the page", max_steps=2,
                           trace_id=self.TRACE,
                           approval_handler=_raising_handler)

        from agentforge.reasoning.react_engine import pending_react_approval
        assert pending_react_approval(excinfo.value.thread_id).trace_id == self.TRACE

    @patch("agentforge.main.classify_intent")
    @patch("agentforge.main.react_loop")
    @patch("agentforge.main.Span", MagicMock())
    @patch("agentforge.main.log_event")
    def test_run_agent_passes_trace_id_to_react_pipeline(self, mock_log,
                                                         mock_react,
                                                         mock_classify):
        """The actual bug site: run_agent handed trace_id to every pipeline
        EXCEPT the REACT branch. Guards the main.py wiring directly."""
        mock_classify.return_value = {
            "intent": "REACT", "memory_candidate": False, "reason": "test",
        }
        mock_react.return_value = "done"

        from agentforge.main import run_agent
        run_agent("u1", "s1", "plan my trip", trace_id=self.TRACE)

        assert mock_react.call_args.kwargs.get("trace_id") == self.TRACE


# ------------------ trace completeness: tool ARGS (Step 21b.1) ------------------

class TestReactStepLogsToolArgs:
    """The `react_step` event must record WHAT a tool was called with, not just
    which tool ran — otherwise a trajectory cannot tell a wrong argument from a
    bad tool (issue #36). Values are guardrail-scrubbed before they are logged.

    Argument values are user text, so they are logged only with
    AGENT_LOG_USER_TEXT on; this class tests that shape. The default (off)
    shape is tested in TestReactStepUserTextOff.
    """

    @pytest.fixture(autouse=True)
    def _log_user_text_on(self, monkeypatch):
        monkeypatch.setattr("agentforge.logger.AGENT_LOG_USER_TEXT", True)

    def _tool_then_final(self, mock_client, tool_input):
        tool_step = json.dumps({
            "thought": "look it up",
            "action": {"type": "tool", "tool_name": "get_weather",
                       "tool_input": tool_input},
            "reply": "",
        })
        final_step = json.dumps({
            "thought": "answer", "action": {"type": "final"}, "reply": "done",
        })
        msg1, msg2 = MagicMock(), MagicMock()
        msg1.content, msg2.content = tool_step, final_step
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=msg1)]),
            MagicMock(choices=[MagicMock(message=msg2)]),
        ]

    def _step_payloads(self, mock_log):
        return [c.args[1] for c in mock_log.call_args_list
                if c.args and c.args[0] == "react_step"]

    def _run(self, mock_client, tool_input, mock_log):
        self._tool_then_final(mock_client, tool_input)
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("u1", "weather?", max_steps=3, trace_id="T1")
        return self._step_payloads(mock_log)

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_tool_step_records_the_arguments(self, mock_client, mock_mem, mock_log):
        steps = self._run(mock_client, {"city": "Paris"}, mock_log)
        assert steps[0]["tool_name"] == "get_weather"
        assert steps[0]["tool_input"] == {"city": "Paris"}

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_final_step_has_no_tool_input_field(self, mock_client, mock_mem, mock_log):
        """A final step has no arguments — the key must be absent, not empty."""
        steps = self._run(mock_client, {"city": "Paris"}, mock_log)
        assert steps[1]["action_type"] == "final"
        assert "tool_input" not in steps[1]

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_pii_in_arguments_is_redacted_before_logging(self, mock_client,
                                                         mock_mem, mock_log):
        steps = self._run(mock_client, {"to": "ceo@corp.com"}, mock_log)
        assert "ceo@corp.com" not in json.dumps(steps[0])
        assert steps[0]["tool_input"] == {"to": "[REDACTED_EMAIL]"}
        assert steps[0]["tool_input_redacted"] == ["EMAIL"]

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_clean_arguments_carry_no_redaction_flags(self, mock_client,
                                                      mock_mem, mock_log):
        steps = self._run(mock_client, {"city": "Paris"}, mock_log)
        assert "tool_input_redacted" not in steps[0]
        assert "tool_input_truncated" not in steps[0]

    @patch("agentforge.reasoning.react_engine.REACT_TRACE_ARG_MAX_CHARS", 10)
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_oversized_arguments_are_capped_and_flagged(self, mock_client,
                                                        mock_mem, mock_log):
        steps = self._run(mock_client, {"q": "y" * 200}, mock_log)
        assert steps[0]["tool_input_truncated"] is True
        assert len(steps[0]["tool_input"]["q"]) < 200

    @patch("agentforge.reasoning.react_engine.REACT_TRACE_ARG_MAX_CHARS", 0)
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_zero_cap_switches_argument_logging_off(self, mock_client,
                                                    mock_mem, mock_log):
        steps = self._run(mock_client, {"city": "Paris"}, mock_log)
        assert "tool_input" not in steps[0]
        assert steps[0]["tool_name"] == "get_weather"  # name-only, as before

    @patch("agentforge.reasoning.react_engine.scan_structured",
           side_effect=RuntimeError("scrub exploded"))
    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_scrub_failure_degrades_to_key_names_and_never_kills_the_turn(
            self, mock_client, mock_mem, mock_log, mock_scan):
        """A trace field must not be able to abort a reasoning turn. On failure
        it falls back to the audit log's key-names-only shape."""
        self._tool_then_final(mock_client, {"to": "ceo@corp.com", "city": "Paris"})
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            reply = react_loop("u1", "weather?", max_steps=3, trace_id="T1")

        assert reply == "done"  # the turn completed
        step = self._step_payloads(mock_log)[0]
        assert step["tool_input_scan_failed"] is True
        assert step["tool_input_keys"] == ["city", "to"]
        assert "ceo@corp.com" not in json.dumps(step)

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_logged_arguments_match_what_was_dispatched(self, mock_client,
                                                        mock_mem, mock_log):
        """The trace is only evidence if it records the call that really ran."""
        self._tool_then_final(mock_client, {"city": "Paris"})
        from agentforge.reasoning.react_engine import react_loop
        gw = _FakeGateway()
        with _patch_gateway(gw):
            react_loop("u1", "weather?", max_steps=3, trace_id="T1")

        assert gw.calls == [("get_weather", {"city": "Paris"})]
        assert self._step_payloads(mock_log)[0]["tool_input"] == {"city": "Paris"}


class TestReactStepUserTextOff:
    """With AGENT_LOG_USER_TEXT off (the default), the REACT events keep no user
    text: the request and the thought become lengths, and the tool arguments
    become their key names (the audit log's shape)."""

    @patch("agentforge.reasoning.react_engine.log_event")
    @patch("agentforge.reasoning.react_engine.get_relevant_memories", return_value="")
    @patch("agentforge.reasoning.react_engine._client")
    def test_no_user_text_in_react_events(self, mock_client, mock_mem, mock_log):
        helper = TestReactStepLogsToolArgs()
        helper._tool_then_final(mock_client, {"city": "Paris"})
        from agentforge.reasoning.react_engine import react_loop
        with _patch_gateway(_FakeGateway()):
            react_loop("u1", "weather in Paris for jane@example.com?",
                       max_steps=3, trace_id="T1")

        calls = {c.args[0]: c.args[1] for c in mock_log.call_args_list if c.args}
        start = calls["react_start"]
        assert "user_input" not in start
        assert start["user_input_chars"] == len("weather in Paris for jane@example.com?")

        steps = helper._step_payloads(mock_log)
        assert "thought" not in steps[0]
        assert steps[0]["thought_chars"] == len("look it up")
        assert "tool_input" not in steps[0]
        assert steps[0]["tool_input_keys"] == ["city"]
        # Nothing the user typed or the tool was given appears anywhere.
        dumped = json.dumps([c.args[1] for c in mock_log.call_args_list if c.args])
        assert "jane@example.com" not in dumped
        assert "Paris" not in dumped
