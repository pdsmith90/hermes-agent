"""The cron tool gate: one follow-up turn when an opted-in job's run made no tool call.

A cron run ends on the first text turn with no tool call, whatever it says. On 2026-12-09
paper-trader answered "HOLD — portfolio already at benchmark weights …" in its first turn and
never ran its two logging steps (write_file, then paper-propose.py), so no proposal was recorded
and the executor reported "no proposal today". The job has no report header, so the report gate
could not see it. A job that sets ``require_tool_call`` gets one follow-up turn, in the same
conversation, when the run's messages hold no tool call at all.
"""

import time

import pytest

from tests.cron.test_report_gate import _run

TOOL_CALL = {"id": "call_1", "type": "function",
             "function": {"name": "write_file", "arguments": "{}"}}

PROMPT_ROW = {"role": "user", "content": "decide and log"}
NO_TOOL_MESSAGES = [PROMPT_ROW, {"role": "assistant", "content": "HOLD — nothing new."}]
NO_TOOL = {"final_response": "HOLD — nothing new.", "messages": NO_TOOL_MESSAGES}
LOGGED_MESSAGES = NO_TOOL_MESSAGES + [
    {"role": "user", "content": "TOOL GATE: …"},
    {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    {"role": "assistant", "content": "hold\nlogged: nothing new"},
]
LOGGED = {"final_response": "hold\nlogged: nothing new", "messages": LOGGED_MESSAGES}
REPEATED = {"final_response": "Account data missing; nothing logged.",
            "messages": NO_TOOL_MESSAGES + [
                {"role": "user", "content": "TOOL GATE: …"},
                {"role": "assistant", "content": "Account data missing; nothing logged."}]}


class TestRunJobToolGate:
    JOB = {"id": "tool-gate-job", "name": "paper-trader", "prompt": "decide and log",
           "require_tool_call": True}

    def test_a_run_without_a_tool_call_gets_one_follow_up(self, tmp_path):
        (success, output, final_response, error), agent = _run(tmp_path, self.JOB, [NO_TOOL, LOGGED])
        assert success is True and error is None
        assert agent.run_conversation.call_count == 2
        follow_up = agent.run_conversation.call_args_list[1]
        assert follow_up.kwargs["conversation_history"] == NO_TOOL_MESSAGES
        assert "TOOL GATE" in follow_up.args[0]
        assert final_response == LOGGED["final_response"]
        assert "**Tool gate:** fired (no tool call in the run); the follow-up made 1 tool call(s)" in output
        assert output.index("**Tool gate:**") < output.index("## Prompt")

    def test_a_run_that_made_a_tool_call_is_left_alone(self, tmp_path):
        (success, output, final_response, _), agent = _run(tmp_path, self.JOB, [LOGGED])
        assert success is True
        assert agent.run_conversation.call_count == 1
        assert final_response == LOGGED["final_response"]
        assert "Tool gate" not in output

    def test_a_job_without_the_flag_is_left_alone(self, tmp_path):
        job = {k: v for k, v in self.JOB.items() if k != "require_tool_call"}
        (success, output, final_response, _), agent = _run(tmp_path, job, [NO_TOOL])
        assert success is True
        assert agent.run_conversation.call_count == 1
        assert final_response == NO_TOOL["final_response"]
        assert "Tool gate" not in output

    def test_a_silent_run_is_left_alone(self, tmp_path):
        silent = {"final_response": "[SILENT]", "messages": [PROMPT_ROW, {"role": "assistant", "content": "[SILENT]"}]}
        (success, output, _, _), agent = _run(tmp_path, self.JOB, [silent])
        assert success is True
        assert agent.run_conversation.call_count == 1
        assert "Tool gate" not in output

    def test_a_result_without_messages_cannot_prove_the_absence(self, tmp_path):
        (success, output, _, _), agent = _run(tmp_path, self.JOB, [{"final_response": "HOLD — nothing new."}])
        assert success is True
        assert agent.run_conversation.call_count == 1
        assert "Tool gate" not in output

    def test_an_empty_first_turn_without_a_tool_call_fires(self, tmp_path):
        empty = {"final_response": "", "messages": [PROMPT_ROW, {"role": "assistant", "content": ""}]}
        (success, output, final_response, _), agent = _run(tmp_path, self.JOB, [empty, LOGGED])
        assert success is True
        assert agent.run_conversation.call_count == 2
        assert final_response == LOGGED["final_response"]
        assert "**Tool gate:** fired" in output

    def test_a_follow_up_that_again_makes_no_tool_call_is_delivered_and_flagged(self, tmp_path):
        # The prompt may legitimately call for no tool call (paper-trader's STEP 0: account data
        # missing); the nudge asks the model to repeat its answer then, and that answer stands.
        (success, output, final_response, _), agent = _run(tmp_path, self.JOB, [NO_TOOL, REPEATED])
        assert success is True
        assert agent.run_conversation.call_count == 2
        assert final_response == REPEATED["final_response"]
        assert "the follow-up made no tool call either — its response delivered" in output

    def test_a_failed_follow_up_keeps_the_first_response(self, tmp_path):
        (success, output, final_response, _), _agent = _run(
            tmp_path, self.JOB, [NO_TOOL, RuntimeError("provider down")])
        assert success is True
        assert final_response == NO_TOOL["final_response"]
        assert "the follow-up failed (RuntimeError) — first response kept" in output

    def test_an_empty_follow_up_keeps_the_first_response(self, tmp_path):
        (success, output, final_response, _), agent = _run(
            tmp_path, self.JOB, [NO_TOOL, {"final_response": ""}])
        assert success is True
        assert agent.run_conversation.call_count == 2
        assert final_response == NO_TOOL["final_response"]
        assert "the follow-up returned nothing — first response kept" in output

    @pytest.mark.parametrize("silence", ["[SILENT]", "SILENT"])
    def test_a_silent_follow_up_keeps_the_first_response(self, tmp_path, silence):
        (success, output, final_response, _), _agent = _run(
            tmp_path, self.JOB, [NO_TOOL, {"final_response": silence}])
        assert success is True
        assert final_response == NO_TOOL["final_response"]
        assert "the follow-up answered [SILENT] — first response kept" in output

    def test_a_timed_out_follow_up_keeps_the_first_response(self, tmp_path, monkeypatch):
        monkeypatch.setattr("cron.scheduler._REPORT_GATE_TIMEOUT_S", 0.05)
        responses = iter([NO_TOOL])

        def run_conversation(*_args, **_kwargs):
            try:
                return next(responses)
            except StopIteration:
                time.sleep(0.5)
                return LOGGED

        (success, output, final_response, _), _agent = _run_with(tmp_path, self.JOB, run_conversation)
        assert success is True
        assert final_response == NO_TOOL["final_response"]
        assert "the follow-up timed out after 0s — first response kept" in output

    def test_an_explainer_follow_up_keeps_the_first_response(self, tmp_path):
        # An empty or reasoning-only follow-up comes back with turn_exit_reason set and the
        # "No reply" explainer as its final_response, not failed; the first turn's filter drops it.
        explainer = "⚠️ No reply: the model returned nothing (empty_response_exhausted)."
        responses = iter([NO_TOOL, {"final_response": explainer, "turn_exit_reason": "empty_response_exhausted",
                                    "messages": NO_TOOL_MESSAGES + [{"role": "assistant", "content": ""}]}])
        (success, output, final_response, _), agent = _run_with(
            tmp_path, self.JOB, lambda *a, **k: next(responses), explainer=explainer)
        assert success is True
        assert agent.run_conversation.call_count == 2
        assert final_response == NO_TOOL["final_response"]
        assert "the follow-up returned nothing — first response kept" in output

    def test_an_incomplete_follow_up_keeps_the_first_response(self, tmp_path):
        # e.g. the turn-lease refusal: completed=False, interrupted, no "failed" key
        stopped = {"final_response": "Stopped before this turn started.", "completed": False,
                   "interrupted": True, "messages": NO_TOOL_MESSAGES}
        (success, output, final_response, _), _agent = _run(tmp_path, self.JOB, [NO_TOOL, stopped])
        assert success is True
        assert final_response == NO_TOOL["final_response"]
        assert "the follow-up failed (RuntimeError) — first response kept" in output

    def test_a_declared_failure_is_not_gated(self, tmp_path):
        failure = {"final_response": "[CRON_FAILURE]\naccount data missing",
                   "messages": [PROMPT_ROW, {"role": "assistant", "content": "[CRON_FAILURE]\naccount data missing"}]}
        (_success, _output, _final, _error), agent = _run(tmp_path, self.JOB, [failure, LOGGED])
        assert agent.run_conversation.call_count == 1

    def test_the_report_gate_does_not_run_after_a_tool_gate_timeout(self, tmp_path, monkeypatch):
        # The timed-out follow-up may still be running on the same agent; a second turn on it
        # could meet a refused lease or clear the interrupt that is stopping the first.
        monkeypatch.setattr("cron.scheduler._REPORT_GATE_TIMEOUT_S", 0.05)
        job = dict(self.JOB, report_marker="Paper trade")
        responses = iter([NO_TOOL])

        def run_conversation(*_args, **_kwargs):
            try:
                return next(responses)
            except StopIteration:
                time.sleep(0.5)
                return LOGGED

        (success, output, final_response, _), agent = _run_with(tmp_path, job, run_conversation)
        assert success is True
        assert agent.run_conversation.call_count == 2
        assert final_response == NO_TOOL["final_response"]
        assert "**Report gate:** skipped (marker \"Paper trade\" missing): the tool gate's follow-up timed out" in output

    def test_the_report_gate_continues_from_the_tool_gate_conversation(self, tmp_path):
        job = dict(self.JOB, report_marker="Paper trade")
        report = {"final_response": "Paper trade — hold\nlogged", "messages": LOGGED_MESSAGES}
        (success, output, final_response, _), agent = _run(tmp_path, job, [NO_TOOL, LOGGED, report])
        assert success is True
        assert agent.run_conversation.call_count == 3
        report_nudge = agent.run_conversation.call_args_list[2]
        assert "REPORT GATE" in report_nudge.args[0]
        assert report_nudge.kwargs["conversation_history"] == LOGGED_MESSAGES
        assert final_response == report["final_response"]
        assert "**Tool gate:** fired" in output and "**Report gate:** fired" in output


def _run_with(tmp_path, job, run_conversation, explainer=None):
    """``_run`` with a callable stand-in for ``run_conversation`` instead of a response list.
    ``explainer``: the text AIAgent._format_turn_completion_explanation renders, as the finalizer would."""
    from unittest.mock import MagicMock, patch

    from tests.cron.test_report_gate import _PROVIDER
    from tests.cron.test_scheduler import _run_owned_job

    fake_db = MagicMock()
    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("dotenv.load_dotenv"), \
         patch("hermes_state_registry.acquire", return_value=fake_db), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_PROVIDER), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        agent = MagicMock()
        agent.run_conversation.side_effect = run_conversation
        mock_agent_cls.return_value = agent
        if explainer is not None:
            mock_agent_cls._format_turn_completion_explanation.return_value = explainer
        return _run_owned_job(job, tmp_path, fake_db), agent
