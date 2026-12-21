"""Pure tool-call guardrail primitive tests."""

import json

import pytest

from agent.tool_guardrails import (
    ToolCallGuardrailConfig,
    ToolCallGuardrailController,
    ToolCallSignature,
    canonical_tool_args,
    classify_tool_failure,
)


def test_tool_call_signature_hashes_canonical_nested_unicode_args_without_exposing_raw_args():
    args_a = {
        "z": [{"β": "☤", "a": 1}],
        "a": {"y": 2, "x": "secret-token-value"},
    }
    args_b = {
        "a": {"x": "secret-token-value", "y": 2},
        "z": [{"a": 1, "β": "☤"}],
    }

    assert canonical_tool_args(args_a) == canonical_tool_args(args_b)
    sig_a = ToolCallSignature.from_call("web_search", args_a)
    sig_b = ToolCallSignature.from_call("web_search", args_b)

    assert sig_a == sig_b
    assert len(sig_a.args_hash) == 64
    metadata = sig_a.to_metadata()
    assert metadata == {"tool_name": "web_search", "args_hash": sig_a.args_hash}
    assert "secret-token-value" not in json.dumps(metadata)
    assert "☤" not in json.dumps(metadata)




def test_config_parses_nested_warn_and_hard_stop_thresholds():
    cfg = ToolCallGuardrailConfig.from_mapping(
        {
            "warnings_enabled": False,
            "hard_stop_enabled": True,
            "warn_after": {
                "exact_failure": 3,
                "same_tool_failure": 4,
                "idempotent_no_progress": 5,
            },
            "hard_stop_after": {
                "exact_failure": 6,
                "same_tool_failure": 7,
                "idempotent_no_progress": 8,
            },
        }
    )

    assert cfg.warnings_enabled is False
    assert cfg.hard_stop_enabled is True
    assert cfg.exact_failure_warn_after == 3
    assert cfg.same_tool_failure_warn_after == 4
    assert cfg.no_progress_warn_after == 5
    assert cfg.exact_failure_block_after == 6
    assert cfg.same_tool_failure_halt_after == 7
    assert cfg.no_progress_block_after == 8


def test_gateway_platform_defaults_to_hard_stop_without_changing_interactive_defaults():
    interactive_configs = [
        ToolCallGuardrailConfig.from_mapping({}, platform=platform)
        for platform in ("cli", "tui", "desktop", "acp")
    ]
    telegram_cfg = ToolCallGuardrailConfig.from_mapping({}, platform="telegram")
    cron_cfg = ToolCallGuardrailConfig.from_mapping({}, platform="cron")

    assert all(cfg.hard_stop_enabled is False for cfg in interactive_configs)
    assert telegram_cfg.hard_stop_enabled is True
    assert cron_cfg.hard_stop_enabled is True


def test_non_interactive_hard_stop_can_be_disabled_explicitly():
    cfg = ToolCallGuardrailConfig.from_mapping(
        {"non_interactive_hard_stop_enabled": False},
        platform="telegram",
    )

    assert cfg.hard_stop_enabled is False
    assert cfg.non_interactive_hard_stop_enabled is False


def test_default_repeated_identical_failed_call_warns_then_steers_without_halting():
    controller = ToolCallGuardrailController()
    args = {"query": "same"}

    decisions = []
    for _ in range(5):
        assert controller.before_call("web_search", args).action == "allow"
        decisions.append(
            controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
        )

    assert decisions[0].action == "allow"
    assert [d.action for d in decisions[1:]] == ["warn", "warn", "warn", "warn"]
    assert {d.code for d in decisions[1:]} == {"repeated_exact_failure_warning"}
    # #96247: the 6th identical attempt is not run, it is steered; nothing stops the turn.
    steer = controller.before_call("web_search", args)
    assert (steer.action, steer.code, steer.count) == ("steer", "repeated_exact_failure_steer", 6)
    assert not steer.allows_execution and not steer.should_halt
    assert controller.halt_decision is None


def test_hard_stop_enabled_blocks_repeated_exact_failure_before_next_execution():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            hard_stop_enabled=True,
            exact_failure_warn_after=2,
            exact_failure_block_after=2,
            same_tool_failure_halt_after=99,
        )
    )
    args = {"query": "same"}

    assert controller.before_call("web_search", args).action == "allow"
    first = controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    assert first.action == "allow"

    assert controller.before_call("web_search", args).action == "allow"
    second = controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    assert second.action == "warn"
    assert second.code == "repeated_exact_failure_warning"

    blocked = controller.before_call("web_search", args)
    assert blocked.action == "steer"
    assert blocked.code == "repeated_exact_failure_steer"
    assert blocked.count == 3














def test_skill_read_tools_are_idempotent_and_block_repeated_identical_success_output():
    cases = [
        (
            "skill_view",
            {"name": "gui-agent-ml-operations"},
            '{"success":true,"name":"gui-agent-ml-operations","content":"same"}',
        ),
        (
            "skills_list",
            {"category": "mlops"},
            '{"success":true,"skills":[{"name":"gui-agent-ml-operations"}]}',
        ),
    ]

    for tool_name, args, result in cases:
        controller = ToolCallGuardrailController(
            ToolCallGuardrailConfig(
                hard_stop_enabled=True,
                no_progress_warn_after=2,
                no_progress_block_after=2,
            )
        )

        assert controller.before_call(tool_name, args).action == "allow"
        assert controller.after_call(tool_name, args, result, failed=False).action == "allow"
        assert controller.before_call(tool_name, args).action == "allow"
        warn = controller.after_call(tool_name, args, result, failed=False)
        assert warn.action == "warn"
        assert warn.code == "idempotent_no_progress_warning"

        blocked = controller.before_call(tool_name, args)
        assert blocked.action == "steer"
        assert blocked.code == "idempotent_no_progress_steer"


def test_mutating_or_unknown_tools_are_not_blocked_for_repeated_identical_success_output_by_default():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(no_progress_warn_after=2, no_progress_block_after=2)
    )

    for _ in range(3):
        assert controller.before_call("write_file", {"path": "/tmp/x", "content": "x"}).action == "allow"
        assert controller.after_call("write_file", {"path": "/tmp/x", "content": "x"}, "ok", failed=False).action == "allow"
        assert controller.before_call("custom_tool", {"x": 1}).action == "allow"
        assert controller.after_call("custom_tool", {"x": 1}, "ok", failed=False).action == "allow"


def test_identical_call_streak_steers_any_tool_without_halting():
    # #89069 / #100849 bundle: a model replaying the same SUCCESSFUL
    # terminal/skill_view call with a byte-identical result is not covered by
    # the idempotent_tools no-progress check. The consecutive-identical
    # streak (observe_call) is tool-agnostic; #96247: it steers, never halts.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(no_progress_block_after=5))
    args = {"command": "hermes config get memory.provider"}
    for i in range(1, 5):
        controller.after_call("terminal", args, "local\n", failed=False)
        assert controller.observe_call("terminal", args, "local\n", failed=False).steer is None, f"steered early at {i}"

    controller.after_call("terminal", args, "local\n", failed=False)
    observation = controller.observe_call("terminal", args, "local\n", failed=False)
    steer = observation.steer
    assert steer is not None and not steer.should_halt and controller.halt_decision is None
    assert steer.code == "identical_call_streak_steer"
    assert steer.tool_name == "terminal" and steer.count == 5
    assert "5 times in a row" in observation.notice


def test_a_landed_edit_lets_a_read_refused_as_unchanged_run_again():
    """A read refused as unchanged must run again once a mutation lands: the edit may change
    exactly what it reads (search -> patch -> same search)."""
    controller = ToolCallGuardrailController()
    args, result = {"pattern": "TODO", "path": "src"}, '{"matches": ["src/a.py:1"]}'
    for _ in range(5):
        controller.before_call("search_files", args)
        controller.after_call("search_files", args, result, failed=False)
    assert controller.before_call("search_files", args).action == "steer"
    controller.after_call("patch", {"path": "src/a.py"}, '{"success": true, "diff": "..."}', failed=False)
    assert controller.before_call("search_files", args).allows_execution


def test_identical_call_streak_never_halts_when_hard_stop_disabled_or_for_pollers():
    soft = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=False, no_progress_block_after=2)
    )
    for _ in range(6):
        soft.observe_call("terminal", {"command": "ls"}, "a\nb\n", failed=False)
    assert soft.halt_decision is None  # notice-only in interactive sessions

    hard = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=2)
    )
    for _ in range(6):
        hard.observe_call("process_manage", {"action": "poll", "session_id": "p1"}, "running", failed=False)
    assert hard.halt_decision is None  # an unchanged poll is legitimate progress

    # A changed result resets the streak.
    for i in range(6):
        hard.observe_call("terminal", {"command": "date"}, f"t{i}", failed=False)
    assert hard.halt_decision is None


@pytest.mark.parametrize("tool_name, args", [
    ("terminal", {"command": "check progress"}),
    ("browser_exec", {"code": "page.scroll(); print(page.text())"}),
    ("computer_use", {"action": "scroll", "direction": "down"}),
    ("job_poll", {"id": "j1"}),
    ("delegate_task", {"action": "list"}),
    ("cronjob", {"action": "status", "job_id": "c1"}),
    ("read_file", {"path": "growing.log"}),
    ("read_terminal", {}),
    ("read_window_below", {}),
    ("kanban_show", {"task_id": "t1"}),
    ("tool_search", {"query": "status"}),
])
def test_successful_replay_streak_spares_observation_and_resets_on_any_break(tool_name, args):
    """#137170: changing-output observation never counts; for a state-changing call a failure, a
    different call or a new turn restarts the streak, so only an unbroken replay is blocked."""
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    for i in range(8):
        assert controller.before_call(tool_name, args).allows_execution
        result = json.dumps({"output": f"progress {i}"})
        controller.after_call(tool_name, args, result, failed=False)
        assert controller.observe_call(tool_name, args, result).kind != "identical_success_streak"
    assert controller.halt_decision is None

    comment = {"task_id": "t1", "body": "approved"}

    def replay(n: int) -> None:
        for i in range(n):
            assert controller.before_call("kanban_comment", comment).allows_execution
            controller.after_call("kanban_comment", comment, json.dumps({"ok": True, "comment_id": i}), failed=False)

    for interruption in ("failure", "other_call", "turn"):
        replay(4)
        if interruption == "turn":
            controller.reset_for_turn()
        else:
            other = comment if interruption == "failure" else {"task_id": "t1", "body": "different"}
            controller.before_call("kanban_comment", other)
            controller.after_call("kanban_comment", other, '{"error": "x"}', failed=interruption == "failure")
    replay(5)
    blocked = controller.before_call("kanban_comment", comment)
    assert (blocked.action, blocked.code, blocked.count) == ("steer", "repeated_successful_call_steer", 6)


def test_tool_search_reissued_between_other_searches_is_bounded():
    """#96247: one bridge query re-issued with an unchanged answer between other searches escapes
    the consecutive streak and the cycle detector; the no-progress detector warns and then blocks."""
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    stuck = {"query": "recon outcome variance report"}
    same_hits = json.dumps({"matches": ["mcp__a__recon_outstanding"], "total_available": 17})
    decisions = []
    for i in range(5):
        assert controller.before_call("tool_search", stuck).allows_execution
        decisions.append(controller.after_call("tool_search", stuck, same_hits, failed=False))
        other = {"query": f"recon ledger {i}"}
        controller.before_call("tool_search", other)
        controller.after_call("tool_search", other, json.dumps({"matches": [f"m{i}"]}), failed=False)
    assert decisions[1].code == "idempotent_no_progress_warning"
    blocked = controller.before_call("tool_search", stuck)
    assert (blocked.action, blocked.code) == ("steer", "idempotent_no_progress_steer")






# ── Per-turn runaway-loop caps (Claude Code v2.1.212, Week 29) ──────────────

from agent.tool_guardrails import LoopCapConfig






def test_loop_cap_zero_disables_and_junk_falls_back():
    # 0 is a legitimate "unlimited" value; negatives / junk fall back to default.
    assert LoopCapConfig.from_mapping({"max_web_searches": 0}).max_web_searches == 0
    assert LoopCapConfig.from_mapping({"max_web_searches": -5}).max_web_searches == LoopCapConfig().max_web_searches
    assert LoopCapConfig.from_mapping({"max_subagents": "nope"}).max_subagents == LoopCapConfig().max_subagents


def test_web_search_cap_blocks_after_limit_regardless_of_hard_stop():
    # Loop caps fire even with hard_stop_enabled=False (the per-turn loop
    # detector's flag). Each distinct query avoids the loop detector so we know
    # the block came from the loop cap, not exact-failure repetition.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            hard_stop_enabled=False,
            loop_caps=LoopCapConfig(max_web_searches=3),
        )
    )
    for i in range(3):
        assert controller.before_call("web_search", {"query": f"q{i}"}).action == "allow"
    decision = controller.before_call("web_search", {"query": "q4"})
    assert decision.action == "block"
    assert decision.code == "loop_web_search_cap"
    assert decision.should_halt is True












# ── Legitimate flows must survive hard stops (Teknium, Sep 2026) ────────────
# Hard stops default ON for unattended platforms. These pin the flows that
# must NEVER be cut off there: edit -> re-run loops, diagnostic sweeps of
# distinct red commands, and browser retry-after-action — while the pure
# replay (same call, nothing changed between attempts) is still stopped.

_HARD = lambda: ToolCallGuardrailController(
    ToolCallGuardrailConfig(hard_stop_enabled=True)
)
_PYTEST = {"command": "pytest tests/test_x.py -q"}
_RED = '{"output": "1 failed", "exit_code": 1}'


def _run_red(c, args=_PYTEST):
    assert c.before_call("terminal", args).allows_execution
    return c.after_call("terminal", args, _RED, failed=True)


def test_fix_retest_loop_is_never_hard_stopped():
    c = _HARD()
    for i in range(12):
        d = _run_red(c)
        assert not d.should_halt, f"halted on red run {i + 1}"
        # the model edits between runs — a landed mutation is progress
        c.after_call("patch", {"path": "x.py", "old_string": "a", "new_string": f"b{i}"},
                     '{"success": true, "diff": "..."}', failed=False)
    assert c.halt_decision is None
    assert c.before_call("terminal", _PYTEST).allows_execution


def test_pure_replay_with_no_intervening_change_is_still_blocked():
    c = _HARD()
    for _ in range(5):
        _run_red(c)
    d = c.before_call("terminal", _PYTEST)
    assert d.action == "steer" and d.code == "repeated_exact_failure_steer"


def test_intervening_mutation_resets_the_replay_streak_only_once():
    # 4 reds, one edit, then 4 reds with NO edit: the second run of 4 is a
    # fresh streak, and the 5th unchanged retry after it is blocked.
    c = _HARD()
    for _ in range(4):
        _run_red(c)
    c.after_call("write_file", {"path": "x.py", "content": "y"}, '{"bytes_written": 1}', failed=False)
    for _ in range(5):
        assert c.before_call("terminal", _PYTEST).allows_execution
        c.after_call("terminal", _PYTEST, _RED, failed=True)
    assert c.before_call("terminal", _PYTEST).action == "steer"


def test_distinct_failing_terminal_commands_warn_but_never_halt():
    # A diagnostic sweep: grep with no matches, missing binaries, red builds.
    c = _HARD()
    for i in range(12):
        args = {"command": f"grep -q needle{i} haystack.txt"}
        d = c.after_call("terminal", args, _RED, failed=True)
        assert not d.should_halt, f"same_tool halt on distinct command #{i + 1}"
    assert c.halt_decision is None
    # ...while a non-tolerant tool failing 8 distinct ways still halts.
    c2 = _HARD()
    last = None
    for i in range(8):
        last = c2.after_call("send_message", {"to": f"u{i}"}, '{"error": "no route"}', failed=True)
    assert last.should_halt and last.code == "same_tool_failure_halt"


def test_browser_retry_after_action_is_not_a_replay():
    c = _HARD()
    nav = {"url": "https://example.test/app"}
    for _ in range(8):
        assert c.before_call("browser_navigate", nav).allows_execution
        c.after_call("browser_navigate", nav, '{"error": "timeout"}', failed=True)
        c.after_call("browser_click", {"selector": "#retry"}, '{"ok": true}', failed=False)
    assert c.halt_decision is None


def test_supervised_task_platforms_keep_warning_only_default():
    for platform in ("subagent", "api_server", "cli"):
        cfg = ToolCallGuardrailConfig.from_mapping({}, platform=platform)
        assert cfg.hard_stop_enabled is False, platform
    for platform in ("telegram", "discord", "cron", "kanban"):
        cfg = ToolCallGuardrailConfig.from_mapping({}, platform=platform)
        assert cfg.hard_stop_enabled is True, platform


def test_harness_refusals_are_not_tool_failures_on_either_classifier(tmp_path):
    """Every loop refusal the file tools emit (read dedup block, consecutive-read block,
    repeated-search block) carries `"error"` for the model's benefit -- exactly what the
    substring tests key on. Neither `classify_tool_failure` nor the executor's live seam
    `_detect_tool_failure` may count them, or the cheap refusal feeds the streak that
    fires `repeated_exact_failure_block` over calls that never failed."""
    from agent.display import _detect_tool_failure
    from tools.builtin.files.tool import _dedup_stub_or_block, read_file_tool, search_tool

    target = tmp_path / "responses.ts"
    target.write_text("export const x = 1;\n" * 30, encoding="utf-8")

    task = {"dedup_hits": {}}
    for _ in range(3):
        dedup_block = _dedup_stub_or_block(task, (str(target), 1, 999), str(target))
    consecutive_block = [read_file_tool(str(target), offset=1, limit=5, task_id="t-read") for _ in range(4)][-1]
    search_block = [search_tool("const x", path=str(tmp_path), task_id="t-search") for _ in range(4)][-1]

    for refusal in (dedup_block, consecutive_block, search_block):
        assert json.loads(refusal)["error"].startswith("BLOCKED"), refusal
        assert classify_tool_failure("read_file", refusal) == (False, ""), refusal
        assert _detect_tool_failure("read_file", refusal) == (False, ""), refusal


def test_a_real_tool_error_is_still_a_failure():
    """The exemption is keyed on the marker, not on the word: a body that
    genuinely failed still counts, or the streak that stops a real loop is gone."""
    from agent.display import _detect_tool_failure

    real = '{"error": "ENOENT: no such file"}'
    assert classify_tool_failure("read_file", real)[0] is True
    assert _detect_tool_failure("read_file", real)[0] is True
    # The marker is only honoured as the literal boolean, never as truthy prose.
    assert classify_tool_failure("read_file", '{"error": "x", "guardrail_refusal": "yes"}')[0] is True


def test_identical_streak_ignores_volatile_execution_metadata():
    # execute_code results carry per-call metadata (execution_count, duration_seconds) that
    # changes on every run. Hashing it made each empty replay look "new", so a model re-ran
    # the same empty probe 147 times without the identical-call halt ever firing.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=5)
    )
    args = {"code": "import subprocess\nprint(subprocess.run(['true']).returncode) if False else None"}

    def result(n):
        return json.dumps({
            "status": "success", "output": "", "exit_code": 0, "tool_calls_made": 0,
            "duration_seconds": 1.0 + n / 100,
            "kernel": {"mode": "session", "reused": True, "execution_count": 100 + n, "state_reset": False},
            "stdout_truncated": False, "stdout_bytes_captured": 0,
        })

    for i in range(4):
        assert controller.observe_call("execute_code", args, result(i), failed=False).steer is None, f"steered early at {i}"
    steer = controller.observe_call("execute_code", args, result(4), failed=False).steer
    assert steer is not None, "volatile metadata defeated the identical-call streak"
    assert steer.code == "identical_call_streak_steer"


def test_identical_streak_still_resets_when_real_output_changes():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    args = {"code": "print(1)"}
    for i in range(6):
        out = json.dumps({"status": "success", "output": f"line {i}", "duration_seconds": 1.0,
                          "kernel": {"execution_count": i}})
        controller.observe_call("execute_code", args, out, failed=False)
    assert controller.halt_decision is None, "different real output must not count as a replay"


def test_other_tools_keep_duration_and_execution_count_as_real_output():
    # Only execute_code's known metadata locations are volatile. For any other tool these keys
    # can be the actual answer (e.g. a job-status tool reporting how long a job ran), so results
    # that differ only there are different results and must not form an identical streak.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    args = {"job": "build-42"}
    for i in range(6):
        out = json.dumps({"status": "done", "duration_seconds": 10 + i,
                          "stats": {"execution_count": 100 + i}})
        controller.observe_call("mcp_ci_job_status", args, out, failed=False)
    assert controller.halt_decision is None, "a real change in duration_seconds/execution_count was treated as a replay"


def _fact_rows(contents, counts):
    return [{"fact_id": 5600 + i, "content": text, "category": "paper", "tags": "x", "trust_score": 0.5,
             "retrieval_count": n, "helpful_count": 0, "valid_until": None}
            for i, (text, n) in enumerate(zip(contents, counts))]


def test_fact_store_cycle_ignores_the_retrieval_count_each_search_raises():
    # fact_store rows carry retrieval_count, and every search raises it for the rows it returns,
    # so a replayed search never hashed the same: a cron run sent the same two searches ten times
    # in a row through three context compressions without the cycle guard firing once.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    searches = (({"action": "search", "query": "heating campaign TEC validation", "limit": 3}, ("PAPER — a", "PROJECT — b")),
                ({"action": "search", "query": "mascon ensemble uncertainty", "limit": 3}, ("LESSON — c", "PAPER — d")))
    first_notice_call = None
    steer = None
    calls = 0
    for lap in range(10):
        for args, contents in searches:
            calls += 1
            out = json.dumps({"results": _fact_rows(contents, (2 + lap, 15 + lap)), "count": 2})
            observation = controller.observe_call("fact_store", args, out, failed=False)
            if observation.notice is not None and first_notice_call is None:
                first_notice_call = calls
                assert "cycle" in observation.notice
            steer = steer or observation.steer
        if steer is not None:
            break
    assert first_notice_call == 6, "the third lap of a two-search replay must get the cycle notice"
    # Upstream #96247: the loop guard steers the turn and never halts it.
    assert steer is not None and steer.code == "identical_cycle_steer"
    assert controller.halt_decision is None


def test_fact_store_identical_streak_ignores_retrieval_count_in_any_result_shape():
    # list returns {"facts": [...]}, get returns {"fact": {...}}; in both the count moves when
    # other calls ran in between, and the payload is otherwise the same.
    for args, shape in (
        ({"action": "list", "category": "memory-entry", "limit": 50},
         lambda n: {"facts": _fact_rows(("MEMORY — a", "MEMORY — b"), (18 + n, 30 + n)), "count": 2}),
        ({"action": "get", "fact_id": 5600},
         lambda n: {"found": True, "fact": _fact_rows(("PROJECT — a",), (7 + n,))[0]}),
    ):
        controller = ToolCallGuardrailController(
            ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=5)
        )
        for i in range(4):
            observation = controller.observe_call("fact_store", args, json.dumps(shape(i)), failed=False)
            assert observation.steer is None, f"steered early at {i}"
        steer = controller.observe_call("fact_store", args, json.dumps(shape(4)), failed=False).steer
        assert steer is not None, "retrieval_count defeated the identical-call streak"
        # Upstream #96247: the loop guard steers the turn and never halts it.
        assert steer.code == "identical_call_streak_steer" and controller.halt_decision is None


# ── fork: on platform cron a replayed fact_store loop halts the turn, as on pds ──
# Live tool_loop_guardrails: hard_stop_after.idempotent_no_progress 5, non-interactive hard stops on.
_LIVE_GUARDRAILS = {"warnings_enabled": True, "hard_stop_enabled": False,
                    "hard_stop_after": {"exact_failure": 5, "same_tool_failure": 8, "idempotent_no_progress": 5}}
_SEARCHES = (({"action": "search", "query": "heating campaign TEC validation", "limit": 3}, ("PAPER — a", "PROJECT — b")),
             ({"action": "search", "query": "mascon ensemble uncertainty", "limit": 3}, ("LESSON — c", "PAPER — d")),
             ({"action": "search", "query": "GRACE leakage correction", "limit": 3}, ("PAPER — e", "LESSON — f")))


def _replay(platform, searches, laps):
    """Replay the searches lap after lap (retrieval_count rising each time); return the 1-based
    call that first carried a steer or halt, that decision, and the controller."""
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping(_LIVE_GUARDRAILS, platform=platform))
    calls = 0
    for lap in range(laps):
        for args, contents in searches:
            calls += 1
            out = json.dumps({"results": _fact_rows(contents, (2 + lap, 15 + lap)), "count": 2})
            decision = controller.observe_call("fact_store", args, out, failed=False).steer
            if decision is not None:
                return calls, decision, controller
    return None, None, controller


@pytest.mark.parametrize(("period", "halt_at"), [(2, 10), (3, 15)])
def test_cron_halts_a_replayed_fact_store_cycle(period, halt_at):
    calls, decision, controller = _replay("cron", _SEARCHES[:period], 40)
    assert calls == halt_at
    assert decision.action == "halt" and decision.code == "identical_cycle_halt"
    assert controller.halt_decision is decision


def test_cron_halts_a_replayed_fact_store_streak():
    calls, decision, controller = _replay("cron", _SEARCHES[:1], 40)
    assert calls == 5
    assert decision.action == "halt" and decision.code == "identical_call_streak_halt"
    assert controller.halt_decision is decision


@pytest.mark.parametrize("platform", ["telegram", "cli", "api_server", None])
def test_other_platforms_keep_upstreams_steer(platform):
    for period, steer_at in ((1, 5), (2, 10), (3, 15)):
        calls, decision, controller = _replay(platform, _SEARCHES[:period], 40)
        assert calls == steer_at and decision.action == "steer", (platform, period)
        assert controller.halt_decision is None


def test_cron_without_hard_stops_steers():
    config = dict(_LIVE_GUARDRAILS, non_interactive_hard_stop_enabled=False)
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping(config, platform="cron"))
    args, contents = _SEARCHES[0]
    for lap in range(5):
        decision = controller.observe_call(
            "fact_store", args, json.dumps({"results": _fact_rows(contents, (lap, lap)), "count": 2}), failed=False).steer
    assert decision is not None and decision.action == "steer" and controller.halt_decision is None


def test_the_cron_halt_ends_the_turn_through_the_agent():
    from types import SimpleNamespace

    from run_agent import AIAgent

    agent = SimpleNamespace(
        _tool_guardrails=ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping(_LIVE_GUARDRAILS, platform="cron")),
        _stall_guards=True, _tool_guardrail_halt_decision=None)
    agent._stall_guards_enabled = lambda: AIAgent._stall_guards_enabled(agent)
    agent._set_tool_guardrail_halt = lambda decision: AIAgent._set_tool_guardrail_halt(agent, decision)
    for lap in range(5):
        for args, contents in _SEARCHES[:2]:
            out = json.dumps({"results": _fact_rows(contents, (2 + lap, 15 + lap)), "count": 2})
            result = AIAgent._append_guardrail_observation(agent, "fact_store", args, out, failed=False)
    assert agent._tool_guardrail_halt_decision is not None
    assert agent._tool_guardrail_halt_decision.code == "identical_cycle_halt"
    assert "Tool loop hard stop" in result


# ── fork: on platform cron the before-call refusals stop the turn again, as on pds ──
# check -> (calls that run before the refusal, steer code, halt action, halt code, pds message at the refusal)
_SAME = {"q": "same"}
_BEFORE_CALL_CASES = {
    "exact_failure": (
        [("mcp_x", _SAME, json.dumps({"error": f"boom {i}"}), True) for i in range(8)],
        5, "repeated_exact_failure_steer", "block", "repeated_exact_failure_block",
        "Blocked mcp_x: the same tool call failed 5 times with identical arguments. "
        "Stop retrying it unchanged; change strategy or explain the blocker."),
    # Read-only calls repeated BETWEEN other searches: back to back they would reach the streak halt first.
    "no_progress": (
        [call for i in range(8) for call in (("web_search", _SAME, '{"r": "same"}', False),
                                             ("web_search", {"q": f"x{i}"}, json.dumps({"r": i}), False))],
        10, "idempotent_no_progress_steer", "block", "idempotent_no_progress_block",
        "Blocked web_search: this read-only call returned the same result 5 times. "
        "Stop repeating it unchanged; use the result already provided or try a different query."),
    # A state-changing call whose results differ only by id: the byte-identical streak never forms.
    "successful_replay": (
        [("kanban_comment", {"body": "hi"}, json.dumps({"ok": True, "comment_id": i}), False) for i in range(8)],
        5, "repeated_successful_call_steer", "halt", "identical_call_streak_halt",
        "Stopped kanban_comment: the same call with identical arguments returned the same result "
        "5 times in a row. Stop repeating it unchanged; use the result already provided or change strategy."),
}


def _until_refused(platform, case, config=None):
    """Run the case's calls through before_call / after_call / observe_call as the agent loop does, up to
    the first one the controller refuses; return (calls run, decision, controller)."""
    calls = _BEFORE_CALL_CASES[case][0]
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig.from_mapping(config or _LIVE_GUARDRAILS, platform=platform))
    for n, (tool, args, result, failed) in enumerate(calls):
        decision = controller.before_call(tool, args)
        if not decision.allows_execution:
            return n, decision, controller
        controller.after_call(tool, args, result, failed=failed)
        controller.observe_call(tool, args, result, failed=failed)
        assert controller.halt_decision is None, f"halted early at call {n + 1}"
    raise AssertionError("never refused")


@pytest.mark.parametrize("case", list(_BEFORE_CALL_CASES))
def test_cron_stops_the_turn_at_each_before_call_check(case):
    _, ran, _, action, code, message = _BEFORE_CALL_CASES[case]
    done, decision, controller = _until_refused("cron", case)
    assert done == ran  # pds's call: the 6th identical one (the 11th with a search between each)
    assert (decision.action, decision.code, decision.count) == (action, code, 5)
    assert decision.message == message
    assert not decision.allows_execution and decision.should_halt
    assert controller.halt_decision is decision
    # Not run, not counted: a second refusal in the same turn is a steer (only the first is the halt),
    # and its count is still run + 1.
    tool, args = _BEFORE_CALL_CASES[case][0][done][:2]
    again = controller.before_call(tool, args)
    assert (again.action, again.code, again.count) == ("steer", _BEFORE_CALL_CASES[case][2], 6)
    assert controller.halt_decision is decision


@pytest.mark.parametrize("platform", ["telegram", "cli", "api_server", None])
@pytest.mark.parametrize("case", list(_BEFORE_CALL_CASES))
def test_other_platforms_keep_the_before_call_steer(case, platform):
    _, ran, steer_code, *_ = _BEFORE_CALL_CASES[case]
    done, decision, controller = _until_refused(platform, case)
    assert done == ran
    assert (decision.action, decision.code, decision.count) == ("steer", steer_code, 6)
    assert not decision.should_halt and controller.halt_decision is None


@pytest.mark.parametrize("case", list(_BEFORE_CALL_CASES))
def test_cron_without_hard_stops_keeps_the_before_call_steer(case):
    _, decision, controller = _until_refused(
        "cron", case, dict(_LIVE_GUARDRAILS, non_interactive_hard_stop_enabled=False))
    assert decision.action == "steer" and decision.count == 6 and controller.halt_decision is None


def test_cron_streak_halt_comes_before_the_successful_replay_check_on_identical_results():
    # Byte-identical results: observe_call's streak halt ends the turn after the 5th call, so the
    # before-call check (which refuses the 6th) is never reached; ids that change reach it instead.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping(_LIVE_GUARDRAILS, platform="cron"))
    args = {"body": "hi"}
    for n in range(1, 6):
        assert controller.before_call("kanban_comment", args).allows_execution
        controller.after_call("kanban_comment", args, '{"ok": true}', failed=False)
        controller.observe_call("kanban_comment", args, '{"ok": true}', failed=False)
        assert (controller.halt_decision is None) == (n < 5)
    assert controller.halt_decision.code == "identical_call_streak_halt" and controller.halt_decision.count == 5


@pytest.mark.parametrize("case", list(_BEFORE_CALL_CASES))
def test_the_cron_before_call_halt_ends_the_turn_through_the_agent(case):
    from types import SimpleNamespace

    from run_agent import AIAgent

    agent = SimpleNamespace(_tool_guardrail_halt_decision=None)
    _, decision, agent._tool_guardrails = _until_refused("cron", case)
    agent._set_tool_guardrail_halt = lambda d: AIAgent._set_tool_guardrail_halt(agent, d)
    result = json.loads(AIAgent._guardrail_block_result(agent, decision))  # what the loop hands the model
    assert agent._tool_guardrail_halt_decision is decision
    assert result["error"] == decision.message and result["guardrail"]["code"] == _BEFORE_CALL_CASES[case][4]


# ── fork: on platform cron a throttled failure draws upstream's steer, not the exact-failure block; it counts
# per tool toward same_tool_failure_halt, and byte-identical results still halt at the streak (as on pds) ──
def _throttled(i=None):
    """A rate-limited failure; with ``i`` the text differs per call (so no byte-identical streak forms)."""
    return json.dumps({"error": "HTTP 429 Too Many Requests: rate limit exceeded" + ("" if i is None else f" ({i})")})


def _real(i):
    return json.dumps({"error": f"boom {i}"})


def _guarded(platform, config=None):
    return ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping(config or _LIVE_GUARDRAILS, platform=platform))


def _ran(controller, tool, args, result):
    """The call ran: record it the way the agent loop does (after_call, then observe_call)."""
    controller.after_call(tool, args, result, failed=True)
    controller.observe_call(tool, args, result, failed=True)


def _drive(controller, tool, args, results):
    """Offer the calls one by one as the agent loop does; return the decision that refused one (or None) and
    how many ran. A refused call is not run, so the loop stops at the first refusal."""
    for n, result in enumerate(results):
        decision = controller.before_call(tool, args)
        if not decision.allows_execution:
            return decision, n
        _ran(controller, tool, args, result)
    return None, len(results)


def test_cron_stops_a_call_that_keeps_being_throttled_at_the_eighth():
    # The same web_search, a 429 whose text varies each time: 5 run (the tool's warning from the 3rd),
    # the 6th and 7th are refused with upstream's steer, and the 8th stops the turn (pds: halt at 8).
    controller = _guarded("cron")
    warnings = []
    for i in range(5):
        assert controller.before_call("web_search", _SAME).allows_execution
        warnings.append(controller.after_call("web_search", _SAME, _throttled(i), failed=True).code)
        controller.observe_call("web_search", _SAME, _throttled(i), failed=True)
    assert warnings == ["allow", "allow"] + ["same_tool_failure_warning"] * 3
    for count in (6, 7):
        decision = controller.before_call("web_search", _SAME)
        assert (decision.action, decision.code, decision.count) == ("steer", "repeated_exact_failure_steer", count)
        assert controller.halt_decision is None
    decision = controller.before_call("web_search", _SAME)
    assert (decision.action, decision.code, decision.count) == ("halt", "same_tool_failure_halt", 8)
    assert controller.halt_decision is decision


def test_cron_halts_byte_identical_throttled_results_at_the_streak_as_before():
    # As on 1bc3664f9b and pds: the 5th identical 429 ends the turn at the streak halt.
    controller = _guarded("cron")
    for n in range(1, 6):
        assert controller.before_call("web_search", _SAME).allows_execution
        _ran(controller, "web_search", _SAME, _throttled())
        assert (controller.halt_decision is None) == (n < 5)
    assert (controller.halt_decision.code, controller.halt_decision.count) == ("identical_call_streak_halt", 5)


@pytest.mark.parametrize("varying", [False, True], ids=["identical results", "results differ"])
def test_cron_never_halts_a_failure_tolerant_tool_for_throttling(varying):
    # web_extract is failure-tolerant: varying 429s are steered from the 6th call and never stopped by the
    # tool count (pds: never stopped); byte-identical ones still meet the streak halt, as on pds.
    controller = _guarded("cron")
    decision, ran = _drive(controller, "web_extract", _SAME, [_throttled(i if varying else None) for i in range(12)])
    if varying:
        assert ran == 5 and (decision.action, decision.code) == ("steer", "repeated_exact_failure_steer")
        assert all(controller.before_call("web_extract", _SAME).action == "steer" for _ in range(14))
        assert controller.halt_decision is None
    else:
        assert controller.halt_decision.code == "identical_call_streak_halt"


@pytest.mark.parametrize("first, stop", [
    ("real", (10, "repeated_exact_failure_block", 5)), ("throttled", (12, "same_tool_failure_halt", 8))])
def test_cron_real_identical_repeats_add_nothing_to_the_tool_count(first, stop):
    # Real and throttled failures alternating: each retry runs until 5 of one kind have failed. Starting
    # real, the 5th real failure is the 9th call and the 10th gets the block; starting throttled, the 5th
    # throttled one comes first, and only the throttled repeats count toward the tool halt (merge design,
    # #96247), so it lands at the 12th call, not the 8th.
    controller = _guarded("cron")
    kinds = [_real, _throttled] if first == "real" else [_throttled, _real]
    results = [kinds[i % 2](i) for i in range(20)]
    for n, result in enumerate(results, start=1):
        decision = controller.before_call("web_search", _SAME)
        if decision.should_halt:
            break
        if decision.allows_execution:
            _ran(controller, "web_search", _SAME, result)
    assert (n, decision.code, decision.count) == stop


@pytest.mark.parametrize("tool, kinds", [
    ("web_extract", "t" + "r" * 9),
    ("web_extract", "rrrrt" + "r" * 5),
    ("browser_navigate", "t" + "r" * 9),
    ("web_search", "t" + "r" * 9),
    ("read_file", "t" + "r" * 9),
], ids=["web_extract t then real", "web_extract r x4, t, then real", "browser_navigate t then real",
        "web_search t then real", "read_file t then real"])
def test_cron_blocks_a_mixed_identical_loop_at_the_seventh_call(tool, kinds):
    # One throttled failure among the first five: the 6th call still runs (4 or 5 real failures, 1
    # throttled), its real failure is the 5th, and the 7th is refused with the block, as on pds. For a
    # failure-tolerant tool this is the only stop, since same_tool_failure_halt never applies to it.
    controller = _guarded("cron")
    results = [_real(i) if k == "r" else _throttled(i) for i, k in enumerate(kinds)]
    decision, ran = _drive(controller, tool, _SAME, results)
    assert ran == 6 and (decision.action, decision.code, decision.count) == ("block", "repeated_exact_failure_block", 5)
    assert controller.halt_decision is decision


@pytest.mark.parametrize("platform", ["telegram", "cli", "api_server", None])
def test_other_platforms_never_count_throttled_repeats_toward_the_tool_halt(platform):
    controller = _guarded(platform)
    for i in range(20):
        decision = controller.before_call("web_search", _SAME)
        if decision.allows_execution:
            _ran(controller, "web_search", _SAME, _throttled(i))
        else:
            assert (decision.action, decision.code, decision.count) == ("steer", "repeated_exact_failure_steer", i + 1)
    assert controller.halt_decision is None


@pytest.mark.parametrize("platform", ["telegram", "cli", "api_server", None])
@pytest.mark.parametrize("varying", [False, True], ids=["identical results", "results differ"])
def test_other_platforms_steer_throttled_failures_as_before(platform, varying):
    decision, ran = _drive(_guarded(platform), "mcp_x", _SAME, [_throttled(i if varying else None) for i in range(12)])
    assert ran == 5 and (decision.action, decision.code, decision.count) == ("steer", "repeated_exact_failure_steer", 6)


@pytest.mark.parametrize("order", ["tttrrrr", "rrrrttt", "rtrtrtr", "ttrrrrr", "tttttrr", "rrtttttr"])
def test_cron_throttled_failures_do_not_bring_the_block_forward(order):
    # Batched calls all pass before_call before any runs, so the counts can pass the threshold: feed
    # after_call directly. The block needs 5 real failures; throttled ones never add to it. The retry is
    # refused with the steer once 5 throttled ones have failed, and runs while neither kind has reached 5.
    reals, throttled = order.count("r"), order.count("t")
    controller = _guarded("cron")
    for i, kind in enumerate(order):
        _ran(controller, "mcp_x", _SAME, _real(i) if kind == "r" else _throttled(i))
    decision = controller.before_call("mcp_x", _SAME)
    if reals >= 5:
        assert (decision.action, decision.code, decision.count) == ("block", "repeated_exact_failure_block", 5)
        assert controller.halt_decision is decision
    elif throttled >= 5:
        assert (decision.action, decision.code) == ("steer", "repeated_exact_failure_steer")
        assert decision.count == len(order) + 1 and controller.halt_decision is None
    else:
        assert decision.allows_execution and controller.halt_decision is None


def test_cron_blocks_at_the_sixth_real_failure_call_with_throttled_ones_before_it():
    controller = _guarded("cron")
    for i in range(3):
        _ran(controller, "mcp_x", _SAME, _throttled(i))
    for i in range(4):
        _ran(controller, "mcp_x", _SAME, _real(i))
    assert controller.before_call("mcp_x", _SAME).allows_execution  # 7 failures: 4 real, 3 throttled
    _ran(controller, "mcp_x", _SAME, _real(4))  # the 5th real one
    assert controller.before_call("mcp_x", _SAME).code == "repeated_exact_failure_block"


def test_cron_still_blocks_five_real_identical_failures():
    decision, ran = _drive(_guarded("cron"), "mcp_x", _SAME, [_real(i) for i in range(8)])
    assert ran == 5 and (decision.action, decision.code, decision.count) == ("block", "repeated_exact_failure_block", 5)


def test_cron_a_mutation_restarts_both_counts():
    controller = _guarded("cron")
    for i in range(5):
        _ran(controller, "mcp_x", _SAME, _real(i))
    controller.after_call("write_file", {"path": "a"}, json.dumps({"bytes_written": 1}), failed=False)
    assert controller.before_call("mcp_x", _SAME).allows_execution
    _ran(controller, "mcp_x", _SAME, _throttled())
    assert controller.before_call("mcp_x", _SAME).allows_execution  # 1 failure since the mutation


def _cycle_results(controller, tool_results, laps):
    """Alternate the (tool, result) pairs lap after lap; return the first steer or halt."""
    for lap in range(laps):
        for tool, result in tool_results:
            steer = controller.observe_call(tool, _SAME, result, failed=True).steer
            if steer is not None:
                return steer
    return None


@pytest.mark.parametrize("platform, code", [("cron", "identical_cycle_halt"), ("telegram", "identical_cycle_steer")])
def test_a_throttled_cycle_halts_on_cron_like_any_cycle(platform, code):
    controller = _guarded(platform)
    steer = _cycle_results(controller, [("mcp_a", _throttled()), ("mcp_b", _throttled())], 8)
    assert steer.code == code and (controller.halt_decision is steer) == (platform == "cron")


@pytest.mark.parametrize("pair", [(_throttled(), json.dumps({"ok": True})), (_real(0), _real(1))],
                         ids=["one throttled call", "real failures"])
def test_cron_cycle_halts_whether_or_not_a_call_was_throttled(pair):
    controller = _guarded("cron")
    steer = _cycle_results(controller, [("mcp_a", pair[0]), ("mcp_b", pair[1])], 8)
    assert steer.code == "identical_cycle_halt" and controller.halt_decision is steer


@pytest.mark.parametrize("result", [_throttled(), _real(0)], ids=["throttled", "real"])
def test_cron_streak_of_identical_results_halts_whether_or_not_throttled(result):
    controller = _guarded("cron")
    steers = [controller.observe_call("mcp_x", _SAME, result, failed=True).steer for _ in range(8)]
    assert steers[4].code == "identical_call_streak_halt" and controller.halt_decision is steers[4]


def test_cron_throttled_read_only_calls_never_reach_the_no_progress_block():
    # A read-only call repeated between other searches, throttled each time: the no-progress block never
    # fires; the 8th throttled failure on the tool stops the turn (distinct args plus repeats), as on pds.
    controller = _guarded("cron")
    ran = 0
    for i in range(14):
        for args in ({"q": "same"}, {"q": f"other{i}"}):
            assert controller.before_call("web_search", args).allows_execution
            ran += 1
            decision = controller.after_call("web_search", args, _throttled(), failed=True)
            controller.observe_call("web_search", args, _throttled(), failed=True)
            if decision.should_halt:
                assert (decision.code, decision.count, ran) == ("same_tool_failure_halt", 8, 8)
                assert controller.halt_decision is decision
                return
    raise AssertionError("never stopped")


def test_cron_a_throttled_failure_breaks_the_successful_replay_streak():
    controller = _guarded("cron")
    args = {"body": "hi"}
    for i in range(4):
        assert controller.before_call("kanban_comment", args).allows_execution
        controller.after_call("kanban_comment", args, json.dumps({"ok": True, "comment_id": i}), failed=False)
    assert controller.before_call("kanban_comment", args).allows_execution
    controller.after_call("kanban_comment", args, _throttled(), failed=True)
    controller.after_call("kanban_comment", args, json.dumps({"ok": True, "comment_id": 9}), failed=False)
    assert controller.before_call("kanban_comment", args).allows_execution and controller.halt_decision is None


def test_fact_store_streak_still_resets_when_the_facts_change():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    args = {"action": "search", "query": "recent writes", "limit": 3}
    for i in range(6):
        out = json.dumps({"results": _fact_rows((f"PROJECT — fact {i}",), (i,)), "count": 1})
        assert controller.observe_call("fact_store", args, out, failed=False).notice is None
    assert controller.halt_decision is None, "different facts must not count as a replay"


def test_other_tools_keep_retrieval_count_as_real_output():
    # Only fact_store raises the count by being called; for any other tool a changed
    # retrieval_count is part of the answer.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    args = {"fact_id": 5600}
    for i in range(6):
        out = json.dumps({"fact_id": 5600, "retrieval_count": 40 + i})
        controller.observe_call("mcp_memory_usage_stats", args, out, failed=False)
    assert controller.halt_decision is None, "a real change in retrieval_count was treated as a replay"


def test_execute_code_replay_streak_notice_fires_on_warn_only_desktop_config():
    # #124072: on an interactive surface hard stops are off, so the appended notice is
    # the only signal the model gets. 186 no-op print("...") cells whose results differed
    # only in kernel.execution_count / duration_seconds produced zero notices.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="desktop"))
    args = {"code": 'print("...")'}

    def result(n):
        return json.dumps({
            "status": "success", "output": "...\n", "exit_code": 0, "tool_calls_made": 0,
            "duration_seconds": 0.001 * n,
            "kernel": {"mode": "session", "reused": True, "execution_count": n, "state_reset": False},
            "stdout_truncated": False, "stdout_bytes_captured": 4, "stdout_bytes_total": 4,
            "stdout_bytes_omitted": 0,
        })

    notices = [
        controller.observe_call("execute_code", args, result(i), tool_call_id=f"c{i}").notice
        for i in range(1, 7)
    ]
    assert notices[:2] == [None, None]
    assert all(n is not None and "consecutive identical call to execute_code" in n for n in notices[2:]), notices
    assert controller.halt_decision is None, "warn-only surfaces must not halt"


@pytest.mark.parametrize("prior_ordinary_failures", [0, 2])
@pytest.mark.parametrize("result,throttled", [
    (json.dumps({"error": "Slack API error: ratelimited. Retry after 1 seconds."}), True),
    (json.dumps({"ok": False, "error": "busy", "retry_after": 30}), True),
    (json.dumps({"error": "channel_not_found"}), False),  # control: a real replay still warns
])
def test_rate_limited_retry_is_not_a_replay_but_stays_bounded(result, throttled, prior_ordinary_failures):
    """Retrying a throttled read after its cooldown must not draw the "stop retrying unchanged"
    warning (even after earlier ordinary failures with the same args), yet an endpoint that never
    recovers still halts unattended runs on the per-tool cap."""
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="webhook"))
    tool, args = "mcp_slack_history", {"channel": "C123"}
    for _ in range(prior_ordinary_failures):
        controller.after_call(tool, args, json.dumps({"error": "upstream timeout"}))
    controller.after_call(tool, args, result)
    retry = controller.after_call(tool, args, result)
    assert (retry.code == "repeated_exact_failure_warning") is not throttled, retry
    for _ in range(10):
        if not controller.before_call(tool, args).allows_execution:
            break
        if controller.after_call(tool, args, result).action == "halt":
            break
    else:
        raise AssertionError("a permanently failing endpoint must still halt or block")


# ── known leftover (item 36, widened by fix review 5 S3 and accepted on 2026-12-20): on platform cron an
# identical call whose throttled failures reach 5 before its real ones is refused with the steer from then on,
# and nothing stops the turn when same_tool_failure_halt cannot fire. These pin the tip's behaviour so a fix
# shows up as a deliberate change; pds blocks both loops. ──
def _known_leftover_loop(tool, side_every=None, calls=60):
    """Offer *calls* turns of the same call on cron: 5 throttled failures, then real ones; every
    *side_every*-th turn is instead a successful call of the same tool with other args. Return how many of the
    loop's own calls ran and the actions of the refused ones."""
    controller = _guarded("cron")
    ran, refused = 0, []
    for n in range(1, calls + 1):
        if side_every and n % side_every == 0:
            other = {"path": f"b{n}"}
            assert controller.before_call(tool, other).allows_execution
            controller.after_call(tool, other, json.dumps({"content": f"ok {n}"}), failed=False)
            controller.observe_call(tool, other, json.dumps({"content": f"ok {n}"}), failed=False)
            continue
        decision = controller.before_call(tool, _SAME)
        if not decision.allows_execution:
            refused.append((decision.action, decision.code))
            assert not decision.should_halt
            continue
        _ran(controller, tool, _SAME, _throttled(n) if ran < 5 else _real(n))
        ran += 1
    assert controller.halt_decision is None
    return ran, refused


def test_known_leftover_cron_steers_a_tolerant_tool_without_end_after_five_throttled_failures():
    # web_extract: 5 throttled failures run, then every retry is steered for the rest of the 60 calls
    # (pds blocks at call 11).
    ran, refused = _known_leftover_loop("web_extract")
    assert ran == 5 and len(refused) == 55
    assert set(refused) == {("steer", "repeated_exact_failure_steer")}


def test_known_leftover_cron_steers_without_end_when_same_tool_successes_come_between():
    # read_file with args A: 5 throttled failures, then real ones; read_file with args B succeeds every 3rd
    # call, which clears the tool's throttled repeats, so same_tool_failure_halt never fires and A is steered
    # for the rest of the 60 calls (pds blocks at call 16).
    ran, refused = _known_leftover_loop("read_file", side_every=3)
    assert ran == 5 and len(refused) == 35
    assert set(refused) == {("steer", "repeated_exact_failure_steer")}
