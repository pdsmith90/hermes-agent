"""A sudo listing whose output the shell runs is the listed command (fork, 2026-12-20).

``sudo -l reboot`` runs nothing, so the power rules exempt it (upstream's false-positive fix). It prints
``/usr/sbin/reboot`` when sudoers permits it, though, and ``$(sudo -l reboot)``, ``sudo -l reboot | sh`` and
``bash < <(sudo -l reboot)`` run that path. The old fork blocked these; the merge's exemption let them through
(final review S1). A listing whose output is only data keeps upstream's verdict.
"""
import pytest

from approval import gate
from approval.detection.patterns import _MAX_EVAL_NESTING, _PARSER_LIMIT_DESCRIPTION, detect_hardline_command
from approval.detection.sudo_listing import executed_sudo_listings

_EXECUTED = [
    "$(sudo -l reboot)",
    "`sudo -l reboot`",
    "sudo -l reboot | sh",
    'eval "$(sudo -l reboot)"',
    "bash < <(sudo -l reboot)",
    "$(sudo -n --list shutdown now)",
    # Corpus rows 66717, 66762, 66990, 67018, 67057 and 135047.
    "$(sudo -n -l reboot)",
    "$(sudo -l -- reboot)",
    "`sudo -l -n reboot`",
    "`sudo -l  reboot`",
    "$(sudo -n -l reboot) > >(tee /tmp/l)",
    # Other spellings of the same.
    "exec $(sudo -l reboot)",
    "eval $(sudo -l reboot)",
    "true && $(sudo -l reboot)",
    '"$(sudo -l reboot)"',
    "$(sudo -l /sbin/poweroff)",
    "sudo -l systemctl reboot | sh",
    "sudo -l reboot | sudo bash -s",
    "sudo -l reboot | at now",
    "sh <(sudo -l reboot)",
    "source <(sudo -l reboot)",
    "bash -c '$(sudo -l reboot)'",
]

_DATA = [
    "sudo -l reboot",
    "sudo -l reboot; echo done",
    "sudo --list",
    "sudo -ln shutdown",
    "echo $(sudo -l reboot)",
    'echo "$(sudo -l reboot)"',
    "x=$(sudo -l reboot)",
    "sudo -l reboot | tee log",
    "sudo -l reboot > /tmp/l",
    "echo 'sudo -l reboot' | sh",
    # Only a listing of a power command is a power command.
    "$(sudo -l ls)",
    "sudo -l ls | sh",
]


@pytest.mark.parametrize("command", _EXECUTED)
def test_a_listing_whose_output_runs_is_the_listed_command(command):
    assert detect_hardline_command(command)[0], command


@pytest.mark.parametrize("command", _DATA)
def test_a_listing_whose_output_is_data_stays_allowed(command):
    assert detect_hardline_command(command) == (False, None), command


@pytest.mark.parametrize("platform_env", [
    {"HERMES_CRON_SESSION": "1"},
    {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"},
], ids=["cron", "gateway"])
@pytest.mark.parametrize("command", ["$(sudo -l reboot)", "sudo -l reboot | sh", "bash < <(sudo -l reboot)"])
def test_the_gate_refuses_an_executed_listing_without_asking(monkeypatch, platform_env, command):
    for var in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE",
                "HERMES_EXEC_ASK", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(var, raising=False)
    for var, value in platform_env.items():
        monkeypatch.setenv(var, value)

    def no_prompt(*_a, **_k):
        raise AssertionError("a floor block must not reach the human decision")

    monkeypatch.setattr(gate, "_human_decision", no_prompt)
    result = gate.check_all_command_guards(command, "local")
    assert result["approved"] is False and result.get("hardline")


def _eval_nested(depth, quoted):
    """``$(sudo -l reboot)`` under *depth* evals: one word per eval (``eval eval '…'``), or each eval's code
    double-quoted inside the next."""
    if not quoted:
        return "eval " * depth + "'$(sudo -l reboot)'"
    command = "$(sudo -l reboot)"
    for _ in range(depth):
        command = 'eval "' + command.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return command


@pytest.mark.parametrize("quoted", [False, True], ids=["eval words", "quoted eval code"])
@pytest.mark.parametrize("depth", range(1, 9))
def test_an_executed_listing_is_read_through_as_many_evals_as_the_floor_unwraps(depth, quoted):
    # Final review S2: the scan stopped at 4 evals, so 5 to 8 were allowed; the floor unwraps 8.
    assert detect_hardline_command(_eval_nested(depth, quoted)) == (True, "system shutdown/reboot")


@pytest.mark.parametrize("quoted", [False, True], ids=["eval words", "quoted eval code"])
@pytest.mark.parametrize("depth", [9, 12])
def test_an_executed_listing_past_the_floors_eval_limit_fails_closed(depth, quoted):
    assert detect_hardline_command(_eval_nested(depth, quoted)) == (True, _PARSER_LIMIT_DESCRIPTION)


def test_the_listing_scan_records_eval_code_past_the_limit_for_the_caller():
    capped = []
    command = _eval_nested(_MAX_EVAL_NESTING + 1, False)
    assert list(executed_sudo_listings(command, capped)) == []
    assert capped == ["eval $(sudo -l reboot)"]  # eval code at the 8th level, dequoted
    capped = []
    assert list(executed_sudo_listings(_eval_nested(_MAX_EVAL_NESTING, False), capped)) == ["sudo reboot"]
    assert capped == []


@pytest.mark.parametrize("platform_env", [
    {"HERMES_CRON_SESSION": "1"},
    {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"},
], ids=["cron", "gateway"])
@pytest.mark.parametrize("depth", [5, 8])
def test_the_gate_refuses_a_listing_under_five_to_eight_evals_without_asking(monkeypatch, platform_env, depth):
    test_the_gate_refuses_an_executed_listing_without_asking(monkeypatch, platform_env, _eval_nested(depth, False))


# Fix review 5 S1: eval as the pipe's stage, as the program reading the output, as the substitution body,
# around a pipe or a process substitution in eval code, and a `sh -c` string inside eval code.
_EXECUTED_THROUGH_EVAL = [
    "eval sudo -l reboot | sh",
    "sudo -l reboot | eval sh",
    "sudo -l reboot | eval 'bash -s'",
    "$(eval sudo -l reboot)",
    "sh < <(eval sudo -l reboot)",
    "eval sh < <(sudo -l reboot)",
    "eval \"sh -c '\\$(sudo -l reboot)'\"",
    "eval 'sh -c '\"'\"'sudo -l reboot | sh'\"'\"''",
]
_DATA_THROUGH_EVAL = [
    "eval sudo -l reboot",
    "eval 'sudo -l reboot'",
    "eval sudo --list",
    "$(eval sudo -l ls)",
    "eval sudo -l ls | sh",
    "eval sudo -l reboot | tee log",
    "echo $(eval sudo -l reboot)",
]


@pytest.mark.parametrize("command", _EXECUTED_THROUGH_EVAL)
def test_a_listing_whose_output_runs_through_eval_is_the_listed_command(command):
    assert detect_hardline_command(command) == (True, "system shutdown/reboot"), command


@pytest.mark.parametrize("command", _DATA_THROUGH_EVAL)
def test_a_listing_behind_eval_whose_output_is_data_stays_allowed(command):
    assert detect_hardline_command(command) == (False, None), command


@pytest.mark.parametrize("code", ["sudo -l reboot | sh", "bash < <(sudo -l reboot)"])
@pytest.mark.parametrize("depth", [2, 3, 4, 5, 8])
def test_a_pipe_or_procsub_around_nested_eval_is_read_as_deep_as_the_floor(depth, code):
    assert detect_hardline_command("eval " * depth + f"'{code}'") == (True, "system shutdown/reboot")


@pytest.mark.parametrize("code", ["sudo -l reboot | sh", "bash < <(sudo -l reboot)"])
def test_a_pipe_or_procsub_past_the_floors_eval_limit_fails_closed(code):
    command = "eval " * (_MAX_EVAL_NESTING + 1) + f"'{code}'"
    assert detect_hardline_command(command) == (True, _PARSER_LIMIT_DESCRIPTION)


@pytest.mark.parametrize("platform_env", [
    {"HERMES_CRON_SESSION": "1"},
    {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"},
], ids=["cron", "gateway"])
@pytest.mark.parametrize("command", [
    *_EXECUTED_THROUGH_EVAL,
    "eval eval 'sudo -l reboot | sh'",
    "eval eval eval eval eval eval eval eval 'bash < <(sudo -l reboot)'",
])
def test_the_gate_refuses_a_listing_run_through_eval_without_asking(monkeypatch, platform_env, command):
    test_the_gate_refuses_an_executed_listing_without_asking(monkeypatch, platform_env, command)
