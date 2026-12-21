"""A sudo listing whose output the shell runs is the listed command (fork, 2026-12-20).

``sudo -l reboot`` runs nothing, so the power rules exempt it (upstream's false-positive fix). It prints
``/usr/sbin/reboot`` when sudoers permits it, though, and ``$(sudo -l reboot)``, ``sudo -l reboot | sh`` and
``bash < <(sudo -l reboot)`` run that path. The old fork blocked these; the merge's exemption let them through
(final review S1). A listing whose output is only data keeps upstream's verdict.
"""
import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command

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
