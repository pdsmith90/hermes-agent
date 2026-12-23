"""Hardening round 3, group (d): remote code the ssh reader could not finish prompts (decision 44, 3ab review SF3).

``remote_power._power_verdict`` reads the remote command over the hardline floor's variants. Past the eval depth
(9 evals) or the group depth (9 nested subshells) the variants stop, and the code they did not read counted as
"nothing found". The local floor fails closed there; the ssh rule now prompts.

Each row is (command, hardline, remote-exec floor, cron verdict, gateway verdict).
"""
import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}
_HARDLINE = (True, False, "block", "block")
_ASK = (False, False, "block", "ask")
_ALLOW = (False, False, "allow", "allow")
_EVAL8 = " ".join(["eval"] * 8)
_EVAL9 = " ".join(["eval"] * 9)
_SUBSHELLS9 = "( " * 9 + "sh" + " )" * 9


def _verdict(command, monkeypatch, env):
    for var in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE",
                "HERMES_EXEC_ASK", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(gate, "_human_decision", lambda *a, **k: {"approved": False, "status": "ASK"})
    result = gate.check_all_command_guards(command, "local")
    return "allow" if result.get("approved") else "ask" if result.get("status") in ("ASK", "pending_approval") else "block"


def _reading(command, monkeypatch):
    return (detect_hardline_command(command)[0], detect_remote_exec_command(command)[0],
            _verdict(command, monkeypatch, _CRON), _verdict(command, monkeypatch, _GATEWAY))


_ROWS = [
    # decision 44: the 9-eval rows asked at 8 evals and allowed at 9
    (f"ssh host '{_EVAL9} reboot'", _ASK),
    (f"ssh host '{_EVAL9} $(sudo -l reboot)'", _ASK),
    (f"ssh host \"{_EVAL9} shutdown -h now\"", _ASK),
    (f"ssh -p 22 host '{_EVAL9} poweroff'", _ASK),
    # SF3: a listing piped into nine nested subshells
    (f"ssh host 'sudo -l reboot | {_SUBSHELLS9}'", _ASK),
    # controls: the 8-eval rows already asked, the local rows are hardline
    (f"ssh host '{_EVAL8} reboot'", _ASK),
    (f"ssh host '{_EVAL8} $(sudo -l reboot)'", _ASK),
    ("ssh host 'sudo -l reboot | sudo su'", _ASK),
    (f"{_EVAL9} reboot", _HARDLINE),
    # no power word in the remote command: the ssh rule does not read it
    (f"ssh host '{_EVAL9} ls'", _ALLOW),
    ("ssh host 'ls -la; df -h'", _ALLOW),
    ("ssh host 'uptime; last reboot'", _ALLOW),
]


@pytest.mark.parametrize(("command", "expected"), _ROWS)
def test_unfinished_remote_code_prompts(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected
