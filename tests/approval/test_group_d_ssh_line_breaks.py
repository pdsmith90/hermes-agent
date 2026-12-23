"""Hardening round 3, group (d): a line break in an ssh remote command separates commands there (final review S3).

The detection variants mask a quoted line break as a space, so ``ssh host 'ls<LF>reboot'`` reached the ssh power
rule as ``ls reboot`` (reboot an argument of ls), while ``ssh host 'ls; reboot'`` prompts. The remote shell reads
the line break as ``;`` does. A line break inside the remote text's own quotes, or after a ``|``, ``&&``, an
opener or a reserved word (the command goes on), stays a blank.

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
    # S3 a-c and more spellings: the line break ends the remote command before the power word
    ("ssh host 'ls\nreboot'", _ASK),
    ("ssh host $'ls\\nreboot'", _ASK),
    ("ssh host 'sudo -l\nsudo reboot'", _ASK),
    ('ssh host "ls\nreboot"', _ASK),
    ("ssh host 'ls\n  sudo shutdown -h now'", _ASK),
    ("ssh -t host 'set -e\nsystemctl reboot'", _ASK),
    ("ssh host 'cd /srv\r\nreboot'", _ASK),
    ("ssh host 'if true\nthen reboot\nfi'", _ASK),
    ("ssh host 'ls\n\nreboot'", _ASK),
    ("nice ssh host 'ls\nreboot'", _ASK),
    ("ssh host 'for i in 1; do\nreboot\ndone'", _ASK),
    # controls: the same text with `;` already asked
    ("ssh host 'ls; reboot'", _ASK),
    ("ssh host 'sudo -l; sudo reboot'", _ASK),
    # the common multi-line forms stay allowed
    ("ssh host 'set -e\ncd /srv\nmake'", _ALLOW),
    ("ssh host 'uptime\nlast reboot'", _ALLOW),
    ("ssh host 'echo rebooting\ndate'", _ALLOW),
    ("ssh host 'ls -la; df -h'", _ALLOW),
    ('ssh host "cd /srv && git pull"', _ALLOW),
    # a line break inside the remote text's quotes is data there; after `|` the pipeline goes on
    ("ssh host 'echo \"a\nreboot\"'", _ALLOW),
    ("ssh host 'ls |\ngrep reboot'", _ALLOW),
    # a remote heredoc body is data
    ("ssh host 'cat <<EOF\nreboot\nEOF'", _ALLOW),
    # no ssh command: quoted line breaks stay data
    ("git commit -m 'ssh fix\nreboot later'", _ALLOW),
    ("echo 'ssh host\nreboot'", _ALLOW),
    # local -c strings were already read line by line
    ("sh -c 'ls\nreboot'", _HARDLINE),
]


@pytest.mark.parametrize(("command", "expected"), _ROWS)
def test_remote_line_break_separates_commands(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected
