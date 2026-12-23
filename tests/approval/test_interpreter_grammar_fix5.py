"""Fifth fix round of hardening round 3, group (c) (fix-4 review F4MF1, F4MF2; 2026-12-22).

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
_E = "echo reboot | "
_TOUCH = 'system("touch /tmp/x")'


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


# F4MF1: bash splits an unquoted $IFS into a word break, so awk receives the option and the program as two words.
# The awk argv as written decides alone only where the detection variant differs from it by what the variant's
# normalization drops (the backslashes of `/\/$/`); elsewhere either reading that runs a command counts.
_AWK_IFS = [
    ("awk -F,${IFS}'BEGIN{" + _TOUCH + "}'", _ASK),
    ("awk -F,$IFS'BEGIN{" + _TOUCH + "}'", _ASK),
    ("awk --${IFS}'BEGIN{" + _TOUCH + "}'", _ASK),
    ("awk -v x=1${IFS}'BEGIN{" + _TOUCH + "}'", _ASK),
    ("gawk -v x=1${IFS}'BEGIN{" + _TOUCH + "}'", _ASK),
    ("awk -F:${IFS:0:1}'BEGIN{" + _TOUCH + "}' f", _ASK),
    ("awk -F,${IFS}'BEGIN{print 1 | \"sh\"}'", _ASK),
    ("awk -F,${IFS}'BEGIN{\"id\" | getline x; print x}'", _ASK),
    ("gawk -F,${IFS}'BEGIN{" + _TOUCH + "}'", _ASK),
    ("echo a,b | awk -F,${IFS}'{" + _TOUCH + "}'", _ASK),
    ("awk -F,${IFS}'{ print | \"sh\" }' f.txt", _ASK),
    ("awk${IFS}'BEGIN{" + _TOUCH + "}'; echo \\'; awk 1 f; echo \\'", _ASK),
    # controls: ask before and after
    ("awk${IFS}'BEGIN{" + _TOUCH + "}'", _ASK),
    ("awk -F, 'BEGIN{" + _TOUCH + "}'", _ASK),
    ("awk '{ print $/\"/; system(\"reboot\") }' f.txt", _ASK),
    ("awk 'BEGIN { if (/[[:alpha:]/]\"/) x = 1; system(\"reboot\"); y = \"x\" }'", _ASK),
    # data: the written argv still decides where only a backslash was dropped
    ("awk -F, '{ print $1 }' f.csv", _ALLOW),
    ("awk -F,${IFS}'{ print $1 }' f.csv", _ALLOW),
    ("du -sh */ | awk '{ sub(/\\/$/, \"\", $2); print $2 \"/ | \" $1 }'", _ALLOW),
    ("awk '{ gsub(/\\/+/, \"/\"); print $0 \" | ok\" }' f.txt", _ALLOW),
    ("awk '{ gsub(/\\/$/, \"\"); print $0 \"/ | ok\" }' f.txt", _ALLOW),
    ("awk '{ gsub(/\\\\\\\\/, \"/\"); print $0 \" | ok\" }' f.txt", _ALLOW),
]


@pytest.mark.parametrize(("command", "expected"), _AWK_IFS)
def test_awk_ifs_split_program_is_read(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected
