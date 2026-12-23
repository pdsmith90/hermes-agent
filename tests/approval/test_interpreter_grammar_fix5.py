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


# F4MF2: the redirections after a fed compound's closer are followed in order, the last one winning. /dev/stdin,
# /dev/fd/0 and /proc/self/fd/0 reopen the pipe, `<&0` and `<&00` keep it, and an fd copied from it can put it back.
_STDIN_IS_THE_PIPE = [
    (_E + "{ sh; } < /dev/stdin", _HARDLINE),
    (_E + "{ sh; } < /dev/fd/0", _HARDLINE),
    (_E + "{ sh; } < /proc/self/fd/0", _HARDLINE),
    (_E + '{ sh; } <"/dev/stdin"', _HARDLINE),
    (_E + "{ sh; } 0</dev/stdin", _HARDLINE),
    (_E + '{ sh; } 0<"/dev/stdin"', _HARDLINE),
    (_E + "{ sh; } < /dev/stdin > out", _HARDLINE),
    (_E + "{ sh; } < /dev/stdin 2>/dev/null", _HARDLINE),
    (_E + "{ sh; } 3<&0 <&3", _HARDLINE),
    (_E + "{ sh; } 9<&0 <&9", _HARDLINE),
    (_E + "{ sh; } 3<&0 </dev/null 0<&3", _HARDLINE),
    (_E + "{ sh; } 3>&0 <&3", _HARDLINE),
    (_E + "{ sh; } <&00", _HARDLINE),
    (_E + "while read x; do sh; done < /dev/stdin", _HARDLINE),
    (_E + "while read x; do sh; done 0< /dev/fd/0", _HARDLINE),
    (_E + "case x in x) sh;; esac < /dev/stdin", _HARDLINE),
    (_E + "if true; then sh; fi < /dev/stdin", _HARDLINE),
    (_E + "(sh) < /dev/stdin", _HARDLINE),
    # a target the shell expands, or a later redirection not read here, is not known to be another file
    (_E + '{ sh; } < "$f"', _HARDLINE),
    (_E + "{ sh; } < /dev/std*", _HARDLINE),
    (_E + "{ sh; } < /dev/null < <(cat)", _HARDLINE),
    # stay as they were
    (_E + "{ sh; } <&0", _HARDLINE),
    (_E + "{ sh; } > out.txt", _HARDLINE),
    (_E + "{ sh; } 2>&1", _HARDLINE),
    (_E + "{ sh; } 1< f", _HARDLINE),
    # bash runs nothing from the pipe in these
    (_E + "{ sh; } < /dev/null", _ALLOW),
    (_E + "(sh) <in.txt", _ALLOW),
    (_E + "while read x; do sh; done < /dev/null", _ALLOW),
    (_E + "{ sh; } < /dev/null 0</dev/stdin", _ALLOW),
    (_E + "{ sh; } 0<&3 3<&0", _ALLOW),
    (_E + "{ sh; } 3<&0 < /dev/null", _ALLOW),
    (_E + "{ sh <&0; } < /dev/null", _ALLOW),
    (_E + "{ sh < /dev/stdin; } < /dev/null", _ALLOW),
    (_E + "{ sh; } <&-", _ALLOW),
]


@pytest.mark.parametrize(("command", "expected"), _STDIN_IS_THE_PIPE)
def test_a_redirection_back_to_the_pipe_still_feeds(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected
