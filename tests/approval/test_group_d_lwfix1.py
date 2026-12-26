"""Hardening round 3, group (d): a listed command in arithmetic is read to its end (LWMF1, the redesign's fix round).

The redesign's reader of a simple command stopped at an unquoted ``(``, where the shell word reader breaks, and never
read the words after it: in ``let "n = $(printf '%.0s%s' <(pwd) 'a[$(docker ps -q)]')"`` the printed argument after
the process substitution went unread, and bash ran docker. It also took the ``&`` of ``&>`` for a separator, and it
never read a subshell's own redirections after its ``)`` (``$( (cat) <<< 'a[$(docker ps -q)]' )``). Now every word,
here-string and redirection of a listed command is read up to the command's end: a separator (``;``, ``&``, ``|``,
a newline), the ``)`` that closes a subshell, whose own redirections are read with it, or the end of the body. A
reader that stops anywhere else blocks: a process substitution, extglob, ``name()``, and a redirection whose target
is empty.

``group_d_lwfix1_rows.jsonl`` holds the review's rows (``lwr-``), the main check's (``lwc-``) and this round's own
(``l``: must block, ``d``: blocks by design, ``k``: keeps its reading), each with the reading it must have:
(hardline, remote-exec floor, cron verdict, gateway verdict).
"""
import json
import pathlib

import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}

_ROWS_FILE = pathlib.Path(__file__).with_name("group_d_lwfix1_rows.jsonl")
_ROWS = [json.loads(line) for line in _ROWS_FILE.read_text(encoding="utf-8").splitlines()]


def _result(command, monkeypatch, env):
    for var in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE",
                "HERMES_EXEC_ASK", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(gate, "_human_decision", lambda *a, **k: {"approved": False, "status": "ASK"})
    return gate.check_all_command_guards(command, "local")


def _verdict(command, monkeypatch, env):
    result = _result(command, monkeypatch, env)
    return "allow" if result.get("approved") else "ask" if result.get("status") in ("ASK", "pending_approval") else "block"


def _reading(command, monkeypatch):
    return [detect_hardline_command(command)[0], detect_remote_exec_command(command)[0],
            _verdict(command, monkeypatch, _CRON), _verdict(command, monkeypatch, _GATEWAY)]


@pytest.mark.parametrize(("command", "expected"), [pytest.param(r["cmd"], r["want"], id=r["tag"]) for r in _ROWS])
def test_row_verdict(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected


@pytest.mark.parametrize(("body", "listed"), [
    # A word after a process substitution or an extglob is read too: the reader stops there, so the command blocks.
    ("printf '%.0s%s' <(pwd) 'a[$(docker ps -q)]'", False),
    ("printf '%.0s%s' >(pwd) 'a[$(docker ps -q)]'", False),
    ("printf '%.0s%.0s%s' <(pwd) <(pwd) 'x'", False),
    ("echo <(pwd) 'x'", False),
    ("wc -l <(pwd)", False),
    ("cat <(printf '') - <<< 'x'", False),
    ("printf '%.0s%s' @(wc) 'x'", False),
    ("printf '%.0s%s' +(wc) 'x'", False),
    ("printf '%.0s%s' x@(wc) 'x'", False),
    ("wc() (cat)", False),
    # A redirection whose target is empty: `< <(…)`, or nothing at all.
    ("wc -l < <(pwd)", False),
    ("printf '%s' < <(pwd) 'x'", False),
    ("tr -d z < <(printf '') <<< 'x'", False),
    ("< <(pwd)", False),
    ("wc -l <", False),
    # `&>` and `&>>` are redirections: the words after their target are the same command's.
    ("printf '%.0s%s' &>/dev/stdout grep 'a[$(docker ps -q)]'", False),
    ("printf '%.0s%s' &>>/dev/stdout grep 'a[$(docker ps -q)]'", False),
    ('wc -l f &> "$o"', False),
    ("wc -l f &> /dev/null", True),
    ("wc -l f &>> /dev/null", True),
    # A subshell's own redirections, after its `)`, are read as its commands' are.
    ("(cat) <<< 'a[$(docker ps -q)]'", False),
    ("( (cat) ) <<< 'a[$(docker ps -q)]'", False),
    ("(cat; < /dev/null) <<< 'a[$(docker ps -q)]'", False),
    ('(cat) <<< "$x"', False),
    ("(wc -l) < ~/f", False),
    ("(cat) 'x'", False),
    ("(cat) (wc -l <(pwd))", False),
    ("(cat) <<< '5'", True),
    ('(wc -l) < "$f"', True),
    ("(wc -l < f) 2> /dev/null", True),
    ("(cat) \\\n <<< '5'", True),
    # Where a command ends: a separator, a newline, the `)` of a subshell, the end of the body.
    ("(wc -l < f)", True),
    ("(wc -l < f) | tr -d ' '", True),
    ("(wc -l < f) && wc -l < g", True),
    ("( (wc -l < f) )", True),
    ("wc -l < f\n(wc -l < g)", True),
    ("(nproc)\n(nproc)", True),
    ("(nproc) (nproc)", True),  # a variant may join that line break: the next subshell is read on its own
    ("(nproc) & (nproc)", True),
    ("(nproc;)", True),
    ("wc -l < f; nproc", True),
    ("\\\n (nproc)", True),
])
def test_a_listed_command_is_read_to_its_end(body, listed):
    from approval.detection.arith_code import _runs_listed

    assert _runs_listed(body) is listed
