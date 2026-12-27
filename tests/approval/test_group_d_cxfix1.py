"""Hardening round 3, group (d): every ``$(…)`` body in arithmetic is read to bash's end (CXMF1, the redesign's second
fix round).

The shared scanner ends a ``$(`` by counting only ``$(`` and ``)``, so a subshell's ``)`` ended
``$( (pwd); echo ')' ; docker ps -q )`` early. The span reader then took the quotes out of the rest as if it were the
word's own text, the closed list ended the body at the bare ``)`` that was left, and ``docker ps -q`` was never
read: ``let n=$( (pwd); echo ')' ; docker ps -q )`` allowed, and bash ran docker. Now every reader of arithmetic text
walks the text with each ``$(`` ended where bash ends it, and goes on after it in the quote state the ``$(`` stood
in: the evaluated text keeps each body as written (the rest as written where bash's end cannot be told), the fetch
reading and the ``$(( ))``, ``$[ ]`` and ``${a[…]}`` finder descend into bash's body, the ``(( ))`` cut counts no
parenthesis inside one, a word goes on in double quotes after a ``$(`` in them, and the declaration frames are not
read when the two ends differ.

``group_d_cxfix1_rows.jsonl`` holds review 2's rows (``cxr-``), the main check's (``cxc-``, ``cxe-``) and this round's
own (``s``, ``t``, ``u``: must block; ``k``, ``w``: keep or move to allow), each with the reading it must have:
(hardline, remote-exec floor, cron verdict, gateway verdict).
"""
import json
import pathlib

import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}

_ROWS_FILE = pathlib.Path(__file__).with_name("group_d_cxfix1_rows.jsonl")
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


@pytest.mark.parametrize(("span", "evaluated"), [
    # A body that holds a subshell is kept as written to bash's end: its quotes stay.
    ("n=$( (pwd); echo ')' ; docker ps -q )", "n=$( (pwd); echo ')' ; docker ps -q )"),
    ("n=$( (pwd); echo \\) ; docker ps -q )", "n=$( (pwd); echo \\) ; docker ps -q )"),
    ('"n = $( (wc -l) < "$f" )"', 'n = $( (wc -l) < "$f" )'),
    # After it, the word's own quotes are taken out in the state the `$(` stood in.
    ("n=$( (pwd) )+'1'", "n=$( (pwd) )+1"),
    ('"n = $( (pwd) ) + \'1\'"', "n = $( (pwd) ) + '1'"),
    # Where bash's end cannot be told, the rest is kept as written.
    ("n=$( (pwd) ')'", "n=$( (pwd) ')'"),
    ("n=$( (pwd) # x\n) + '1'", "n=$( (pwd) # x\n) + '1'"),
    # A body the shared scanner ends where bash does is as before.
    ("n=$(wc -l < f)+'1'", "n=$(wc -l < f)+1"),
])
def test_the_evaluated_text_keeps_each_body_to_bashs_end(span, evaluated):
    from approval.detection.arith_code import _evaluated

    assert _evaluated(span) == evaluated


@pytest.mark.parametrize(("text", "found"), [
    # The `$[` stands in bash's body, outside its quotes: the shared scanner's early end read it as single-quoted.
    ("""echo "$( (pwd); echo "'" $[ $(curl -s x) ] "'" )\"""", True),
    ("""let "n = $( (pwd); echo "'" )" 'a[$(curl -s x)]'""", True),
    ("let n=$( (pwd); echo ')' )", False),
])
def test_the_fetch_reading_descends_into_bashs_body(text, found):
    from approval.detection.arith_code import arithmetic_fetch

    assert (arithmetic_fetch(text) is not None) is found


def test_the_dparen_cut_counts_no_parenthesis_of_a_body():
    from approval.detection.arith_code import _closing

    text = "(( (n = $( (pwd); echo 1 ) ) + a[$(docker ps -q)] ))"
    assert _closing(text, 2, "(", ")") == text.rindex("))")


def test_a_word_goes_on_in_double_quotes_after_a_substitution():
    from approval.detection.arith_code import _words

    text = """declare x="$( (pwd); echo '"' )" y[$(docker ps -q)]=1"""
    assert [word for _, _, word in _words(text, 0)] == [
        "declare", """x="$( (pwd); echo '"' )\"""", "y[$(docker ps -q)]=1"]


def test_declaration_frames_are_not_read_where_the_ends_differ():
    from approval.detection.arith_code import _frames

    # A subshell's `)` no longer ends the `$(` early (root fix round): a `case` pattern's `)` still does.
    assert _frames("x=$( case a in a) declare -A m ;; esac ); m[1]=1", {0: "x=", 18: "declare"}) is None
    assert _frames("x=$(pwd); declare -A m; m[1]=1", {0: "x=", 10: "declare"}) is not None
