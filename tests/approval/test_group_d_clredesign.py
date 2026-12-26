"""Hardening round 3, group (d): the redesign of the closed list's reading of what listed programs print (item 118).

Two fix rounds in a row left must-fix gaps in the parts that read what an expansion in a listed command's word may
hold: echo's escapes under ``xpg_echo`` set out of sight (``time shopt``, ``case``, an alias, a brace or glob name),
an unclosed opener switching that reading off, printf's length modifiers hiding ``%b``, an exported
``POSIXLY_CORRECT`` for ``/usr/bin/echo``, and ``~-`` / ``~+`` building options. The redesign reads no expansion at
all: in a substitution inside arithmetic, every word of a listed command but its name, each argument, here-string
word and redirection target, must be a literal word, made only of unquoted ``[A-Za-z0-9_.,:=+/%@-]``, single-quoted
printable ASCII and double-quoted printable ASCII without ``$``, the backtick or a backslash but ``\\n`` / ``\\t``.
The one exception is an input redirection's file, which may also be one quoted name (``< "$f"``). The closed option
lists, the tr and jq forms and the printed-text check stay; printf's directives are read as
``%[flags][width][.precision][hjlLtz]*CONV`` with a closed set of conversions.

``group_d_clredesign_rows.jsonl`` holds the second review's rows (``cf2r-``), the main check's rows (``m2-``) and
this round's own (``x3-``), each with the reading it must have: (hardline, remote-exec floor, cron verdict, gateway
verdict).
"""
import json
import pathlib

import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}

_ROWS_FILE = pathlib.Path(__file__).with_name("group_d_clredesign_rows.jsonl")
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


@pytest.mark.parametrize(("word", "text"), [
    ("abc", "abc"), ("-n", "-n"), ("--key=1,2", "--key=1,2"), ("%Y:%m", "%Y:%m"), ("a@b+c/d.e_f", "a@b+c/d.e_f"),
    ("''", ""), ('""', ""), ("'a b'", "a b"), ("'$(x)'", "$(x)"), ("'a\\tb'", "a\\tb"), ("'{}*?[]~!^#'", "{}*?[]~!^#"),
    ('"a b"', "a b"), ('"a\\nb"', "a\\nb"), ('"a\\tb"', "a\\tb"), ("a'b'\"c\"", "abc"), ("\\\n", ""),
    ('"a\\\nb"', "ab"),
    # Not literal: an expansion, a quoting form that builds text, a character that may expand or match, a byte
    # outside printable ASCII, or a backslash that is no line continuation.
    ("$x", None), ('"$x"', None), ("${x}", None), ("$(id)", None), ("`id`", None), ("$'a'", None), ('$"a"', None),
    ("~", None), ("~-", None), ("a=~", None), ("*", None), ("f?", None), ("f[0]", None), ("{a,b}", None),
    ("a}", None), ("a!b", None), ("a^b", None), ("a#b", None), ("a\\b", None), ('"a\\\\b"', None), ('"a\\$b"', None),
    ('"a$"', None), ("'\u00e9'", None), ("'a\tb'", None), ("'a", None), ('"a', None),
])
def test_a_literal_word_is_made_of_closed_segments(word, text):
    from approval.detection.arith_code import _literal_text

    assert _literal_text(word) == text


@pytest.mark.parametrize(("body", "listed"), [
    # Every word of a listed command but its name is a literal word: no expansion's value is read.
    ("wc -l f", True),
    ('cat -- "$f"', False),
    ('echo "$x"', False),
    ('echo -E "$x"', False),
    ("echo ~-", False),
    ("sort -S 1 ~- f", False),
    ("stat -c %s ~+", False),
    ("ls ''{--help,}", False),
    ("pwd ''{--help,}", False),
    ("echo 'a\\tb' | wc -c", True),
    ("echo -e 'a\\nb'", True),
    ("/usr/bin/echo 'a\\nb'", True),
    ("grep -c -e 'a b' f", True),
    ('grep -c -e "$p" f', False),
    ("LC_ALL=C sort f", False),
    # Redirections: an input file may also be one quoted name; every other target is a literal word.
    ('wc -l < "$f"', True),
    ('wc -l < "${f}"', True),
    ('wc -l 0< "$f"', True),
    ('wc -l <"$f"', True),
    ("wc -l < f", True),
    ("wc -l f 2> /dev/null", True),
    ('wc -l < "$d/f"', False),
    ("wc -l < $f", False),
    ('wc -l < "${f:-x}"', False),
    ('wc -l < "$@"', False),
    ('wc -l <> "$f"', False),
    ('wc -l f > "$o"', False),
    ('wc -l <<< "$x"', False),
    ("wc -l <<< 'x'", True),
    ("cat <<'EOF'\n5\nEOF\n", False),
    ('< "$f"', True),  # a command of redirections only runs no program
    # A word of line continuations only is no word, so it cannot stand where printf's format does.
    ("printf \\\n '%q' x", False),
    ("printf \\\n -v x 1", False),
    ("wc -l \\\n < f", True),
    ('wc -l < \\\n "$f"', True),
    ("\\\n wc -l f", True),
])
def test_every_word_of_a_listed_command_is_a_literal_word(body, listed):
    from approval.detection.arith_code import _runs_listed

    assert _runs_listed(body) is listed


@pytest.mark.parametrize(("form", "closed"), [
    ("%d", True), ("%5.2f", True), ("%-08.3e", True), ("%ld", True), ("%lld", True), ("%*d", True), ("%.*s", True),
    ("%s\\n", True), ("%%", True), ("%x%X%o%u%i%c%g%G%a%A%E%F", True), ("%lb", True), ("%b", True), ("%#x", True),
    ("%q", False), ("%Q", False), ("%lq", False), ("%zq", False), ("%n", False), ("%(%s)T", False), ("a%", False),
    ("%y", False), ("-v", False), ("--", False),
])
def test_printf_directives_are_of_a_closed_form(form, closed):
    from approval.detection.arith_code import _runs_listed

    assert _runs_listed(f"printf '{form}' 1") is closed


@pytest.mark.parametrize("setter", [
    "shopt -s xpg_echo", "time shopt -s xpg_echo", "case a in a) shopt -s xpg_echo;; esac",
    "alias s=shopt\ns -s xpg_echo", "export POSIXLY_CORRECT=1", "set -o posix", "",
])
def test_no_shell_state_changes_what_a_literal_echo_prints(setter):
    """echo's printed words hold no escape but ``\\n`` and ``\\t``, so neither ``-e``, ``xpg_echo`` nor
    ``POSIXLY_CORRECT`` changes what it prints; and an expansion blocks whatever the text sets."""
    from approval.detection.arith_code import arithmetic_unlisted

    head = setter + "\n" if setter else ""
    assert arithmetic_unlisted(head + "(( n = $(echo -e 'a\\tb' | wc -c) ))") is None
    assert arithmetic_unlisted(head + "(( n = $(/usr/bin/echo 'a\\nb' | wc -l) ))") is None
    assert arithmetic_unlisted(head + "(( n = $(echo \"$x\") ))") is not None
    assert arithmetic_unlisted(head + "(( n = $(/usr/bin/echo \"$x\") ))") is not None
