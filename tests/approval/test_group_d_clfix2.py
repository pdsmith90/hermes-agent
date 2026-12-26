"""Hardening round 3, group (d), fix round 2 of the closed list.

The review of fix round 1 found five must-fix gaps in the closed list's reading of listed programs:

- An option whose value is optional (``grep --color``, ``--colour``, ugrep's ``--context``, ``sort --check``) was
  read as taking the next word, so the option after it was never read (CLFMF1). Such options are a third closed set:
  taken bare or as ``--name=VALUE``, never with the next word.
- A listed program's own options printed characters of their own: ``cat -E`` a ``$`` at each line end, ``cat -v`` a
  ``M-$`` for a byte 0xA4 (CLFMF2). Every listed program now takes a closed option list, each option on it printing
  only the program's input, the command's literal text, digits, blanks and newlines (or a fixed separator that opens
  nothing); text that bash or the program turns into other characters (``echo -e "$x"``, ``printf %b "$x"``) blocks;
  and printed literal text is printable ASCII.
- A ``tr`` SET2 range built ``$``, ``(``, ``)`` or a backtick (``' -/'``, ``A-z``) (CLFMF3). SET2 is read as a
  sequence of closed tokens: the classes, the whole ranges ``a-z``, ``A-Z`` and ``0-9``, plain characters, ``\\n``,
  ``\\t``, and ``-`` only first or last.
- jq's closed form could build any character with ``tojson`` and ``fromjson`` (CLFMF4): both are off the list.
- A ``declare -A`` bash refuses (the name already an indexed or readonly array, or one of bash's own arrays) still
  made the name associative (CLFMF5). A declaration counts only as the first mention of the name, and only for a
  name that holds a lowercase letter.

``group_d_clfix2_rows.jsonl`` holds the review's rows (tag prefixed by its row file), the main check's rows (``m-``)
and this round's own rows (``x2-``), each with the reading it must have: (hardline, remote-exec floor, cron verdict,
gateway verdict).
"""
import json
import pathlib

import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}

_ROWS_FILE = pathlib.Path(__file__).with_name("group_d_clfix2_rows.jsonl")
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
    # An optional value is taken only after `=`: the next word is read as a word of its own.
    ("grep -c --color --filter='*:sh' x f", False),
    ("grep -c --colour --pager=sh x f", False),
    ("grep -c --context --filter=sh x f", False),
    ("grep -c --color x f", True),
    ("grep -c --color=never x f", True),
    ("grep -c --color=always x f", False),       # prints escape sequences of its own
    ("sort --check=quiet f", True),
    ("sort --check --compress-program=sh f", False),
    ("grep -cH --color x 'a[$(id)]'", False),    # the file name grep prints is read again
    # A bare one before `--`: a grep that took the next word as the value would read the word after as an option.
    ("grep -c --color -- --filter='*:sh' f", False),
    ("grep -c --context -- --filter='*:sh' f", False),
    ("grep -c --colour \"--\" --pager=sh f", False),
    ("grep --color -c x f", True),
    ("grep -c -- -x f", True),
])
def test_an_optional_value_never_takes_the_next_word(body, listed):
    from approval.detection.arith_code import _runs_listed

    assert _runs_listed(body) is listed


@pytest.mark.parametrize(("body", "listed"), [
    # Each listed program takes a closed option list: an option that prints characters of its own blocks.
    ("cat -n f", True),
    ("cat -sbu f", True),
    ("cat -E f", False),
    ("cat -v f", False),
    ("cat --show-all f", False),
    ("head -n1 f", True),
    ("head -1 f", True),
    ("head -v f", False),
    ("tail -n +2 f", True),
    ("tail -f f", False),
    ("wc -l f", True),
    ("wc --files0-from=list", False),
    ("ls -1A dir", True),
    ("ls -Q", False),
    ("ls --quoting-style=shell-escape", False),
    ("stat -c %s f", True),
    ("stat -c %N f", False),
    ("id -u", True),
    ("id", False),
    ("date +%s", True),
    ("date -d '2024-01-01' +%s", True),
    ("du -s d", True),
    ("du -sh d", False),
    ("df --output=pcent /", True),
    ("df --output=source /", False),
    ("jq -r '.n' f", True),
    ("jq -C '.n' f", False),
    ("uniq -c", True),
    ("seq -s, -w 1 3", True),
    ("nproc --all", True),
    ("getconf -a", False),
    ("tput -S", False),
    # Printed literal text is printable ASCII, and text an escape-reading program turns into other characters
    # may not come from an expansion. Since the redesign (item 118) no word may expand.
    ("cat <<< 'a[\u00a4(id)]'", False),
    ("echo 'a\tb'", False),
    ('echo -e "$x"', False),
    ('echo "$x"', False),
    ('echo -E "$x"', False),
    ('printf %b "$x"', False),
    ('printf %q "$x"', False),
    ('printf "%s\\n" "$x"', False),
    ("grep -c '\u00e9' f", False),
])
def test_every_listed_program_takes_a_closed_option_list(body, listed):
    from approval.detection.arith_code import _runs_listed

    assert _runs_listed(body) is listed


@pytest.mark.parametrize(("setter", "escapes"), [
    ("shopt -s xpg_echo", True),
    ('"shop"t -s "xp"g_echo', True),  # quoting spells the name: no fixed word to search for
    ("s\\hopt -s x\\pg_echo", True),
    ("$'\\x73hopt' -s $'\\x78pg_echo'", True),
    ("a=sh; b=opt; $a$b -s xpg_echo", True),
    ('eval "sh""opt -s x""pg_echo"', True),
    ("builtin shopt -s xpg_echo", True),
    ("command -p shopt -s xpg_echo", True),
    ("trap 'shopt -s xpg_echo' DEBUG", True),
    ("x=3", False),
    ("cat <<EOF\n$a b\nEOF", False),  # a heredoc's lines are data
    ("command -v jq", False),
])
def test_xpg_echo_makes_echo_read_escapes(setter, escapes):
    """Only a builtin turns xpg_echo on, so echo prints an expansion as it is only where every command of the text
    is named by a literal word that is none of the option-setting or code-running builtins (a closed reading)."""
    from approval.detection.arith_code import arithmetic_unlisted

    found = arithmetic_unlisted(setter + "\n(( n = $(echo \"$x\") ))")
    assert (found is not None) is escapes
    assert arithmetic_unlisted("(( n = $(echo \"$x\") ))") is None
    assert arithmetic_unlisted("(( $(echo \"$x\" | wc -c) > 1 ))") is None


@pytest.mark.parametrize(("set2", "closed"), [
    ("A-Z", True), ("[:upper:]", True), ("xa-z", True), ("0-9", True), ("x-", True), ("-", True), ("\\n", True),
    ("\\t", True), (" ", True), (",", True),
    (" -/", False), (" -0", False), ("A-z", False), ("a-f", False), ("a-z -/", False), ("[x*]", False),
    ("[=a=]", False), ("\\044", False), ("\\\\", False), ("a-z-", True),
])
def test_tr_set2_is_read_as_closed_tokens(set2, closed):
    from approval.detection.arith_code import _tr_closed

    assert _tr_closed(["abc", f"'{set2}'"]) is closed


@pytest.mark.parametrize("name", ["fromjson", "tojson"])
def test_jq_decoders_are_off_the_list(name):
    from approval.detection.arith_code import _JQ_BUILTINS

    assert name not in _JQ_BUILTINS


@pytest.mark.parametrize(("text", "associative"), [
    ("declare -A m; m[$(git rev-parse HEAD)]=1", True),
    ("f() { local -A m; m[$k]=1; }", True),
    ("m=(1); declare -A m; m[$(git rev-parse HEAD)]=1", False),
    ("m[0]=1; declare -A m; m[$(git rev-parse HEAD)]=1", False),
    ("readonly m; declare -A m; m[$(git rev-parse HEAD)]=1", False),
    ("echo $m; declare -A m; m[$(git rev-parse HEAD)]=1", False),
    ("mm=1; declare -A m; m[$(git rev-parse HEAD)]=1", True),
    ("declare -A PIPESTATUS; PIPESTATUS[$(git rev-parse HEAD)]=1", False),
    ("declare -A Map; Map[$(git rev-parse HEAD)]=1", True),
])
def test_a_declaration_counts_only_as_the_first_mention_of_a_lowercase_name(text, associative):
    import re

    from approval.detection import arith_code

    subscript = [match.end() for match in re.finditer(r"\w+\[", text)][-1]  # the last use's subscript
    spans = arith_code.arithmetic_spans(text)
    assert any(start <= subscript < end for start, end in spans) is not associative
