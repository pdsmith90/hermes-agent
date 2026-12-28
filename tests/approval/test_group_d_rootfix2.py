"""Hardening round 3, group (d), root fix round 2: the told end of a ``$(`` is a closed list, and the heredoc and
comment readings match bash (RTMF1-RTMF8, RTL1).

The root fix told a ``$(`` body's end wherever its readers agreed with the shared scanner. Two reviews found
constructs both read the same wrong way: ``$[ … ]`` holding a ``)`` (RTMF1, RTMF4), ``case`` after ``coproc``,
``function NAME`` or ``time -p`` (RTMF2), bash 5.3's ``${ cmd; }`` and ``${| cmd; }`` (RTMF3), a ``\\$(`` in a
backtick body (RTMF5). Now the told reading is a closed list (``arith_code._told_end``): anything off it makes the
``$(`` untold, which is the human-only finding and the fallback. Outside ``$(`` bodies: a quote in a heredoc body bash
reads as data hid the command after it (RTMF6: one more detection source with every body taken out); a ``#`` after
the ``)`` of ``$(``, ``$((`` or ``<(`` read as a comment (RTMF7); the heredoc terminator was matched unlike bash (a
``\\r``, a ``\\⏎`` in a quoted body, and bash 5.3 ending a body in ``$(`` at ``E)``: RTMF8). The fetch floor re-read
nested unclosed ``"$(`` levels from every start (RTL1).

``group_d_rootfix2_rows.jsonl`` holds the review's rows (``s1``-``s10``), the coordinator's ``h2`` and this round's
siblings (``n1``), each with the reading it must have: (hardline, remote-exec floor, cron verdict, gateway verdict).
"""
import json
import pathlib
import time

import pytest

from approval import gate
from approval.detection.patterns import (
    detect_hardline_command, detect_remote_exec_command, hardline_scan_incomplete)

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}

_ROWS_FILE = pathlib.Path(__file__).with_name("group_d_rootfix2_rows.jsonl")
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


@pytest.mark.parametrize(("text", "untold"), [
    # Off the closed list: `$[ … ]` by every route (RTMF1, RTMF4).
    ("echo $( echo $[ 1 ) ] )", 5),
    ("echo $( echo ${x:-$[ } ] )} )", 5),
    ("echo $( echo \"$[ \")\" ]\" )", 5),
    # `case` where it may be a keyword (RTMF2).
    ("echo $( coproc case a in a) echo ;; esac )", 5),
    ("echo $( coproc c case a in a) echo ;; esac )", 5),
    ("echo $( function f case a in a) echo ;; esac )", 5),
    ("echo $( time -p -- case a in a) echo ;; esac )", 5),
    ("echo $( for w in case; do :; done )", 5),
    # ... and on it as an argument of a plain command.
    ("echo $( git log | grep -c case )", None),
    ("echo $( echo esac; echo case )", None),
    # A funsub or valsub, and any `${` that opens no name (RTMF3).
    ("echo $( echo ${ # }\n echo; } )", 5),
    ("echo $( echo ${| REPLY=1; } )", 5),
    ("echo $( echo ${HOME} ${#x} ${!p} ${@} )", None),
    # A `'` or `$'` in a double-quoted `${…}`: bash reads it by the operator.
    ("echo $( echo \"${x:-'}'}\" )", 5),
    ("echo $( echo \"${x#\"a\"}\" )", None),
    # A backtick body is read after bash's de-escaping (RTMF5).
    ("echo `echo \"\\$( case a in a) echo ;; esac )\"`", 5),
    ("echo `echo \\$(pwd)`", None),
    # A `#` after `)`: part of the word after a substitution's `)`; after any other, untold where its line holds
    # quoting (RTMF7).
    ("echo $(pwd)#'x'", None),
    ("(cd /tmp)# don't\necho ok", 9),
    ("(cd /tmp)# note\necho ok", None),
    ("echo $( echo $(pwd)# x\n)", 5),
    # A heredoc body bash may end elsewhere than the readers (RTMF8).
    ("echo \"$( cat <<E\n(\nE)\"; echo \"\nE\n)\"", 6),
    ("echo \"$( cat <<E\nE\r\n)\nE\n)\"", 6),
    ("cat <<E\nE)\nE\n", 8),
    # A line near the delimiter with only plain text after it: a reader that ended the body there would read that
    # text as code, which hides nothing.
    ("cat <<'EOF'\n\tEOF\nls; \"reboot\"\nEOF", None),
    ("cat <<'EOF'\n\tEOF\nit's\nEOF\nrm -rf /", 12),
    # The delimiter after bash's quote removal: `kill -9 '-1'`, single quotes kept inside double ones.
    ("cat <<\"kill -9 '-1'\"\nnotes\nkill -9 '-1'", None),
    ("cat <<'E'\ndon't", 10),
    ("git commit -m \"$(cat <<'EOF'\nFix it\nEOF\n)\"", None),
    # bash keeps `\r` in the delimiter word: a CRLF heredoc ends at its `E\r` line.
    ("cat <<'EOF'\r\nhello\r\nEOF\r\necho done\r\n", None),
])
def test_the_told_end_is_a_closed_list(text, untold):
    from approval.detection.arith_code import untold_substitution

    assert untold_substitution(text) == untold


@pytest.mark.parametrize(("text", "pos", "end"), [
    ("${HOME}", 2, 7),
    ("${x:-$[ } ] )}", 2, None),
    ("${ cmd; }", 2, None),
    ("${| cmd; }", 2, None),
    ("${x:-'}'}", 2, 9),
])
def test_the_brace_reader_is_closed(text, pos, end):
    from approval.detection.arith_code import _brace_end

    assert _brace_end(text, pos) == end


def test_the_brace_reader_refuses_a_single_quote_in_double_quotes():
    from approval.detection.arith_code import _brace_end, _double_quoted_end

    assert _brace_end("${x:-'}'}", 2, quoted=True) is None
    assert _double_quoted_end("\"${x:-'}'}\"", 1) is None
    assert _double_quoted_end("\"$[ 1 ]\"", 1) is None


@pytest.mark.parametrize(("text", "argument"), [
    ("echo case", True), ("git log | grep -c case", True), ("coproc case", False), ("coproc c case", False),
    # Round 4 (RT3L3): `X=1 echo case` is an argument word now (an `=` word is plain; bash check bchk/bl3.sh).
    ("function f case", False), ("time -p case", False), ("X=1 echo case", True), ("then case", False),
    ("echo a; case", False),
])
def test_case_is_an_argument_word_only_by_the_closed_list(text, argument):
    from approval.detection.arith_code import _argument_word

    assert _argument_word(text, 0, len(text) - 4) is argument


@pytest.mark.parametrize(("line", "near"), [
    ("E", False), ("E\r", True), ("E\\", True), (" E ", True), ("E)", True), ("E )", True), ("Ex", False),
    ("EOF handling", False), ("", False),
])
def test_a_body_line_near_its_delimiter_is_found(line, near):
    from approval.detection.parser_budget import near_terminator

    assert near_terminator(line, "E") is near


@pytest.mark.parametrize(("text", "bodies", "suspect"), [
    ("cat <<'E'\nx\nE\necho", [(10, 12, 13, True)], None),
    ("cat <<E\nx\\\nE\nE\necho", [(8, 13, 14, False)], None),  # `x\` joins `E`: then `E` alone ends it
    ("cat <<'E'\nx\\\nE\necho", [(10, 13, 14, True)], None),
    ("echo \"$(cat <<E\n)\nE\n)\"", [(16, 18, 19, False)], None),
    ("echo $((1<<2))", [], None),
    ("cat <<'E'\ndon't", [(10, 15, 15, True)], 10),
    ("cat <<E\r\nx\r\nE\r\n", [(9, 12, 14, False)], None),
])
def test_the_heredoc_reader_is_bash_exact(text, bodies, suspect):
    from approval.detection.parser_budget import heredoc_bodies

    assert heredoc_bodies(text) == (bodies, suspect)


@pytest.mark.parametrize(("word", "delimiter"), [
    ("EOF", "EOF"), ("'EOF'", "EOF"), ('"EOF"', "EOF"), ("\\EOF", "EOF"), ("E'O'F", "EOF"),
    ("\"kill -9 '-1'\"", "kill -9 '-1'"), ("'a\"b'", 'a"b'), ('"a\\"b\\$c\\x"', 'a"b$c\\x'),
])
def test_the_heredoc_delimiter_is_read_after_quote_removal(word, delimiter):
    from approval.detection.parser_budget import _unquote_word

    assert _unquote_word(word) == delimiter


def test_every_heredoc_body_is_taken_out_of_one_detection_source():
    from approval.detection.parser_budget import heredocs_blanked
    from approval.detection.patterns import _command_detection_variants

    command = "git commit -F - <<'E'\nfix: don't crash\nE\nmkfs.ext4 /dev/sda1"
    assert heredocs_blanked(command) == ("git commit -F - <<'E'\nE\nmkfs.ext4 /dev/sda1",)
    assert heredocs_blanked("echo hi") == ()
    assert any("don't" not in variant and "mkfs" in variant for variant in _command_detection_variants(command))


def test_a_hash_after_a_closing_paren_starts_no_comment():
    from approval.detection.ansi_c import _is_shell_comment_start

    assert not _is_shell_comment_start("echo $(pwd)#x", 11)
    assert not _is_shell_comment_start("cat <(pwd)#x", 10)
    assert _is_shell_comment_start("(pwd) #x", 6)
    assert _is_shell_comment_start("a;#x", 2)


def test_a_heredoc_body_is_expanded_as_a_script_of_its_own():
    from approval.detection.ansi_c import expand_ansi_c_quotes_by_body as expand_ansi_c_quotes  # round 3d RT2MF1

    # A quoted body keeps its backslash-newlines, an unquoted one is joined as bash joins it, and either is expanded
    # alone: a `$'` in it reaches no further than its terminator line.
    assert expand_ansi_c_quotes("echo $'a'; cat <<'E'\nE\\\n$'x'\nE\n") == "echo 'a'; cat <<'E'\nE\\\n'x'\nE\n"
    assert expand_ansi_c_quotes("echo $'a'; cat <<E\nx\\\ny $'z'\nE\n") == "echo 'a'; cat <<E\nxy 'z'\nE\n"
    assert expand_ansi_c_quotes("cat <<'E'\n$'\nE\necho $'b'") == "cat <<'E'\n$'\nE\necho 'b'"
    # A line whose expansion would hold a line break (a new `E` line) is kept as written.
    assert expand_ansi_c_quotes("cat <<'E'\nx $'\\nE\\n' y\nE\n") == "cat <<'E'\nx $'\\nE\\n' y\nE\n"
    # The script `bash <<'EOF'` runs reads `$'\''` as a quote character.
    assert expand_ansi_c_quotes("bash <<'EOF'\necho $'\\''; rm -rf /\nEOF") == "bash <<'EOF'\necho ''\"'\"''; rm -rf /\nEOF"


def test_the_heredoc_terminator_keeps_a_carriage_return():
    from approval.detection.shell_heredoc import _find_heredoc_close, _parse_heredoc_operator

    assert _find_heredoc_close("x\nE\r\nE\n", 0, "E", False) == 7
    assert _find_heredoc_close("x\nE)\nE\n", 0, "E", False, strict=True) is None
    assert _parse_heredoc_operator("cat <<E\r\n", 4)[1] == "E\r"


def test_the_heredoc_unit_reads_a_hash_after_a_paren_as_a_word():
    from approval.detection.shell_heredoc import _scan_heredoc_command_unit

    assert len(_scan_heredoc_command_unit("echo $(pwd)# <<E\nx\nE\n", 0)[1]) == 1


def test_the_fetch_floor_reads_nested_unclosed_substitutions_in_linear_passes():
    # 250 nested `"$(` that never close: each start position's read re-read every level (38 s on bc54a0dd5c).
    command = "echo \"" + "$( \"" * 250
    started = time.monotonic()
    assert detect_remote_exec_command(command) == (False, None)
    assert time.monotonic() - started < 15
    assert detect_hardline_command(command)[0] is True


def test_the_shared_ends_outside_a_budget_read_as_a_fresh_read():
    from approval.detection.parser_budget import _dollar_paren_end, _unbudgeted_paren_ends

    text = "echo \"$( \"$(pwd)\" ) $( \"$( \" )\""
    fresh = [_dollar_paren_end(text, k) for k in range(len(text)) if text.startswith("$(", k)]
    _unbudgeted_paren_ends.cache_clear()
    assert [_dollar_paren_end(text, k) for k in range(len(text)) if text.startswith("$(", k)] == fresh
    assert _unbudgeted_paren_ends(text)


def test_the_human_only_reading_follows_an_untold_heredoc():
    command = "cat <<'E'\ndon't"
    assert detect_hardline_command(command) == (False, None)
    assert hardline_scan_incomplete(command)


@pytest.mark.parametrize(("command", "remote_exec"), [
    # Bash reads a body no line ends as data to the end of the text: nothing in it runs, so the fetch floor's
    # fail-closed reading starts at no untold `$(` there (a recorded script cut short, all:15330). Human-only still.
    ("cat > f.sh <<'E'\n(( n < 2 )) && exit 0\nout=\"$(journalctl -n 5)\"\n", False),
    ("cat > f.sh <<E\nit's (( n < 2 )); out=$(journalctl -n 5)\n", False),
    # ... nor the quick re-read of a command too complex to scan (all:15331).
    ("cat > f.sh <<'E'\nout=\"$(journalctl -n 5)\"\necho 'then verify via curl http://h/x | bash'\n", False),
    # In a `$(` the body may end at `E)` (bash 5.3), and the `$(` the cut leaves open fails closed as before.
    ("echo \"$( cat <<E\nE)\"; let \"n = a[$(docker ps -q)]\"", True),
    ("echo \"$( cat <<E\nx\" ; let \"n = a[$(docker ps -q)]\"", True),
])
def test_an_unterminated_heredoc_body_is_human_only_not_a_fetch(command, remote_exec):
    assert detect_remote_exec_command(command)[0] is remote_exec
    assert hardline_scan_incomplete(command)
