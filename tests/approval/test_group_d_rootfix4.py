"""Hardening round 3, group (d), root fix round 4: the cut, split heredoc operators, the readers outside the detection
variants, and two costs (RT3MF1-RT3MF4, RT3L1-RT3L3).

- The unterminated-body cut stops a reading only when the opener's ``cat`` or ``tee`` is the text's first command: a
  prefix line (``trap …``, ``hash -p …``, ``alias …``), a ``;``/``&&``/``||`` segment or an assignment before it can
  change what runs, so the text keeps the fail-closed span and the fallback re-read (RT3MF1, RT3MF2).
- Bash joins backslash-newlines before it reads an operator, so ``<\\⏎<`` is ``<<``: every opener scan reads it so
  (``parser_budget`` and ``shell_heredoc``), and a split ``<<<`` or ``<\\⏎(`` it does not read is the human-only
  finding (RT3MF3).
- The osascript reader and the interpreter-flag readers (awk, ``python -c`` and the rest) read every detection
  source (``parser_budget.detection_sources``): a quote in a body bash reads as data cannot hide the command after
  its terminator from them (RT3MF4).
- ``heredoc_bodies`` stops past its last opener, and ``_construct_end`` charges the parser budget (RT3L1, RT3L2).
- ``case`` after a plain word holding ``= * ? , + : @ %`` is an argument word (RT3L3; bash reads no reserved word
  there).

``group_d_rootfix4_rows.jsonl`` holds the review's finding rows and controls, the coordinator's ``x3``, ``z`` and
``z2`` rows, this round's entry-point rows and siblings with their twins, each with the reading it must have:
(hardline, remote-exec floor, cron verdict, gateway verdict).
"""
import json
import pathlib

import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}

_ROWS_FILE = pathlib.Path(__file__).with_name("group_d_rootfix4_rows.jsonl")
_ROWS = [json.loads(line) for line in _ROWS_FILE.read_text(encoding="utf-8").splitlines()]
_BODY = "echo \"$( case a in a) echo \"'\" ;; esac )\"; let \"n = a[$(docker ps -q)]\" # '"


def _verdict(command, monkeypatch, env):
    for var in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE",
                "HERMES_EXEC_ASK", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(gate, "_human_decision", lambda *a, **k: {"approved": False, "status": "ASK"})
    result = gate.check_all_command_guards(command, "local")
    return "allow" if result.get("approved") else "ask" if result.get("status") in ("ASK", "pending_approval") else "block"


@pytest.mark.parametrize(("command", "expected"), [pytest.param(r["cmd"], r["want"], id=r["tag"]) for r in _ROWS])
def test_row_verdict(command, expected, monkeypatch):
    assert [detect_hardline_command(command)[0], detect_remote_exec_command(command)[0],
            _verdict(command, monkeypatch, _CRON), _verdict(command, monkeypatch, _GATEWAY)] == expected


@pytest.mark.parametrize(("text", "body"), [
    ("cat > /x/check.sh << 'SCRIPT_END'\nset -u\n", (34, True)),
    ("\n  cat > f <<'E'\nhi\n", (17, True)),
    ("tee x.sh <<'E'\nhi\n", (15, True)),
    # RT3MF1, RT3MF2: a prefix line, a segment or an assignment before the owner keeps the full reading.
    ("mkdir -p /x && cat >/x/a.sh <<EOF\n(( n < 2 ))\n", (34, False)),
    ("x=1 cat >f <<'E'\nhi\n", (17, False)),
    ("trap ./x.sh EXIT; cat > x.sh <<'E'\nhi\n", (35, False)),
    ("hash -p /bin/bash cat; cat <<'E'\nhi\n", (33, False)),
    ("echo hi\ncat > f <<'E'\nhi\n", (22, False)),
])
def test_the_cut_needs_the_owner_first(text, body):
    from approval.detection.parser_budget import unterminated_body

    assert unterminated_body(text) == body


@pytest.mark.parametrize(("command", "untold"), [
    ("cat > f.sh <<'E'\n" + _BODY, False),
    ("trap ./f.sh EXIT; cat > f.sh <<'E'\n" + _BODY, True),
    ("hash -p /bin/bash cat; cat <<'E'\n" + _BODY, True),
    ("shopt -s expand_aliases\nalias cat=source\ncat <<'E'\n" + _BODY, True),
    ("PATH=/tmp/x cat <<'E'\n" + _BODY, True),
])
def test_the_written_reading_stops_only_where_the_owner_is_first(command, untold):
    from approval.detection.arith_code import written_untold

    assert written_untold(command) is untold


@pytest.mark.parametrize(("text", "joined"), [
    ("<<", (2, 2, 2)), ("<\\\n<", (2, 4, 4)), ("<\\\n\\\n<'E'", (2, 6, 6)), ("<\\\n<<x", (3, 5, 5)),
    ("<<\\\n<x", (3, 5, 5)), ("<\\\nf", (1, 1, 3)), ("<f", (1, 1, 1)),
])
def test_joined_angles_reads_the_run_bash_reads(text, joined):
    from approval.detection.parser_budget import joined_angles, opener_text

    assert joined_angles(text, 0) == joined
    assert opener_text(text) is (joined[0] > 1 or "\\\n" in text)


@pytest.mark.parametrize(("text", "bodies", "suspect"), [
    # RT3MF3: a split `<<` opens a body as its twin does.
    ("cat <\\\n<'E'\nit's\nE\nmkfs.ext4 /dev/sda1", [(12, 17, 18, True)], None),
    ("cat <<'E'\nit's\nE\nmkfs.ext4 /dev/sda1", [(10, 15, 16, True)], None),
    ("cat <\\\n\\\n<-'E'\n\tit's\n\tE\nx", [(15, 21, 23, True)], None),
    ("cat <<E\\\nF\nit's\nEF\nx", [(11, 16, 18, False)], None),
    ("git commit -F - <\\\n<\\\n-'E'\n\tit's\n\tE\nx", [(27, 33, 35, True)], None),
    # A split `<<<`, a split `<(`: not read here, human-only.
    ("cat <\\\n<<x\nhi", [], 4),
    ("cat <<\\\n<x\nhi", [], 4),
    ("cat <\\\n(echo)\nhi", [], 4),
    # A `<` before a backslash-newline and a file name is the `<` redirection.
    ("cat <\\\nfile\nhi", [], None),
])
def test_the_heredoc_reader_joins_a_split_operator(text, bodies, suspect):
    from approval.detection.parser_budget import heredoc_bodies

    assert heredoc_bodies(text) == (bodies, suspect)


def test_the_split_blind_scan_takes_out_one_more_source():
    from approval.detection.parser_budget import _split_blind_bodies, heredocs_blanked

    command = "echo \"x\" <\\\n<E\nit's\nE\nrm -rf /"
    assert _split_blind_bodies(command) == [(15, 20, 21, False)]
    assert "echo \"x\" <\\\n<E\nE\nrm -rf /" in heredocs_blanked(command)
    assert _split_blind_bodies("a <<'E'\nb\nE\n") == []


@pytest.mark.parametrize(("text", "parsed"), [
    ("cat <\\\n<'E'\nx\nE\n", (11, "E", False, True)),
    ("cat <<\\\n-'E'\nx\nE\n", (12, "E", True, True)),
    ("cat <<E\\\nF\nx\nEF\n", (10, "EF", False, False)),
    ("cat <\\\n< 'E'\nx\nE\n", (12, "E", False, True)),
    ("cat <<'E'\nx\nE\n", (9, "E", False, True)),
    ("cat <\\\n<\nx\n", None),
])
def test_the_shell_heredoc_scan_joins_a_split_operator(text, parsed):
    from approval.detection.shell_heredoc import _parse_joined_operator

    assert _parse_joined_operator(text, 4) == parsed


def test_the_shell_heredoc_scan_reads_a_split_here_string_as_one():
    from approval.detection.shell_heredoc import _scan_heredoc_command_unit

    # Fix commit: a split `<<<` is a here-string (it was an unknown operator in the tests commit).
    assert _scan_heredoc_command_unit("cat <\\\n<<x\nhi", 0)[1:3] == ([], False)
    # The readers that take body text out read no split opener (split=False), as before round 4.
    assert _scan_heredoc_command_unit("cat <\\\n<'E'\nx\nE\n", 0, split=False)[1] == []
    assert _scan_heredoc_command_unit("cat <\\\n<'E'\nx\nE\n", 0)[1] == [("E", False, True, 4)]


def test_the_untold_readers_do_not_read_a_split_opener():
    from approval.detection.arith_code import _bash_end, _told_end

    assert _told_end("echo $(cat <<E\nhi\nE\n)", 7) == 21
    assert _told_end("echo $(cat <\\\n<E\nhi\nE\n)", 7) is None
    assert _bash_end("cat <\\\n<E\nx\nE\n", 0) is None


@pytest.mark.parametrize(("text", "argument"), [
    ("grep -rn --include=*.py case", True), ("x=1 case", True), ("a?b case", True), ("a,b case", True),
    ("a+b case", True), ("a:b case", True), ("a@b case", True), ("a%b case", True),
    # RT2MF2's NAME forms stay untold.
    ("coproc a=b case", False), ("function a*b case", False), ("time a=b case", False), ("coproc a!b case", False),
    ("echo a!b case", False),
])
def test_case_after_a_plain_word_with_these_characters_is_an_argument(text, argument):
    from approval.detection.arith_code import _argument_word

    assert _argument_word(text, 0, len(text) - 4) is argument


def test_the_detection_sources_take_each_body_out():
    from approval.detection.parser_budget import detection_sources

    command = "git commit -F - <<'E'\nfix: don't crash\nE\nawk 'BEGIN{system(\"x\")}'"
    sources = detection_sources(command)
    assert sources[0] == command
    assert "git commit -F - <<'E'\nE\nawk 'BEGIN{system(\"x\")}'" in sources
    assert "git commit -F - <<'E'\nfix: don t crash\nE\nawk 'BEGIN{system(\"x\")}'" in sources
    assert detection_sources("echo hi") == ("echo hi",)


@pytest.mark.parametrize(("command", "found"), [
    ("git commit -F - <<'E'\nfix: don't crash\nE\nosascript -e 'do shell script \"docker ps -q\"'", True),
    ("git commit -F - <<'E'\nfix: don't crash\nE\nosascript <<'S'\ndo shell script \"docker ps -q\"\nS", True),
    ("git commit -F - <<'E'\nfix: don't crash\nE\nls", False),
])
def test_the_osascript_reader_reads_past_a_body_quote(command, found):
    from approval.detection.applescript import classify_osascript

    assert bool(classify_osascript(command)) is found


@pytest.mark.parametrize(("command", "description"), [
    ("git commit -F - <<'E'\nfix: don't crash\nE\nawk 'BEGIN{system(\"docker ps -q\")}'",
     "awk program runs a shell command (system() or a command pipe)"),
    ("cat <<'E'\nit's\nE\npython3 -c 'import os; os.system(\"docker ps -q\")'", "script execution via -e/-c flag"),
])
def test_the_interpreter_flag_readers_read_past_a_body_quote(command, description):
    from approval.detection.patterns import _iter_dangerous_descriptions

    assert description in _iter_dangerous_descriptions(command)


def test_construct_end_charges_the_parser_budget(monkeypatch):
    from approval.detection import parser_budget

    calls = []
    monkeypatch.setattr(parser_budget, "charge", calls.append)
    assert parser_budget._construct_end("x ${a b", 4, "{", None) == (7, False)
    assert calls == [3]


def test_a_split_opener_joins_only_as_far_as_its_word(monkeypatch):
    from approval.detection import parser_budget

    calls = []
    monkeypatch.setattr(parser_budget, "charge", calls.append)
    command = "cat " + "<\\\n<E " * 500 + "\nE\n"
    assert parser_budget._opener_match(command, 4) == (False, "E", 9)
    assert sum(calls) < 200  # the window, not the 3,000-character line


@pytest.mark.parametrize(("text", "nested"), [
    ("$(( $(cat <<E\nx\nE\n) ))", True), ("$(( $(cat <\\\n<E\nx\nE\n) ))", True),
    ("$(( $(cat <\\\n<<x) ))", False), ("$(( 1 <\\\n< 2 ))", False),
])
def test_a_split_opener_in_arithmetic_is_unplaced(text, nested):
    from approval.detection.parser_budget import _nested_opener, heredoc_bodies

    assert _nested_opener(text, 2, len(text)) is nested
    assert heredoc_bodies(text) == ([], 0 if nested else None)


def test_a_text_with_a_split_opener_has_no_body_masked():
    from approval.detection.arith_code import _nonrunner_bodies
    from approval.detection.shell_heredoc import data_heredoc_bodies, strip_inert_heredoc_bodies

    command = "cat <\\\n<'E'\nchmod -R 777 /etc\nE\n"
    assert data_heredoc_bodies(command) == []
    assert _nonrunner_bodies(command) == []
    assert strip_inert_heredoc_bodies(command) == command
    assert data_heredoc_bodies("cat <<'E'\nchmod -R 777 /etc\nE\n") != []
