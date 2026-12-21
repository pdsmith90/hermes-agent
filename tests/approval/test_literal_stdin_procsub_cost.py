"""The literal-stdin scan reads a stage's process substitutions in linear time (fork, 2026-12-20).

It re-tokenized the stage prefix and re-walked the body once per ``<(``: ``sh `` plus 2,000 ``<(`` took
2.4 s per hardline call, and 16 such stages joined by ``;`` 40 s (final review S2). The verdicts are unchanged.
"""
import time

import pytest

from approval.detection.literal_stdin import literal_stdin_programs
from approval.detection.patterns import detect_hardline_command

_MANY = "sh " + "<(" * 2000


@pytest.mark.parametrize("command, bound", [(_MANY, 0.5), (";".join([_MANY] * 16), 2.0)],
                         ids=["2000 openers", "16 stages of them"])
def test_many_process_substitutions_scan_in_linear_time(command, bound):
    start = time.perf_counter()
    assert list(literal_stdin_programs(command)) == []
    assert time.perf_counter() - start < bound


# What the per-`<(` loop yielded for each, before the rewrite.
_YIELDS = [
    ("sh < <(echo reboot)", ["reboot"]),
    ("source <(echo reboot)", ["reboot"]),
    (". <(printf '%s\\n' reboot)", ["reboot\n"]),
    ("bash <(echo a) <(echo b)", ["a"]),
    ("sh < <(echo x <(echo y))", ["x < (echo y)"]),
    ("sh <(echo reboot", []),
    ("cat <(echo reboot)", []),
    ("sh '<(' <(echo reboot)", []),
    ("bash -s < <(echo reboot)", ["reboot"]),
    ("sh <(echo reboot) | sh < <(echo halt)", ["reboot", "halt"]),
    ("sh < <(echo a) ; bash <(echo b)", ["a", "b"]),
    ("sh < <( (echo a) )", []),
    ("sh < <(echo a))", ["a"]),
    ("sh ) < <(echo a)", []),
    ("diff <(echo a) <(echo b)", []),
    ("sh < <(echo 'a)b')", []),
    ("sh <(nice echo reboot)", ["reboot"]),
    ("sh <(echo $(reboot))", []),
    ("sh " + "<(" * 50, []),
]


@pytest.mark.parametrize("command, expected", _YIELDS)
def test_process_substitution_yields_are_unchanged(command, expected):
    assert list(literal_stdin_programs(command)) == expected


def test_the_hardline_verdict_on_many_openers_is_unchanged():
    assert detect_hardline_command(_MANY) == (False, None)
    assert detect_hardline_command("sh < <(echo reboot) " + "<(" * 2000)[0]


# Fix review S1: every `<(` whose body prints re-tokenized the whole stage prefix, so `sh ` plus 2,000
# `<(echo x)` took 4.9 s per scan (18 KB) and 7,000 took 60 s (63 KB). The prefix is now tokenized once.
_PRINTING = "sh " + "<(echo x)" * 2000 + "; true"


@pytest.mark.parametrize("command, bound", [(_PRINTING, 0.5), ("sh " + "<(echo x)" * 7000 + "; true", 1.5)],
                         ids=["2000 printing bodies", "7000 printing bodies"])
def test_many_printing_process_substitutions_scan_in_linear_time(command, bound):
    start = time.perf_counter()
    assert list(literal_stdin_programs(command)) == ["x"]  # only the first: `sh` then runs it as a script
    assert time.perf_counter() - start < bound


# What the per-`<(` prefix tokenizing yielded, before it was done once per stage.
_PRINTING_YIELDS = [
    (". <(:) . <(echo x)", ["x"]),
    ("at now <(echo a) <(echo b)", ["a", "b"]),
    ("cat <(echo a) . <(echo b)", ["b"]),
    ("X=1 . <(echo a) source <(echo b)", ["a", "b"]),
    ("sh /dev/stdin <(echo a) <(echo b)", ["a", "b"]),
    ("batch " + "<(echo x)" * 3, ["x", "x", "x"]),
    (". " + " . <(echo x)" * 3, ["x", "x", "x"]),
    ("sh -- <(echo a) <(echo b)", ["a"]),
    ("nice sh <(echo a)", ["a"]),
    ("source\t<(echo a)", ["a"]),
    ("sh \\ <(echo x)", []),  # the stripped prefix ends in an escape
    ('sh "<(echo x)" <(echo y)', []),
    ("sh '<(echo a)", []),
    ("sh x\x0b<(echo y)", []),  # str.strip drops \x0b, shlex reads it as part of a word
    ("sh '' <(echo a)", []),
    ("bash -o pipefail <(echo a)", ["a"]),  # fix round 6: pipefail is -o's value, so <(…) is the script
    ("bash -c x <(echo a)", []),
    ("cat >< <(echo a)", []),
]


@pytest.mark.parametrize("command, expected", _PRINTING_YIELDS)
def test_printing_process_substitution_yields_are_unchanged(command, expected):
    assert list(literal_stdin_programs(command)) == expected


@pytest.mark.parametrize("text", [
    "sh <(echo x)<(echo y) '<(' \"a\\\"b\" c\\ d \\\\ ''", "a\x0bb\xa0c \t<<>>x>'q'\"r\\$\"", "x'\\'' \"\\x\" \\",
    "bash -o x -c y -- <( z", "'' \"\" '\"' \"'\" <> <<<", "\\\n a\\\tb",
])
def test_the_one_pass_tokens_match_shlex_at_every_end(text):
    from approval.detection.literal_stdin import _PrefixTokens
    from approval.detection.patterns import _shell_segment_tokens

    for start in range(len(text) + 1):
        lexer = _PrefixTokens(text, start)
        for end in range(start, len(text) + 1):
            while lexer.pos < end:
                lexer._step(text[lexer.pos])
                lexer.pos += 1
            partial = "".join(lexer.chars) if lexer.state in "ac" and (lexer.chars or lexer.quoted) else None
            tokens = None if lexer.state in "'\"\\" else lexer.tokens + ([partial] if partial is not None else [])
            assert tokens == _shell_segment_tokens(text[start:end], 0), (text, start, end)
