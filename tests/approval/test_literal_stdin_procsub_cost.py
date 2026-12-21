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
