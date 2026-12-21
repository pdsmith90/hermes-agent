"""Literal text a shell reads from its stdin, for the hardline floor (fork, 2026-12-20).

``echo reboot | sh``, ``printf '%s\\n' reboot | bash -s``, ``sh <<< reboot``, ``echo reboot | at now`` and
``sh < <(echo reboot)`` run ``reboot`` exactly as the plain command does, but the command-position walk reads
``reboot`` as echo's argument. When the text is literal (no expansion or substitution in the producing
command), :func:`literal_stdin_programs` yields it so the hardline floor reads it as a command of its own.
Text computed at run time stays out of reach. Heuristic hardening, not a security boundary.
"""

import itertools
import re

# Programs that run their stdin as shell commands when they get no script or -c string: the shells,
# `source /dev/stdin`, and at / batch (they queue the text for sh).
_QUEUEING = frozenset({"at", "batch"})
_PRINTF_CONVERSION_RE = re.compile(r"%[-+ #0]*\d*(?:\.\d+)?([sbdiqcxXouaAeEfgG%])")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "a": "", "b": "", "f": "", "v": "", "e": ""}
_EXPANSION_RE = re.compile(r"[$`]")
_PROCSUB_RE = re.compile(r"<\s*<\(|(?<![<>])<\(")
# Cheap prefilters before any tokenizing: a word that may run stdin, and a stage that may print literal text.
_MAY_FEED_SHELL_RE = re.compile(r"(?<![\w.-])(?:[a-z]*sh|nu|xonsh|elvish|at|batch|source|\.)(?![\w-])", re.IGNORECASE)
_PRINTER_RE = re.compile(r"\s*(?:\S*/)?['\"]?(?:echo|printf)\b", re.IGNORECASE)


def _decode(text: str) -> str:
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(0)), text)


def _printed(argv: list[str]) -> str | None:
    """What a literal ``echo`` / ``printf`` argv prints, or None for any other program."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection

    name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower() if argv else ""
    args = argv[1:]
    if name == "echo":
        while args and re.fullmatch(r"-[neE]+", args[0]):
            args = args[1:]
        return _decode(" ".join(args))  # dash's echo decodes escapes without -e
    if name != "printf" or not args or args[0].startswith("-"):
        return None
    fmt, values, out = _decode(args[0]), args[1:], []
    for _ in range(64):
        def convert(match):
            if match.group(1) == "%":
                return "%"
            return values.pop(0) if values else ""
        out.append(_PRINTF_CONVERSION_RE.sub(convert, fmt))
        if not values or not _PRINTF_CONVERSION_RE.search(fmt):
            break
    return "".join(out)


def _reads_stdin_program(argv: list[str]) -> bool:
    """Whether *argv* is a shell (or at / batch, or ``source /dev/stdin``) that runs its stdin."""
    from approval.detection.patterns import _SHELL_NAMES, _bash_exec_payload, _deobfuscate_shell_word_for_detection
    from approval.detection.stdin_programs import _STDIN_PATHS

    if not argv:
        return False
    name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower()
    if name in _QUEUEING:
        return True
    if name in ("source", "."):
        return len(argv) > 1 and argv[1] in _STDIN_PATHS
    if name not in _SHELL_NAMES:
        return False
    found, _ = _bash_exec_payload(argv[1:])
    words = [word for word in argv[1:] if not word.startswith(("-", "+")) and not re.fullmatch(r"\d*[<>]+&?\d*", word)]
    return not found and (not words or words[0] in _STDIN_PATHS)


def literal_stdin_programs(command: str):
    """Literal text that a shell in *command* reads from a pipe, a here-string or a process substitution."""
    from approval.detection.patterns import _shell_segment_tokens
    from approval.detection.wrappers import _wrapper_prefix_end

    def argv(segment: str) -> list[str]:
        segment = segment.strip()
        return _shell_segment_tokens(segment, _wrapper_prefix_end(segment, 0)) or []

    if not _MAY_FEED_SHELL_RE.search(command):
        return
    stages = _pipeline_stages(command)
    for left, right in itertools.pairwise(stages):
        if left is not None and right is not None and _MAY_FEED_SHELL_RE.search(right) \
                and _PRINTER_RE.match(left) and not _EXPANSION_RE.search(left) \
                and _reads_stdin_program(argv(right)) and (text := _printed(argv(left))):
            yield text
    for stage in stages:
        if stage is None or "<" not in stage or _EXPANSION_RE.search(stage):
            continue
        tokens = argv(stage) if "<<<" in stage else []
        if "<<<" in tokens and _reads_stdin_program(tokens[:tokens.index("<<<")]):
            index = tokens.index("<<<") + 1
            if index < len(tokens):
                yield tokens[index]
        closing = _closing_parens(stage) if "(" in stage else {}
        for match in _PROCSUB_RE.finditer(stage):
            # The prefix is tokenized only for a closed body that prints: once per `<(` was quadratic.
            end = closing.get(match.end() - 1)
            if end is None or not (text := _printed(argv(stage[match.end():end]))):
                continue
            head = argv(stage[:match.start()])
            if _reads_stdin_program(head) or (bool(head) and head[-1] in ("source", ".")):
                yield text


def _closing_parens(text: str) -> dict[int, int]:
    """Offset of each `(` in *text* -> offset of the `)` that brings its depth back to zero, in one pass."""
    opened: list[int] = []
    closing: dict[int, int] = {}
    for index, char in enumerate(text):
        if char == "(":
            opened.append(index)
        elif char == ")" and opened:
            closing[opened.pop()] = index
    return closing


def _pipeline_stages(command: str) -> list[str | None]:
    """The top-level simple commands of *command* in order; None stands between two commands that a
    `|` does not join (so a pair of neighbours is a pipe only when neither side is None)."""
    from approval.detection.parser_budget import _scan_shell

    stages: list[str | None] = []
    start = 0
    for kind, i, j, quote in _scan_shell(command, comments=True):
        if kind == "comment" or (kind == "char" and quote is None and command[i] in ";&|\n"):
            stages.append(command[start:i])
            single_pipe = command[i] == "|" and command[i + 1:i + 2] != "|" and command[i - 1:i] != "|"
            if not single_pipe:
                stages.append(None)
            start = j
    stages.append(command[start:])
    return stages
