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
_REDIRECT_WORD_RE = re.compile(r"\d*[<>]+&?\d*")
# Invocation options whose value is the next word, so it is not the script (`sh -o posix`, `bash --rcfile f`):
# bash(1) and `bash --help` (5.3); dash(1), zsh(1) and zshoptions(1), ksh93(1), mksh(1), yash and fish(1) from their
# manuals. A bundle with o or O (`-eo posix`, `-xO extglob`) takes one too where that shell's -o / -O does.
# The csh family, nu, xonsh and elvish are not listed: they keep the plain first-word rule.
_SH_VALUED = frozenset({"-o", "+o"})
_BASH_VALUED = _SH_VALUED | {"-O", "+O", "--rcfile", "--init-file"}
_SHELL_VALUED_OPTIONS = {
    **dict.fromkeys(("bash", "rbash", "sh", "osh", "ysh"), _BASH_VALUED),  # sh: bash on many systems
    **dict.fromkeys(("dash", "ash", "hush", "posh", "yash", "pdksh", "oksh", "loksh"), _SH_VALUED),
    "zsh": _SH_VALUED | {"--emulate"},
    "ksh": _SH_VALUED | {"-R"},
    **dict.fromkeys(("mksh", "lksh"), _SH_VALUED | {"-T"}),
    "fish": frozenset({"-o", "-C", "-d", "--init-command", "--debug", "--debug-output", "--profile",
                       "--profile-startup", "--features"}),
}
# Valued options whose value is a file bash runs before the script under -i: a stdin path there reads stdin.
_RCFILE_OPTIONS = frozenset({"--rcfile", "--init-file"})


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


def _reads_stdin_program(argv: list[str], rcfile: bool = True) -> bool:
    """Whether *argv* is a shell (or at / batch, or ``source /dev/stdin``) that runs its stdin. With *rcfile*
    False, a stdin ``--rcfile`` / ``--init-file`` does not count: the question is then whether a ``<(…)``
    word after *argv* is the script, and the rcfile reads stdin, not that word."""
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
    word = _script_word(argv, rcfile)
    return not found and (word is None or argv[word] in _STDIN_PATHS)


def _script_word(argv: list[str], rcfile: bool = True) -> int | None:
    """Index of the first word after ``argv[0]`` that is not an option, an option's value
    (_SHELL_VALUED_OPTIONS) or a redirection: the script the shell runs. With *rcfile*, a stdin path given to
    ``--rcfile`` / ``--init-file`` is returned instead, so it reads as stdin: under ``-i`` bash runs it before
    the script (``-o`` / ``-O`` values stay skipped: bash rejects ``-o /dev/stdin``).
    :func:`_decisive_prefix` relies on this walk deciding each index from the words before it."""
    from approval.detection.patterns import _BASH_SHORT_OPTION_LETTERS, _deobfuscate_shell_word_for_detection
    from approval.detection.stdin_programs import _STDIN_PATHS

    name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower() if argv else ""
    valued = _SHELL_VALUED_OPTIONS.get(name, frozenset())
    index = 1
    while index < len(argv):
        word = argv[index]
        if not word.startswith(("-", "+")):
            if not _REDIRECT_WORD_RE.fullmatch(word):
                return index
            index += 1
            continue
        if rcfile and word in valued & _RCFILE_OPTIONS and index + 1 < len(argv) and argv[index + 1] in _STDIN_PATHS:
            return index + 1
        letters = set(word[1:])
        takes_value = word in valued or (word[1:2] not in ("-", "") and letters <= _BASH_SHORT_OPTION_LETTERS
                                         and any(f"-{letter}" in valued for letter in letters & {"o", "O"}))
        index += 2 if takes_value else 1
    return None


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
        heads = _StageHeads(stage)
        for match in _PROCSUB_RE.finditer(stage):
            # The prefix is read only for a closed body that prints, and tokenized once per stage
            # (_StageHeads): re-tokenizing it for each printing `<(` was quadratic. A bare `<(` is read only
            # as the script, so a stdin rcfile does not make it run (`bash --rcfile /dev/stdin -i x.sh <(…)`).
            end = closing.get(match.end() - 1)
            if end is not None and (text := _printed(argv(stage[match.end():end]))) \
                    and heads.feeds(match.start(), rcfile=match.group() != "<("):
                yield text


class _StageHeads:
    """Whether ``argv(stage[:end])`` runs its stdin or ends in ``source`` / ``.``, the test each printing `<(`
    makes of the stage before it, for growing *end*.

    ``argv`` tokenizes the stripped segment from its wrapper-prefix end with shlex. The segment and that
    end are still found as before, but the tokens come from one :class:`_PrefixTokens` per start offset,
    advanced to each segment's end and read there as if the input stopped.
    """

    def __init__(self, stage: str):
        self.stage = stage
        self.lexers: dict[int, _PrefixTokens] = {}

    def feeds(self, end: int, rcfile: bool = True) -> bool:
        from approval.detection.wrappers import _wrapper_prefix_end

        body = self.stage[:end].lstrip()
        segment = body.rstrip()
        lead = end - len(body)
        start = lead + _wrapper_prefix_end(segment, 0)
        lexer = self.lexers.get(start)
        if lexer is None:
            lexer = self.lexers[start] = _PrefixTokens(self.stage, start)
        return lexer.feeds(lead + len(segment), rcfile)


class _PrefixTokens:
    """shlex (posix, whitespace_split, punctuation ``<>``, no comments: ``patterns._shell_segment_tokens``) over
    ``text[start:]``, run once and read at growing ends. It is shlex's own state machine, so the tokens read at
    *end* are what ``_shell_segment_tokens(text[start:end], 0)`` returns, or None where it fails: an open
    quote or a trailing escape."""

    def __init__(self, text: str, start: int):
        self.text, self.pos = text, start
        self.state, self.quoted, self.escaped_from = " ", False, " "
        self.chars: list[str] = []  # the token being read (a list: appending to a str is quadratic)
        self.tokens: list[str] = []
        # rcfile -> (cut, reads): tokens[:cut] decide _reads_stdin_program(…, rcfile) for any longer token list
        self.cuts: dict[bool, tuple[int, bool]] = {}

    def feeds(self, end: int, rcfile: bool = True) -> bool:
        """``_reads_stdin_program(head, rcfile) or (bool(head) and head[-1] in ("source", "."))`` for the tokens
        at *end*."""
        while self.pos < end:
            self._step(self.text[self.pos])
            self.pos += 1
        if self.state in "'\"\\":
            return False  # shlex raises at the end: the old argv() read that as no tokens
        partial = "".join(self.chars) if self.state in "ac" and (self.chars or self.quoted) else None
        last = partial if partial is not None else (self.tokens[-1] if self.tokens else None)
        if last is None:
            return False
        if rcfile not in self.cuts and (cut := _decisive_prefix(self.tokens, rcfile)) is not None:
            self.cuts[rcfile] = (cut, _reads_stdin_program(self.tokens[:cut], rcfile))
        if rcfile in self.cuts:
            reads = self.cuts[rcfile][1]
        else:
            reads = _reads_stdin_program(self.tokens + ([partial] if partial is not None else []), rcfile)
        return reads or last in ("source", ".")

    def _emit(self) -> None:
        self.tokens.append("".join(self.chars))
        self.state, self.quoted, self.escaped_from = " ", False, " "
        self.chars = []

    def _step(self, char: str) -> None:
        state = self.state
        if state in "'\"":
            self.quoted = True
            if char == state:
                self.state = "a"
            elif char == "\\" and state == '"':
                self.escaped_from, self.state = state, char
            else:
                self.chars.append(char)
        elif state == "\\":
            if self.escaped_from in "'\"" and char not in ("\\", self.escaped_from):
                self.chars.append("\\")
            self.chars.append(char)
            self.state = self.escaped_from
        elif char in " \t\r\n":
            if state != " " and (self.chars or self.quoted):
                self._emit()
            self.state = " "
        elif state == " ":
            self._start(char)
        elif state == "c" and char in "<>":
            self.chars.append(char)
        elif state == "c" or char in "<>":
            self._emit()  # the char starts the next token (shlex pushes it back)
            self._start(char)
        else:
            self._start_in_word(char)

    def _start(self, char: str) -> None:
        if char == "\\":
            self.escaped_from, self.state = "a", char
        elif char in "<>":
            self.chars, self.state = [char], "c"
        elif char in "'\"":
            self.state = char
        else:
            self.chars, self.state = [char], "a"

    def _start_in_word(self, char: str) -> None:
        if char in "'\"":
            self.state = char
        elif char == "\\":
            self.escaped_from, self.state = "a", char
        else:
            self.chars.append(char)


def _decisive_prefix(tokens: list[str], rcfile: bool = True) -> int | None:
    """A length n where ``_reads_stdin_program(…, rcfile)`` of any list starting with ``tokens[:n]`` is that of
    ``tokens[:n]``, or None while *tokens* is too short to tell. It reads ``argv[0]``, ``argv[1]``, the script
    word (:func:`_script_word`, the same walk, so each index it finds is fixed by the words before it), and
    ``_bash_exec_payload``'s option walk, which stops at or before the first non-option that does not follow
    an option (only an option consumes the next word)."""
    stop = next((index for index in range(1, len(tokens)) if not tokens[index].startswith(("-", "+"))
                 and (index == 1 or not tokens[index - 1].startswith(("-", "+")))), None)
    if stop is None or (word := _script_word(tokens, rcfile)) is None:
        return None
    return max(word, stop) + 1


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
