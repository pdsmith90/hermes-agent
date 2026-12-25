"""Invocation grammar of the interpreters hardening round 2 added, for the remote-exec floor (fork, 2026-12-22).

The regex rules in :mod:`approval.detection.patterns` read an interpreter's options as dash words and stop at
the first word that is not one. That is right for python or node, but these interpreters read their argv
another way, so the regexes missed forms that run remote text:

* **R** (``R [options] [< infile]``, "An Introduction to R", B.1) runs its stdin unless ``-f FILE`` /
  ``--file=FILE`` (``-`` is stdin) or ``-e EXPR`` gives the program; a word that is not an option is no
  script (R ignores it), ``--args`` skips the rest of the line, and ``R CMD …`` runs a tool. ``Rscript [options]
  FILE`` runs FILE, ``-`` being stdin.
* **tclsh / wish** (tclsh(1): ``tclsh ?-encoding name? ?fileName arg …?``) take the script from the first word,
  or the third after ``-encoding NAME``; with none they read stdin. Any other dash word is no option and leaves
  no script: the program is stdin. Only wish also takes ``-file NAME`` (tkMain.c). **jimsh** (jimsh.c) runs
  ``-e CODE``, reads stdin for ``-`` or no word, and takes any other first word, dash or not, as the script.
* **expect** (expect(1): ``expect [-dDinN] [-c cmds] [[-f|-b] cmdfile] [args]``, getopt) takes values for
  ``-c``, ``-D``, ``-f`` and ``-b``; ``-`` names stdin, and ``-i`` is assumed when neither a cmdfile nor
  ``-c`` is given, so it then reads its commands from stdin.
* **lua / luajit** (Lua 5.4 manual §7, LuaJIT "Running"): ``-e`` and ``-l`` (and LuaJIT's ``-j``) take a value,
  attached or the next word; ``-O…`` carries its own; ``-b`` saves bytecode and runs nothing. With no script,
  no ``-e`` and no ``-v``, or with ``-i`` or the script ``-``, they run stdin.

:func:`interpreter_reading` reads one argv by that grammar. Three floor rules use it: the pipe into such an
interpreter (``curl … | R --no-save``, ``| tclsh8.6 -encoding utf-8``), the script given as a process
substitution (``R --file=<(curl …)``, ``tclsh -encoding utf-8 <(curl …)``), and for every interpreter family a
code option whose value is a fetch's command substitution (``expect -D 1 -c "$(curl …)"``). A command word that
is itself such a substitution (``$(curl …)``, ``"$(curl …)"``, `` `curl …` ``) runs the fetched words as a
command, like ``eval "$(curl …)"`` (decision 78). Heuristic hardening, not a security boundary.
"""

import functools
import re
import shlex

from approval.detection.arith_code import (
    arithmetic_fetch, arithmetic_unlisted, fetch_writes_no_file, marks_in_code, may_run_in_arithmetic, unquoted,
    word_in_arithmetic)
from approval.detection.group_stdin import group_procsub_fetch
from approval.detection.shell_heredoc import (
    data_heredoc_bodies, one_command_substitution, substitution_body)
from approval.detection.variant_case import original_case, skips_closed_list

GRAMMAR_FAMILIES = frozenset({"lua", "tcl", "jimsh", "expect", "r"})
_STDIN_SCRIPT_WORDS = frozenset({"-"})
# R's options that take the next word as their value (the rest attach it with `=`).
_R_VALUED = frozenset({"-f", "-e", "-d", "-g"})
_RSCRIPT_VALUED = frozenset({"-e"})
_R_NO_PROGRAM = frozenset({"--version", "--help", "-h"})
_EXPECT_VALUED = frozenset("cDfb")
_LUA_VALUED = frozenset("elj")
# Only the leading word of a value is read: an option, an assignment or nothing else before a fetch substitution.
_FETCH_SUBST_RE = re.compile(r"""\s*["']?\s*(?:\$\(|`)\s*(?:[\w./~-]*/)?(?:curl|wget)(?![\w-])""", re.IGNORECASE)
_FETCH_WORD_RE = re.compile(r"(?<![\w-])(?:curl|wget)(?![\w-])", re.IGNORECASE)
_PROCSUB_WORD_RE = re.compile(r"@@psub(\d+)@@")

# Placeholder patterns: patterns.DANGEROUS_PATTERNS_COMPILED swaps in the matcher each one names. Each string
# only feeds the legacy approval-key alias there.
GRAMMAR_PIPE_RULE = "interpreter grammar: remote text piped to the program"
GRAMMAR_PROCSUB_RULE = "interpreter grammar: remote script as a process substitution"
GRAMMAR_CODE_VALUE_RULE = "interpreter grammar: remote code as an option value"
FETCH_SUBST_COMMAND_RULE = "command word is a fetch's command substitution"
_SUBSTITUTION_DESCRIPTION = "execute remote content via command substitution"
# What the reason of a fetch in arithmetic adds to that description (item 107): the forms a status check takes.
_STATUS_HINT = (". To check an HTTP status, compare it as a string instead, for example "
                "[[ \"$(curl -s -o /dev/null -w '%{http_code}' URL)\" == 200 ]] or [ \"$(curl …)\" = 200 ]; "
                "for a range such as any 2xx, match a pattern, for example [[ \"$(curl …)\" == 2?? ]]")
# The reason of a substitution in arithmetic that runs a program off the closed list and spells no fetch.
_CLOSED_LIST_DESCRIPTION = ("a command substitution in arithmetic runs an unlisted program: inside arithmetic a $(…) "
                            "may run only a listed program that prints a local value, such as wc, date, nproc, stat "
                            "or jq")
# The reason when the closed list cannot read the command in its budget (fix round 1, CLL4).
_TOO_COMPLEX_DESCRIPTION = ("command too complex to scan for a command substitution in arithmetic; review before "
                            "running")


def finding_reason(match, description: str) -> str:
    """The reason the remote-exec floor gives for *match*, what the rule with *description* found: a fetch the
    matcher found in arithmetic adds how to check a status, and a program off the closed list names the list.
    Nothing reads the text a second time for it."""
    if isinstance(match, _TooComplexMatch):
        return _TOO_COMPLEX_DESCRIPTION
    if isinstance(match, _ClosedListMatch):
        return _CLOSED_LIST_DESCRIPTION + _STATUS_HINT
    return description + _STATUS_HINT if isinstance(match, _ArithmeticMatch) else description


class Reading:
    """What an interpreter's argv runs: *stdin* (the program is its stdin), *script* (the word naming the
    script file, or None) and *code* (option values that are code)."""

    __slots__ = ("code", "script", "stdin")

    def __init__(self, stdin: bool = False, script: str | None = None, code: list[str] | None = None):
        self.stdin, self.script, self.code = stdin, script, code or []


def _is_stdin_word(word: str) -> bool:
    from approval.detection.stdin_programs import is_stdin_path

    return word in _STDIN_SCRIPT_WORDS or is_stdin_path(word)


def _r_reading(args: list[str]) -> Reading:
    """R's front end: stdin is the program unless -f / --file= names another file or -e gives the code. ``CMD``
    before ``--args`` hands the rest to bin/Rcmd (R.sh.in), which the launcher grammar reads (review SF4)."""
    script, code, index = None, [], 0
    while index < len(args):
        word = args[index]
        if word == "--args":
            break
        option, equals, value = word.partition("=")
        if word in _R_VALUED or (equals and option in ("--file", "--debugger", "--gui")):
            if not equals:
                value = args[index + 1] if index + 1 < len(args) else ""
                index += 1
            if option in ("-f", "--file"):
                script = value
            elif option == "-e":
                code.append(value)
        elif word in _R_NO_PROGRAM or word.lower() == "cmd":
            return Reading(code=code)
        index += 1
    if code and script is None:
        return Reading(code=code)
    return Reading(stdin=script is None or _is_stdin_word(script), script=script, code=code)


def _rscript_reading(args: list[str]) -> Reading:
    """Rscript: ``-e EXPR`` gives the code, else the first word that is not an option is the file (``-`` is
    stdin); with neither, Rscript prints its usage."""
    code, script, index = [], None, 0
    while index < len(args):
        word = args[index]
        if word in _RSCRIPT_VALUED:
            code.append(args[index + 1] if index + 1 < len(args) else "")
            index += 2
            continue
        if word == "--" or word == "-" or not word.startswith("-"):
            script = args[index + 1] if word == "--" and index + 1 < len(args) else (None if word == "--" else word)
            break
        index += 1
    if code or script is None:
        return Reading(code=code)
    return Reading(stdin=_is_stdin_word(script), script=script)


def _tcl_reading(args: list[str], wish: bool) -> Reading:
    """tclsh / wish: the script is the first word, or the third after `-encoding NAME`; a leading dash word other
    than that leaves none (tclMain.c), and the program is then stdin. Only wish takes `-file NAME` too, any prefix
    of two letters or more (tkMain.c; review SF3)."""
    if len(args) > 2 and args[0] == "-encoding" and not args[2].startswith("-"):
        script = args[2]
    elif args and not args[0].startswith("-"):
        script = args[0]
    elif wish and len(args) > 1 and len(args[0]) > 1 and "-file".startswith(args[0]) and not args[1].startswith("-"):
        script = args[1]
    else:
        script = None
    return Reading(stdin=script is None or _is_stdin_word(script), script=script)


def _jimsh_reading(args: list[str]) -> Reading:
    """jimsh (jimsh.c): ``-e CODE`` evaluates CODE (stdin is then data), ``--version`` / ``--help`` run nothing,
    and any other first word, dash or not, is the script, ``-`` being stdin; with no word jimsh reads stdin."""
    if not args:
        return Reading(stdin=True)
    if args[0] == "-e":
        return Reading(code=args[1:2])
    if args[0] in ("--version", "--help"):
        return Reading()
    return Reading(stdin=_is_stdin_word(args[0]), script=args[0])


def _getopt_reading(args: list[str], valued: frozenset, code_letters: str, stop: str = "") -> tuple:
    """``(script, code, letters)`` for a getopt grammar: the first operand, the values of *code_letters*, and
    every option letter seen. A letter in *stop* ends the walk with no script (LuaJIT's ``-b``)."""
    script, code, letters, index = None, [], set(), 0
    while index < len(args):
        word = args[index]
        if word == "--":
            return (args[index + 1] if index + 1 < len(args) else script), code, letters
        if not word.startswith("-") or word == "-":
            return word, code, letters
        for position, letter in enumerate(word[1:], start=1):
            letters.add(letter)
            if letter in stop:
                return None, code, letters
            if letter in valued:
                value = word[position + 1:]
                if not value and index + 1 < len(args):
                    index += 1
                    value = args[index]
                if letter in code_letters:
                    code.append(value)
                elif letter in "fb":
                    script = value  # expect's -f / -b FILE; options may still follow it
                break
        index += 1
    return script, code, letters


def _expect_reading(args: list[str]) -> Reading:
    script, code, letters = _getopt_reading(args, _EXPECT_VALUED, "c")
    if "v" in letters:
        return Reading(code=code)
    stdin = "i" in letters or (script is None and not code) or (script is not None and _is_stdin_word(script))
    return Reading(stdin=stdin, script=script, code=code)


def _lua_reading(args: list[str]) -> Reading:
    script, code, letters = _getopt_reading(args, _LUA_VALUED, "e", stop="b")
    if "b" in letters:
        return Reading()
    stdin = ("i" in letters or (script is None and not code and "v" not in letters)
             or (script is not None and _is_stdin_word(script)))
    return Reading(stdin=stdin, script=script, code=code)


def interpreter_reading(family: str, name: str, args: list[str]) -> Reading | None:
    """The :class:`Reading` of *args* for the interpreter *name* of *family*, or None for a family this module
    does not read."""
    if family == "r":
        return _rscript_reading(args) if name.startswith("rscript") else _r_reading(args)
    if family == "tcl":
        return _tcl_reading(args, wish=name.startswith("wish"))
    if family == "jimsh":
        return _jimsh_reading(args)
    if family == "expect":
        return _expect_reading(args)
    if family == "lua":
        return _lua_reading(args)
    return None


def _exec_flag_value(family: str, args: list[str]) -> str | None:
    """The value of the first code option (``patterns._INTERPRETER_EXEC_FLAGS``) in *args*: the next word, or
    what is attached with ``=`` or to a short option."""
    from approval.detection.patterns import _INTERPRETER_EXEC_FLAGS, _INTERPRETER_WITH_ARG

    flags, with_arg = _INTERPRETER_EXEC_FLAGS[family], _INTERPRETER_WITH_ARG[family]
    index = 0
    while index < len(args):
        word = args[index]
        option, equals, value = word.partition("=")
        if word == "--" or not word.startswith("-"):
            return None
        if option in flags:
            return value if equals else (args[index + 1] if index + 1 < len(args) else None)
        short = next((f"-{letter}" for letter in word[1:] if f"-{letter}" in flags), None) \
            if not word.startswith("--") and len(word) > 2 else None
        if short is not None:
            rest = word[word.index(short[1]) + 1:]
            return rest or (args[index + 1] if index + 1 < len(args) else None)
        index += 2 if option in with_arg and not equals else 1
    return None


def _command_argv(text: str, start: int):
    """``(values, procsubs, stdin_procsub, stdin_replaced)`` for the command whose program word starts at
    *start*: its words after the program, each top-level ``<(…)`` word replaced by ``@@psubN@@`` (*procsubs*
    holds their bodies), the body fed as stdin by ``< <(…)``, and whether another input redirection or a
    here-document replaces stdin."""
    from approval.detection.patterns import _carrier_words, _mask_quoted_prose
    from approval.detection.stdin_programs import _command_with_procsubs

    end, spans = _command_with_procsubs(text, start)
    pieces, bodies, cursor = [], [], start
    for opened, closed in spans:
        pieces.append(text[cursor:opened])
        if text[opened] == "<":
            pieces.append(f"@@psub{len(bodies)}@@")
            bodies.append(text[opened + 2:closed - 1])
        else:
            pieces.append(" " * (closed - opened))
        cursor = closed
    pieces.append(text[cursor:end])
    command = "".join(pieces)
    stdin_procsub, stdin_replaced = None, False
    for redirect in re.finditer(r"(?<![\w&<>])(\d*)(<<?<?|<>)(?!&)\s*(@@psub(\d+)@@)?", _mask_quoted_prose(command)):
        if redirect.group(1) not in ("", "0"):
            continue
        if redirect.group(3):
            stdin_procsub = bodies[int(redirect.group(4))]
        else:
            stdin_replaced = True
    values = [value for _, _, value in _carrier_words(command, 0, len(command))[1:]]
    return values, bodies, stdin_procsub, stdin_replaced


def _program_name(word: str) -> str:
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection

    return re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower().removesuffix(".exe")


def _fetches(body: str) -> bool:
    from approval.detection.stdin_programs import PROCSUB_FETCH

    return bool(re.match(PROCSUB_FETCH, "(" + body))


@functools.lru_cache(maxsize=16)
def _command_words(text: str) -> tuple:
    """``patterns._iter_shell_command_word_spans(text)``, walked once for the rules that read every command word
    (they run on the same detection variants, one after another)."""
    from approval.detection.patterns import _iter_shell_command_word_spans

    return tuple(_iter_shell_command_word_spans(text))


class _SpanMatch:
    """The truthy result a matcher's ``search`` returns: where the match starts."""

    def __init__(self, start: int, end: int):
        self._span = (start, end)

    def start(self) -> int:
        return self._span[0]

    def end(self) -> int:
        return self._span[1]

    def span(self) -> tuple[int, int]:
        return self._span


class _ArithmeticMatch(_SpanMatch):
    """A match on a fetch that stands in arithmetic: its reason says how to check a status (:func:`finding_reason`)."""


class _ClosedListMatch(_SpanMatch):
    """A match on a substitution in arithmetic that runs a program off the closed list and spells no fetch."""


class _TooComplexMatch(_SpanMatch):
    """The closed list's match on a command too complex to read in its budget (fail closed)."""


def _closed_list_match(found: tuple) -> _SpanMatch:
    kind = _TooComplexMatch if found[1] is None else _ArithmeticMatch if found[1] else _ClosedListMatch
    return kind(found[0], found[0] + 1)


def _word_match(text: str, start: int, end: int) -> _SpanMatch:
    return (_ArithmeticMatch if word_in_arithmetic(text, start, end) else _SpanMatch)(start, end)


def _unlisted_match(text: str) -> _SpanMatch | None:
    """:func:`arith_code.arithmetic_unlisted` as a match: the fetch reason when the substitution spells a fetch. A
    variant that took the quotes out of a substitution's body or joined the lines is not read
    (:func:`variant_case.skip_closed_list`)."""
    if not may_run_in_arithmetic(text) or skips_closed_list(text) or (found := arithmetic_unlisted(text)) is None:
        return None
    return _closed_list_match(found)


def closed_list_as_written(command: str) -> tuple:
    """The remote-exec floor's verdict from the closed list read on *command* as written, after every detection
    variant found nothing (fix round 1, CLMF3): normalization drops a backslash inside single quotes, so in the
    variants ``printf 'a[\\x24(…)]'`` reads as ``a[x24(…)]`` and the escape that prints a ``$`` is gone. The command
    holds no command-start marker."""
    if not may_run_in_arithmetic(command) or (found := arithmetic_unlisted(command, unmarked=True)) is None:
        return (False, None)
    return (True, finding_reason(_closed_list_match(found), _SUBSTITUTION_DESCRIPTION))


class GrammarPipeMatcher:
    """``curl … | [wrappers] R --no-save``: an interpreter of :data:`GRAMMAR_FAMILIES` straight after a pipe
    from a fetch (behind the launchers ``patterns._PIPE_WRAPPERS_RE`` knows) whose argv reads its program from
    stdin. The sink is found on quote-masked text unless a shell carrier makes quoted text code. An output
    process substitution is a sink too (``| tee >(tclsh)``, ``> >(R --no-save)``; review SF5): its command
    ends at its ``)``."""

    def search(self, text: str):
        from approval.detection.patterns import (
            _PIPE_FETCH_RE, _PIPE_ONLY_OPERATOR_RE, _contains_shell_carrier, _interpreter_family, _mask_quoted_prose)
        from approval.detection.pipe_launchers import _PIPE_PATH_PREFIX_RE, _PIPE_WRAPPERS_RE

        fetch = _PIPE_FETCH_RE.search(text)
        if fetch is None or (text.find("|", fetch.end()) < 0 and text.find(">(", fetch.end()) < 0):
            return None
        sink_re = _sink_re(_PIPE_WRAPPERS_RE, _PIPE_PATH_PREFIX_RE)
        located = text if _contains_shell_carrier(text) else _mask_quoted_prose(text)
        for operator in _PIPE_ONLY_OPERATOR_RE.finditer(located, fetch.end()):
            sink = sink_re.match(located, operator.end())
            if sink is None and located is not text:  # a quoted stdin word is masked (fix-2 review F2N1)
                sink = sink_re.match(text, operator.end())
                sink = sink if sink and _is_stdin_word(text[sink.start("name"):sink.end("name")]) else None
            if sink is None:
                continue
            word = text[sink.start("name"):sink.end("name")]
            family = _interpreter_family(name := _program_name(word))
            if family not in GRAMMAR_FAMILIES:
                # `R CMD BATCH [options] FILE` runs `R -f FILE`: a stdin word there runs the fetched text (FSF5).
                if _is_stdin_word(word) and _R_BATCH_TAIL_RE.search(located, operator.end(), sink.start("name")):
                    return _SpanMatch(operator.start(), sink.end())
                continue
            values, _, stdin_procsub, replaced = _command_argv(text, sink.start("name"))
            reading = interpreter_reading(family, name, values)
            if reading is not None and reading.stdin and not replaced and stdin_procsub is None:
                return _SpanMatch(operator.start(), sink.end())
        return None


_SINK_RES: dict = {}
# The end of the launcher words before a sink: `R … CMD BATCH` and its options (pipe_launchers._r_cmd_launcher_re),
# and the quote a quoted sink word opens with (`R CMD BATCH "/dev/stdin"`).
_R_BATCH_TAIL_RE = re.compile(r"(?<![^\s'\"])CMD\s++BATCH(?:\s++-\S++)*+\s++['\"]?\Z", re.IGNORECASE)


def _sink_re(wrappers: str, path_prefix: str) -> "re.Pattern[str]":
    if "re" not in _SINK_RES:
        _SINK_RES["re"] = re.compile(
            rf"(?:[({{]\s*+)*+{wrappers}['\"]?(?P<name>{path_prefix}[\w.+-]++)['\"]?(?=[\s;&|<>)`]|$)", re.IGNORECASE)
    return _SINK_RES["re"]


class GrammarCommandMatcher:
    """The rules that read an interpreter's own command: a process substitution of a fetch that is the script
    (or the stdin a stdin-reading argv runs) of an interpreter of :data:`GRAMMAR_FAMILIES`, and, for every
    interpreter family, a code option whose value opens with a fetch's command substitution."""

    def __init__(self, procsub: bool):
        self._procsub = procsub

    def search(self, text: str):
        from approval.detection.patterns import _interpreter_family

        if not _FETCH_WORD_RE.search(text):
            return None
        for start, end, word in _command_words(text):
            name = _program_name(word)
            family = _interpreter_family(name)
            if family is None or (self._procsub and family not in GRAMMAR_FAMILIES):
                continue
            values, bodies, stdin_procsub, _ = _command_argv(text, start)
            if not self._procsub:
                value = _exec_flag_value(family, values)
                reading = interpreter_reading(family, name, values)
                codes = [value] if value is not None else []
                codes += reading.code if reading is not None else []
                if any(_FETCH_SUBST_RE.match(code) for code in codes):
                    return _SpanMatch(start, end)
                continue
            reading = interpreter_reading(family, name, values)
            if reading is None:
                continue
            script = _PROCSUB_WORD_RE.fullmatch(reading.script or "")
            if script and _fetches(bodies[int(script.group(1))]):
                return _SpanMatch(start, end)
            if reading.stdin and stdin_procsub is not None and _fetches(stdin_procsub):
                return _SpanMatch(start, end)
        if self._procsub and (opener := group_procsub_fetch(text)) is not None:
            return _SpanMatch(opener, opener + 1)
        return None


class FetchSubstitutionCommandMatcher:
    """A command word that is a fetch's command substitution (``$(curl …)``, ``"$(curl …)"``, `` `curl …` ``,
    also behind wrappers): the shell runs the fetched words as a command, and ``$(curl …)`` printing ``sh -c
    '…'`` runs any shell code. Single quotes make it a literal name, which runs nothing fetched."""

    def search(self, text: str):
        if not _FETCH_WORD_RE.search(text):
            # Quoting may split the name, and arithmetic evaluation joins it again (``let 'a[$(c''url …)]=1'``).
            if _FETCH_WORD_RE.search(unquoted(text)) and (fetch := arithmetic_fetch(text)) is not None:
                return _ArithmeticMatch(fetch, fetch + 1)
            # Inside arithmetic only a listed program may run, however a name is built (``$(${C}url …)``).
            return _unlisted_match(text)
        # A data heredoc holds in the lowered variant and in its original case: `CAT` and `TIMEOUT` are other
        # programs (fix round 3, FD2MF6), and no reading of the lowered text is given up.
        lists, readings, cased = None, None, original_case(text)
        for start, end, word in _command_words(text):
            if _FETCH_SUBST_RE.match(word.lstrip('"')) and not word.startswith("'"):
                if "<<" in text and cased is not None:
                    readings = readings or [(t, data_heredoc_bodies(t)) for t in dict.fromkeys((text, cased))]
                    if all(_in_data_heredoc(t, start, end, bodies) for t, bodies in readings):
                        continue
                if "=(" not in text:  # no list can hold it
                    return _word_match(text, start, end)
                lists = _ListScan(text) if lists is None else lists
                if not _in_array_list(lists.regions, start):
                    return _word_match(text, start, end)
        # Arithmetic bash evaluates outside a list (`arr[$(curl …)]=1`, `[[ $(curl …) -eq 1 ]]`; review F2N5).
        if (fetch := arithmetic_fetch(text)) is not None:
            return _ArithmeticMatch(fetch, fetch + 1)
        if (match := _unlisted_match(text)) is not None:
            return match
        # A carrier's quotes may stand between `=` and `(` (`eval arr="($(curl …))"`): it drops them (fix-2 F2MF1).
        # A carrier's code may also assign the fetched text or evaluate it (`eval "x=$(curl …)"`; review FN5).
        if "=(" not in text.translate(_QUOTING_CHARS) and not _REPARSE_HINT_RE.search(text):
            return None
        lists = _ListScan(text) if lists is None else lists
        # An indexed array's subscript, and an integer array's element, is arithmetic: `a[$(cmd)]` in it runs (FN4).
        for fetch in lists.fetches:
            if _in_spans(lists.spans, fetch):
                return _SpanMatch(fetch, fetch + 1)
        return _reparsed_list_fetch(text)


def _in_data_heredoc(text: str, start: int, end: int, bodies: list[tuple[int, int, bool]]) -> bool:
    """Whether the word at *start* is a line of a heredoc body a program that runs no code reads (round 3 group
    (d), item 5): the floors read body lines as commands, but a quoted body is literal text, and in an unquoted one
    a fetch that opens the line is substituted into the data (``echo "$(curl …)"``) when it is one simple command.
    Elsewhere in an unquoted body (``$($(curl …))``), and as a list that runs what it fetched (``$(curl … -o /tmp/a;
    sh /tmp/a)``, fix round 1 DMF4), it is still a command; so is a fetch that may write a file: later text can run
    it in more ways than a reading of that text can name (``make``, ``git commit`` hooks, ``python3 -m``, ``npm
    test``, ``node -e require``; fix round 3 FD2MF3, FD2MF4, which replaces fix round 2's FDMF5 reading)."""
    for body_start, body_end, quoted in bodies:
        if body_start <= start < body_end:
            if quoted:
                return True
            if text[max(body_start, text.rfind("\n", 0, start) + 1):start].strip(" \t") or \
                    not one_command_substitution(text[start:end]):
                return False
            return fetch_writes_no_file(substitution_body(text[start:end]))
    return False


def _reparsed_list_fetch(text: str, depth: int = 0):
    """A carrier's text that a shell expands a fetch into and the carrier parses again (``eval "arr=($(curl
    …))"``, ``ssh host "…"``, ``env -S "sh -c '…'"``, ``find . -exec sh -c "…" \\;``): there the fetched words stand
    in a list of the code the carrier runs, and the payload variant, which keeps the substitution, cannot tell
    double quotes from single ones (fix review FMF1). Each command's words are read with quotes removed, escapes
    resolved and each fetch the shell expands as one :data:`_MARK`, and the code is what the detection variants'
    own unwrappers take from them (:func:`_carried_codes`); a mark in a stored list matches. A carrier in that code
    reads the marks again (``ssh host "eval '…'"``; fix-2 review F2MF1)."""
    from approval.detection.patterns import _carrier_words
    from approval.detection.stdin_programs import _command_with_procsubs

    hint = _carrier_hint_re()
    for start, end, word in _command_words(text):
        # Naming a word deobfuscates it, which costs much on a long one; a carrier's name is in it with its quotes
        # and backslashes taken out (variants carry the ANSI-C and other expansions).
        if not hint.search(word.translate(_QUOTING_CHARS)) or not _unwraps(name := _program_name(word)):
            continue
        command_end = _command_with_procsubs(text, start)[0]
        if text.find(_MARK, end, command_end) < 0 and not _FETCH_WORD_RE.search(text, end, command_end):
            continue
        values = _expanded_words(text, _carrier_words(text, end, command_end))
        if not any(_MARK in value for value in values):
            continue
        for code in _carried_codes(name, tuple(values)):
            lists = _ListScan(code)
            marks = [index for index, char in enumerate(code) if char == _MARK]
            if any(_in_array_list(lists.regions, mark) or _in_spans(lists.spans, mark) for mark in marks) or \
                    marks_in_code(code, marks) or (depth < _MAX_REPARSE_DEPTH and _reparsed_code_lists(code, depth + 1)):
                return _SpanMatch(start, command_end)
    return None


@functools.lru_cache(maxsize=64)
def _reparsed_code_lists(code: str, depth: int) -> bool:
    """:func:`_reparsed_list_fetch` of carried code, once per text: the detection variants of one command differ
    where a fetch stands, and its mark takes that place, so their carried code is the same."""
    return _reparsed_list_fetch(code, depth) is not None


_QUOTING_CHARS = str.maketrans("", "", "\"'\\")
# Code a carrier may assign a fetch's expanded text in, or evaluate it as arithmetic (arith_code.marks_in_code).
_REPARSE_HINT_RE = re.compile(r"=|\(\(|\$\[|\[|(?<![\w-])let(?![\w-])")
# A fetch's output that a shell expanded into a carrier's words: one character no shell syntax uses.
_MARK = "\x01"
_MAX_REPARSE_DEPTH = 4


@functools.cache
def _reparsers() -> frozenset:
    """The command names whose words the detection variants and the remote-exec floor unwrap carried code from:
    the payload variants' (``patterns._nested_payloads``: eval, the shells' -c, the read tools' program options),
    launcher_payloads' (env -S, su / runuser -c, find's actions, the string launchers) and the floor's carrier
    splice (ssh, the argv carriers, ``stdin_programs.program_splice``'s launchers). Interpreters count by family
    (:func:`_unwraps`)."""
    from approval.detection.patterns import _ARGV_CARRIERS, _READ_TOOL_EXEC_FLAGS, _STRING_CARRIERS
    from approval.detection.stdin_programs import spliced_names
    from approval.detection.wrappers import LAUNCHER_NAMES

    return _STRING_CARRIERS | _ARGV_CARRIERS.keys() | _READ_TOOL_EXEC_FLAGS.keys() | LAUNCHER_NAMES | spliced_names()


def _unwraps(name: str) -> bool:
    from approval.detection.patterns import _interpreter_family

    return name in _reparsers() or _interpreter_family(name) is not None


@functools.cache
def _carrier_hint_re() -> "re.Pattern[str]":
    from approval.detection.patterns import _INTERPRETER_NAME_RES

    names = [*map(re.escape, sorted(_reparsers(), key=len, reverse=True)), *(r.pattern for _, r in _INTERPRETER_NAME_RES)]
    return re.compile(rf"(?<![\w.-])(?:{'|'.join(names)})(?![\w-])", re.IGNORECASE)


@functools.lru_cache(maxsize=64)
def _carried_codes(name: str, values: tuple[str, ...]) -> tuple[str, ...]:
    """The code the detection variants' unwrappers take from the command *name* with the argument words *values*
    (as the program receives them, marks included): the payload variants' (``patterns._nested_payloads``),
    ``wrappers.launcher_payloads`` and the remote-exec floor's ``stdin_programs.carrier_splice``, each run on the
    command re-quoted, so a carrier any of them unwraps is read here too (fix-3 review F3MF1). Only code that
    holds a mark. Cached: the detection variants of one command give the same words here."""
    from approval.detection.patterns import _ARGV_CARRIERS, _STRING_CARRIERS, _nested_payloads
    from approval.detection.stdin_programs import carrier_splice, is_spliced_program
    from approval.detection.wrappers import launcher_payloads

    command = shlex.join([name, *values])
    codes = [payload for payload, _ in _nested_payloads(command, 0, None)]
    codes += launcher_payloads(command)
    # The floor's own condition for a splice (patterns._carried_command_text).
    if name in _ARGV_CARRIERS or name in _STRING_CARRIERS or is_spliced_program(name):
        if (splice := carrier_splice(command, 0, name)) is not None:
            codes += [splice[2] + command[splice[1]:], splice[3]]
    return tuple(code for code in dict.fromkeys(codes) if code and code != command and _MARK in code)


def _expanded_words(text: str, words: list) -> list[str]:
    """Each of *words* (``(start, end, dequoted)`` spans of *text*) as the carrier receives it: quotes removed,
    escapes resolved, and each substitution the shell expands that holds a fetch replaced by one :data:`_MARK`."""
    from approval.detection.parser_budget import _scan_shell

    values = []
    for word_start, word_end, _ in words:
        out = []
        for kind, i, j, quote in _scan_shell(text, word_start, word_end, subst="uq"):
            if kind == "quote":
                continue
            if kind == "subst" and _FETCH_WORD_RE.search(text, i, j):
                out.append(_MARK)
            elif kind == "esc" and (quote is None or text[i + 1] in '$`"\\\n'):
                out.append("" if text[i + 1] == "\n" else text[i + 1])
            else:
                out.append(text[i:j])
        values.append("".join(out))
    return values


# `NAME=(` / `NAME+=(` at a simple command's assignment position (also after declare, local, typeset, readonly or
# export and their options): bash stores the words of the list and runs none of them (`ids=($(curl … | jq -r
# '.[].id'))`); the word walk reads its `(` as a subshell (review MF2). Anywhere else the `(` is no list: in
# `(( x=( … ) ))`, `for ((`, `$[ … ]` and `[[ … ]]` it groups arithmetic, so the fetched text is evaluated, and an
# array subscript in it runs (fix review FMF1). The list of a name with the integer attribute (in the same
# declaration or an earlier one of that name, not any `-i`) evaluates each element (fix-2 review F2SF2).
_DECLARATIONS = frozenset({"declare", "local", "typeset", "readonly", "export"})
_COMMAND_START_WORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "{"})
# Words after which a command still starts once their own words are read: `time` and its options (`time -p
# arr=(…)`), and `function` with the function's name (`function f { arr=(…); }`; fix-2 review F2SF2).
_POSITION_PREFIXES = {"time": "time", "function": "name"}
_ASSIGNMENT_WORD_RE = re.compile(r"[A-Za-z_]\w*+(?:\[[^\]]*+\])?\+?=")
_LIST_OPEN_RE = re.compile(r"[A-Za-z_]\w*+\+?=")
_CLOSERS = {"(": ")", "[": "]"}


class _Frame:
    """One level of :class:`_ListScan`: ``list`` (commands), ``array`` (a list stored as data), ``integer`` (a
    list whose elements are arithmetic), ``sub`` (an indexed subscript in a list) or ``arith`` (``((…))``,
    ``$[…]``, ``[[…]]``: no list in it is data), with the current word of a list frame and its command's state."""

    __slots__ = ("assoc", "depth", "integer", "kind", "mode", "nameref", "opened", "opener", "plain", "redirect",
                 "word")

    def __init__(self, kind: str, opened: int, opener: str = "", mode: str = "start", assoc: bool = False):
        self.kind, self.opened, self.opener, self.depth = kind, opened, opener, 1
        # mode: "start" (only assignments so far), "decl" (a declaration and its options), "time" (after `time`
        # and its options), "name" (after `function`), "other" (a command word); for an arith frame, whether it
        # is a command (`((`, `[[`) or part of a word (`$[`).
        self.mode, self.integer, self.assoc, self.nameref = mode, False, assoc, False
        self.word: int | None = None  # where the current word starts
        self.plain, self.redirect = True, False  # the word is unquoted plain text; it is a redirection's target


class _ListScan:
    """The data lists of *text*, found with the quote state of a real scan (a ``NAME=(`` inside quotes is no list).
    ``regions`` holds ``(open, close, is_array)`` for each list stored as data (True), and each ``$(…)`` /
    backtick body, subshell and arithmetic group (False); ``spans`` holds ``(open, close)`` for each indexed
    subscript and integer list, whose text bash evaluates as arithmetic."""

    def __init__(self, text: str):
        self.text = text
        self.regions: list[tuple[int, int, bool]] = []
        self.spans: list[tuple[int, int]] = []
        self.integer_names: set[str] = set()  # names declared integer (`declare -i a; a=(…)`): arithmetic elements
        self.assoc_names: set[str] = set()  # names declared associative (`declare -A m; m=(…)`): string keys
        self.namerefs: dict[str, str] = {}  # `declare -n r=a`: r -> a
        self.fetches: list[int] = []  # where each substitution that holds a fetch starts
        self._scan(0, None, False)

    def _scan(self, start: int, end: int | None, arithmetic: bool) -> None:
        from approval.detection.parser_budget import _scan_shell

        frames = [_Frame("arith" if arithmetic else "list", start, "(")]
        for kind, i, j, quote in _scan_shell(self.text, start, end, subst="uq", comments=True):
            if kind == "subst":  # `$(…)` or a backtick (no `${…}`: brace is off)
                if _FETCH_WORD_RE.search(self.text, i, j):
                    self.fetches.append(i)
                self._body(i, j)
            char = self.text[i] if kind == "char" and quote is None else None
            if kind == "esc" and quote is None and self.text[i + 1] == "\n":
                char = " "  # a line continuation is a blank
            frame = frames[-1]
            if frame.kind in ("arith", "sub"):
                self._bracket(frames, frame, char, i)
            elif frame.kind == "list":
                self._command(frames, frame, char, kind, i)
            else:
                self._data(frames, frame, char, i)

    def _body(self, i: int, j: int) -> None:
        inner = i + (1 if self.text[i] == "`" else 2)
        self.regions.append((inner, j - 1, False))
        if self.text.find("=(", inner, j - 1) >= 0:  # only a list inside makes the body's own regions matter
            self._scan(inner, j - 1, self.text.startswith("$((", i))

    def _bracket(self, frames: list, frame: _Frame, char: str | None, i: int) -> None:
        if char is not None and char == frame.opener:
            frame.depth += 1
        elif char is not None and char == _CLOSERS[frame.opener]:
            frame.depth -= 1
            if frame.depth or len(frames) == 1:
                return
            frames.pop()
            if frame.kind == "sub":
                if not frame.assoc:
                    self.spans.append((frame.opened + 1, i))
                return
            self.regions.append((frame.opened + 1, i, False))
            if frame.mode == "command":
                frames[-1].mode, frames[-1].word = "other", None

    def _command(self, frames: list, frame: _Frame, char: str | None, kind: str, i: int) -> None:
        text = self.text
        if char is None:
            if kind != "comment":
                frame.word = i if frame.word is None else frame.word
                frame.plain = False
        elif char in " \t":
            self._end_word(frame, i)
        elif char in ";&|\n":
            if char in "&|" and text[i - 1:i] in ("<", ">"):  # `>&2`, `>|`: the redirection's operator
                return
            self._end_word(frame, i)
            if char == "&" and text.startswith(">", i + 1):  # `&>FILE`
                frame.redirect = True
                return
            frame.mode, frame.integer, frame.assoc, frame.redirect = "start", False, False, False
        elif char in "<>":
            if frame.word is not None and not text[frame.word:i].isdigit():
                self._end_word(frame, i)
            frame.word, frame.redirect = None, True
        elif char == "(":
            self._open(frames, frame, i)
        elif char == ")":
            if len(frames) > 1:
                frames.pop()
                self.regions.append((frame.opened + 1, i, False))
                frame = frames[-1]
            frame.mode, frame.word = "start", None  # after a subshell, a function's `()` or a case pattern
        elif char == "[" and frame.word is None and text.startswith("[[", i) and text[i + 2:i + 3].isspace():
            frames.append(_Frame("arith", i, "[", "command"))
        elif char == "[" and frame.word is not None and text[i - 1] == "$":
            frames.append(_Frame("arith", i, "[", "word"))
            frame.plain = False
        elif frame.word is None:
            frame.word, frame.plain = i, True

    def _open(self, frames: list, frame: _Frame, i: int) -> None:
        word = self.text[frame.word:i] if frame.word is not None else ""
        if not word and self.text.startswith("(", i + 1):
            frames.append(_Frame("arith", i, "(", "command"))
        elif word and frame.plain and frame.mode in ("start", "decl", "time") and _LIST_OPEN_RE.fullmatch(word):
            integer = frame.integer or word.rstrip("+=") in self.integer_names
            assoc = frame.assoc or word.rstrip("+=") in self.assoc_names
            frames.append(_Frame("integer" if integer else "array", i, assoc=assoc))
        else:
            frames.append(_Frame("list", i))
        frame.word = None

    def _end_word(self, frame: _Frame, i: int) -> None:
        if frame.word is None:
            return
        word, frame.word, frame.plain = self.text[frame.word:i], None, True
        if frame.redirect:
            frame.redirect = False
        elif frame.mode in ("start", "time", "name"):
            if frame.mode == "name" or (frame.mode == "time" and word[:1] == "-"):
                frame.mode = "time" if frame.mode == "time" else "start"  # `function NAME`, `time -p`
                return
            frame.mode = "start"
            if word in _DECLARATIONS:
                frame.mode, frame.integer, frame.assoc, frame.nameref = "decl", False, False, False
            elif word in _POSITION_PREFIXES:
                frame.mode = _POSITION_PREFIXES[word]
            elif word not in _COMMAND_START_WORDS and not _ASSIGNMENT_WORD_RE.match(word):
                frame.mode = "other"
        elif frame.mode == "decl" and word[:1] in "-+" and word[1:].isalpha():
            frame.integer = frame.integer or "i" in word
            frame.assoc = frame.assoc or "A" in word
            frame.nameref = frame.nameref or "n" in word
        elif frame.mode == "decl":  # a name the declaration gives its attributes (fix-2 review F2SF2)
            # The name bash reads: quotes and escapes removed, a subscript dropped (`"a"`, `a[0]`; review F3SF3).
            plain = word.translate(_QUOTING_CHARS)
            name = re.split(r"[\[=]", plain, maxsplit=1)[0].rstrip("+")
            if frame.nameref and "=" in plain:  # `declare -n r=a`: an attribute given to r goes to a
                self.namerefs[name] = plain.split("=", 1)[1].split("[", 1)[0]
            for attribute, names in ((frame.assoc, self.assoc_names), (frame.integer, self.integer_names)):
                if attribute:
                    names.update((name, self.namerefs.get(name, name)))

    def _data(self, frames: list, frame: _Frame, char: str | None, i: int) -> None:
        if char is None or char not in " \t\n()[":
            frame.word = i if frame.word is None else frame.word
        elif char == ")":
            frames.pop()
            if frame.kind == "array":
                self.regions.append((frame.opened + 1, i, True))
            else:
                self.spans.append((frame.opened + 1, i))
            frames[-1].word = None  # the assignment word ends with its list
        elif char == "(":
            frames.append(_Frame("list", i))  # no bash list holds one: its words stay commands (fail closed)
        elif char == "[":
            if frame.word is None and frame.kind == "array":
                frames.append(_Frame("sub", i, "[", assoc=frame.assoc))
            frame.word = i if frame.word is None else frame.word
        else:
            frame.word = None


def _in_spans(spans: list, position: int) -> bool:
    return any(opened <= position < closed for opened, closed in spans)


def _in_array_list(regions: list, position: int) -> bool:
    """Whether the innermost region holding *position* is an array list."""
    holding = [(opened, is_array) for opened, closed, is_array in regions if opened <= position < closed]
    return bool(holding) and max(holding)[1]


GRAMMAR_REMOTE_EXEC_RULES = (
    (GRAMMAR_PIPE_RULE, "pipe remote content to an interpreter"),
    (GRAMMAR_PROCSUB_RULE, "execute remote script via process substitution"),
    (GRAMMAR_CODE_VALUE_RULE, _SUBSTITUTION_DESCRIPTION),
    (FETCH_SUBST_COMMAND_RULE, _SUBSTITUTION_DESCRIPTION),
)
GRAMMAR_MATCHERS = {
    GRAMMAR_PIPE_RULE: GrammarPipeMatcher,
    GRAMMAR_PROCSUB_RULE: lambda: GrammarCommandMatcher(procsub=True),
    GRAMMAR_CODE_VALUE_RULE: lambda: GrammarCommandMatcher(procsub=False),
    FETCH_SUBST_COMMAND_RULE: FetchSubstitutionCommandMatcher,
}


# awk(1p) and gawk(1): the program is the first operand unless -f / --file (or gawk's -E / --exec) names a
# program file; gawk's -e / --source adds program text. -F, -v and gawk's -i / -l / -W take a value too; gawk's
# -d -D -L -o -p take an optional value, attached only, so a bundle ends at them (`-Lfatal`). A program that
# calls system() runs a shell command, as `python3 -c 'os.system(…)'` does (item 4, 2026-12-22), and so does a
# command pipe: `print | "cmd"`, `"cmd" | getline`, gawk's `|&` (review SF2). Outside string and regex literals
# awk has no other single `|`.
AWK_NAMES = frozenset({"awk", "gawk", "mawk", "nawk", "original-awk"})
AWK_SYSTEM_DESCRIPTION = "awk program runs a shell command (system() or a command pipe)"
_AWK_VALUED = frozenset("FvfEeilW")
_AWK_OPTIONAL_VALUE = frozenset("dDLop")
_AWK_LONG_VALUED = ("field-separator", "assign", "file", "exec", "source", "include", "load")
_AWK_COMMAND_RE = re.compile(r"(?<![\w$])system\s*\(|(?<!\|)\|(?!\|)")
# Where a `/` opens a regex literal: an operand starts after these (a division `/` included), and after a newline
# or the start. POSIX awk: "wherever the division operator could appear, a <slash> is assumed to be the division
# operator", so a `/` divides after an operand and opens a regex where no left operand stands (fix review FSF1).
_AWK_OPERAND_START = frozenset("(,~!{};&|=?:<>*%^[/\n")
# Keywords after which an operand starts (no left operand: `print /re/`, `exit /re/`). getline is an operand.
_AWK_REGEX_KEYWORDS = frozenset({"print", "printf", "return", "in", "do", "else", "case", "exit", "delete"})
# The keywords whose `(…)` is a header: a statement starts after its `)` (`if (x) /re/`).
_AWK_HEADER_KEYWORDS = frozenset({"if", "while", "for"})


def awk_programs(args: list[str]) -> list[str]:
    """The program texts an awk argv runs."""
    programs, from_file, index = [], False, 0
    while index < len(args):
        word = args[index]
        if word == "--":
            index += 1
            break
        if not word.startswith("-") or word == "-":
            break
        if word.startswith("--"):
            name, equals, value = word[2:].partition("=")
            option = next((long for long in _AWK_LONG_VALUED if name and long.startswith(name)), None)
            if option is not None and not equals:
                value, index = (args[index + 1] if index + 1 < len(args) else ""), index + 1
            from_file = from_file or option in ("file", "exec")
            programs += [value] if option == "source" else []
            index += 1
            continue
        letter = next((letter for letter in word[1:] if letter in _AWK_VALUED | _AWK_OPTIONAL_VALUE), None)
        if letter is not None and letter in _AWK_VALUED:
            value = word[word.index(letter, 1) + 1:]
            if not value:
                value, index = (args[index + 1] if index + 1 < len(args) else ""), index + 1
            from_file = from_file or letter in "fE"
            programs += [value] if letter == "e" else []
        index += 1
    if not from_file and not programs and index < len(args):
        programs.append(args[index])
    return programs


def awk_runs_command(args: list[str], texts: tuple[str, str] | None = None) -> bool:
    """Whether an awk argv's program calls system() or pipes to or from a command. *texts*, when given, is
    ``(variant, source)``: the detection variant *args* were split from and the command as written. The variant
    may have dropped the backslashes inside single quotes (``/\\/$/`` read as ``//$/``; fix-3 review F3SF1), so
    when both hold the same awk commands, the argv awk receives at *args*' place in *source* decides; otherwise
    *args* do."""
    argvs = _written_awk_argvs(args, *texts) if texts else None
    return any(_AWK_COMMAND_RE.search(_awk_code(program)) for argv in argvs or (args,) for program in awk_programs(argv))


def _written_awk_argvs(args: list[str], variant: str, source: str) -> list | None:
    """The written argv decides alone only where normalizing its words gives *args* back, i.e. the variant
    differs from it only by what the normalization drops (the backslashes of ``/\\/$/``). Elsewhere, as where bash
    splits an unquoted ``$IFS`` that the written reading keeps inside a word, *args* are read too, so either
    reading that runs a command counts (fix-4 review F4MF1)."""
    from approval.detection.patterns import _normalize_command_for_detection

    read, written = _awk_argvs(variant, False), _awk_argvs(source, True)
    if read is None or written is None or len(read) != len(written):
        return None
    argvs = [argv for argv, seen in zip(written, read) if seen == args]
    if any([_normalize_command_for_detection(word) for word in argv] != args for argv in set(map(tuple, argvs))):
        argvs.append(args)
    return argvs or None


@functools.lru_cache(maxsize=8)
def _awk_argvs(text: str, written: bool) -> tuple | None:
    """The argv of each awk command of *text*, walked as ``patterns._execution_flag_findings`` walks a command;
    None when it has none, or one does not split. *written* text is first read as the shell reads it: ANSI-C
    quotes expanded, NUL bytes dropped, line continuations outside single quotes joined."""
    from approval.detection.patterns import (
        _deobfuscate_shell_word_for_detection, _fold_line_continuations, _iter_shell_command_word_spans,
        _iter_top_level_shell_segments, _shell_segment_tokens, expand_ansi_c_quotes)

    if "awk" not in text.lower():
        return None
    if written:
        text = _fold_line_continuations(expand_ansi_c_quotes(text).replace("\x00", ""))
    argvs = []
    for segment in _iter_top_level_shell_segments(text):
        for start, _, word in _iter_shell_command_word_spans(segment):
            if _deobfuscate_shell_word_for_detection(word).rsplit("/", 1)[-1].lower() in AWK_NAMES:
                tokens = _shell_segment_tokens(segment, start)
                if not tokens:
                    return None
                argvs.append(tokens[1:])
    return tuple(argvs) or None


def _awk_code(program: str) -> str:
    """*program* with each string and regex literal replaced by ``0`` and each ``#`` comment dropped. Where
    :func:`_awk_slash_opens` cannot place a ``/`` (after an unbalanced ``)``, or an unknown character), or the
    regex it opens is not closed on its line a second time, the rest of that line, continuation lines included,
    is kept as written, and is lexed once: a literal never spans a line end, so that exposes every call the line
    may hold in either reading, and no other line (fail closed, per slash). The first unclosed regex of a line
    divides instead."""
    out: list[str] = []
    divided_line_end = -1  # the end of the line whose first unclosed regex was read as a division
    parens: list[bool] = []  # for each open `(`: whether it opens an if / while / for header
    closed_header: bool | None = None  # what the last `)` closed: a header, another `(`, or nothing (None)
    index, size = 0, len(program)
    while index < size:
        char = program[index]
        if char == '"':
            end = index + 1
            while end < size and program[end] not in '"\n':
                end += 2 if program[end] == "\\" else 1
            out.append("0")
            index = end + 1 if end < size and program[end] == '"' else end
            continue
        if char == "#":
            end = program.find("\n", index)
            index = size if end < 0 else end
            continue
        if char == "\\" and program.startswith(("\n", "\r\n"), index + 1):  # a continuation joins the lines
            index += 2 if program[index + 1] == "\n" else 3
            continue
        if char == "/":
            opens = _awk_slash_opens(out, closed_header)
            unclosed = opens and (end := _awk_regex_end(program, index)) is None
            # A regex that the line ends inside is a syntax error, so where awk would run the line the slash
            # divides: the first such slash on a line is read as a division (fix-2 review F2SF1: a variant that
            # drops the backslashes of `/^\/dev\//` leaves one). A second keeps the rest of the line, so a later
            # slash does not scan to the line end again (fix review FSF2: that made the lexer quadratic per line).
            if unclosed and index >= divided_line_end:
                divided_line_end = _awk_line_end(program, index)
                opens = False
            elif opens is None or unclosed:
                end = _awk_line_end(program, index)
                out.extend(program[index:end])
                parens, closed_header, index = [], None, end  # the line's own parens are not tracked
                continue
            if opens:
                out.append("0")
                index = end
                continue
        elif char == "(":
            parens.append(_awk_word_before(out, len(out) - 1) in _AWK_HEADER_KEYWORDS)
        elif char == ")":
            closed_header = parens.pop() if parens else None
        out.append(char)
        index += 1
    return "".join(out)


def _awk_slash_opens(out: list[str], closed_header: bool | None) -> bool | None:
    """Whether a ``/`` after the code *out* opens a regex literal (True) or divides (False); None when it cannot
    be placed. *closed_header* is what the last ``)`` closed."""
    last = len(out) - 1
    while last >= 0 and out[last] in " \t\r":
        last -= 1
    if last < 0 or out[last] in _AWK_OPERAND_START:
        return True
    previous = out[last]
    if previous in "+-":
        return not (last and out[last - 1] == previous)  # `i++ / 2` divides; after a lone sign an operand starts
    if previous == ")":
        return closed_header  # `if (x) /re/` starts a statement; `(a) / 2` divides
    if previous == "$":
        return True  # `$` is unary: its operand starts (`$/re/`; fix-2 review F2SF5)
    if previous.isalnum() or previous == "_":
        return _awk_word_before(out, last) in _AWK_REGEX_KEYWORDS  # `print /re/`; `n / 2`, `getline / 2`
    return False if previous in "]." else None  # `a[i] / 2`, `1. / 2`


def _awk_word_before(out: list[str], last: int) -> str:
    """The identifier that ends at ``out[last]`` (blanks before it skipped), or ``""``."""
    while last >= 0 and out[last] in " \t\r":
        last -= 1
    first = last + 1
    while first and (out[first - 1].isalnum() or out[first - 1] == "_"):
        first -= 1
    return "".join(out[first:last + 1])


def _awk_line_end(program: str, start: int) -> int:
    """Where the line holding *start* ends: its newline, past any backslash-newline continuations."""
    end = program.find("\n", start)
    while end > 0 and program[end - 1] == "\\":
        end = program.find("\n", end + 1)
    return len(program) if end < 0 else end


def _awk_regex_end(program: str, start: int) -> int | None:
    """Where the regex literal opened by the ``/`` at *start* ends (after its closing ``/``), or None when the
    line ends first. A ``/`` inside a bracket expression does not close it. Brackets are counted as gawk's lexer
    counts them (awkgram.y, yylex): a ``[`` opens one outside a bracket expression, and inside one only before
    ``:`` (``[[:alpha:]/]``); a ``]`` closes one unless it is the expression's first member (fix-2 review
    F2SF5). The scan jumps to the next character that matters where it stands (_AWK_REGEX_STOPS)."""
    index, depth, members = start + 1, 0, -1  # open brackets; where the outer expression's members start
    while (stop := _AWK_REGEX_STOPS[depth > 0].search(program, index)) is not None:
        index = stop.start()
        char = program[index]
        if char == "\n":
            return None
        if char == "\\":
            index += 3 if program.startswith("\r\n", index + 1) else 2  # gawk joins a backslash-CRLF too
            continue
        if char == "[":
            depth += 1
            if depth == 1:
                members = index + 1 + program.startswith("^", index + 1)
        elif char == "]":
            depth -= index != members  # `[]…]`: a first `]` is a member
        else:  # a `/` outside brackets
            return index + 1
        index += 1
    return None


# What _awk_regex_end acts on outside a bracket expression, and inside one (there a `[` counts only before `:`).
_AWK_REGEX_STOPS = (re.compile(r"[\\\[/\n]"), re.compile(r"\\|\[:|[\]\n]"))
