"""Where bash evaluates a fetch's output as arithmetic, or parses it as code (hardening round 3 group (d)).

Bash evaluates an indexed array's subscript, ``let``'s words, ``(( … ))`` and ``for (( … ))``, ``$(( … ))`` and
``$[ … ]``, the operands of ``-eq -ne -lt -le -gt -ge`` in ``[[ … ]]`` and the value given to a name with the integer
attribute as arithmetic, and an array subscript in that text runs a command: a fetch there (``arr[$(curl …)]=1``,
``[[ $(curl …) -eq 1 ]]``, ``declare -i x=$(curl …)``) runs fetched code, as group (c)'s ``arr=( [$(curl …)]=1 )``
does (items 31 and 33, review F2N5). ``test`` / ``[`` compare integers without evaluating them, and an associative
array's subscript is a string.

A carrier that parses the shell's expansion again (``eval "x=$(curl …)"``) reads the fetched text inside an
assignment as code (review FN5): :func:`marks_in_code`.

Detection-only; a reading this module cannot finish counts as arithmetic (fail closed).
"""

import bisect
import functools
import re
import shlex
from typing import NamedTuple

from approval.detection.ansi_c import ansi_c_readings
from approval.detection.parser_budget import (
    _HEREDOC_RE, _scan_backtick_end, _scan_dollar_paren_end, _scan_shell, active, charge, heredoc_bodies, memo,
    unterminated_body, written_commands)
from approval.detection.shell_heredoc import _find_heredoc_close, _mask_simple_quotes, data_heredoc_bodies
from approval.detection.variant_case import is_unmarked

# A fetch's command substitution: `$(curl`, `` `wget`` (a path before the name too).
_FETCH_OPEN_RE = re.compile(r"(?:\$\(|`)\s*(?:[\w./~-]*/)?(?:curl|wget)(?![\w-])", re.IGNORECASE)
# Text that may hold one of the arithmetic contexts above: checked first so most commands skip the walk.
_MAY_EVALUATE_RE = re.compile(r"\(\(|\$\[|\[|(?<![\w-])let(?![\w-])|-(?:eq|ne|lt|le|gt|ge)(?![\w-])|-[A-Za-z]*i")
_ARITHMETIC_OPERATORS = frozenset({"-eq", "-ne", "-lt", "-le", "-gt", "-ge"})
_DECLARATIONS = frozenset({"declare", "local", "typeset", "readonly", "export"})
# The declarations that read their words after quote removal and evaluate a quoted word's subscript or integer value
# (``declare -i 'z=c[…]'``); ``readonly`` and ``export`` refuse a quoted subscript and run nothing there (bash 5.3).
_EVALUATING_DECLARATIONS = frozenset({"declare", "local", "typeset"})
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*)(\[)?")
_NAME_RE = re.compile(r"[A-Za-z_]\w*")
_NAME_VALUE_RE = re.compile(r"([A-Za-z_]\w*)\+?=")
_ASSIGNMENT_VALUE_RE = re.compile(r"(?<=[\w\]]=)|(?<=[\w\]]\+=)")  # where an assignment's value starts
_SUBSCRIPT_REF_RE = re.compile(r"\$\{[#!]?([A-Za-z_]\w*)\[")
# The characters taken out of a word before its text is read as arithmetic: more than bash takes out (it keeps a
# backslash inside single quotes), which fails closed.
_QUOTING_CHARS = str.maketrans("", "", "\"'\\")


def unquoted(text: str) -> str:
    """*text* without its quotes, backslashes and line continuations: at least what arithmetic evaluation may see."""
    return text.replace("\\\n", "").translate(_QUOTING_CHARS)


# The programs a command substitution may run inside arithmetic (the closed list, round 3 group (d)): each prints a
# local value, and none can fetch or run another command. By what they print:
ARITHMETIC_PROGRAMS = frozenset({
    "nproc", "getconf", "id", "tput",  # the machine, the user and the terminal
    "date", "stat", "du", "df", "ls", "pwd", "basename", "dirname",  # times, sizes and names of local files
    "wc", "cat", "head", "tail", "cut", "tr", "uniq", "sort", "grep", "jq",  # counts and fields of local text
    "echo", "printf", "expr", "seq",  # literal text and numbers
})
_PLAIN_NAME_RE = re.compile(r"[\w.-]+|/(?:usr/)?bin/[\w.-]+")
_SUBSTITUTION_OPEN_RE = re.compile(r"\$\(|`")
# `$((`, also as the variants that mark command starts write it (`$(\n(`): a line break after `$(` and after `(`.
_ARITHMETIC_OPEN_RE = re.compile(r"\$\((?:[ \t]*\n[ \t\n]*)?\(")
_SPELLED_FETCH_RE = re.compile(r"curl|wget", re.IGNORECASE)
_DECLARING_RE = re.compile(r"(?<![\w-])(?:declare|local|typeset)(?![\w-])")


def may_run_in_arithmetic(text: str) -> bool:
    """Whether *text* may hold a command substitution in arithmetic: an opener of an arithmetic context, or a
    declaration that evaluates its words (``local $(…)`` assigns what the substitution prints, subscripts too), and a
    ``$(`` or backtick, quotes taken out (``$''(``). Text without both holds none of :func:`arithmetic_unlisted`'s."""
    plain = unquoted(text)
    return ("$(" in plain or "`" in plain) and bool(_MAY_EVALUATE_RE.search(text) or _DECLARING_RE.search(plain))


def arithmetic_unlisted(text: str, unmarked: bool | None = None) -> tuple[int, bool] | None:
    """``(start of the span, spells a fetch)`` for the first stretch of *text* bash evaluates as arithmetic in which
    a ``$(…)`` or backtick runs anything but :data:`ARITHMETIC_PROGRAMS` by a plain name: a fetch however spelled, a
    name an expansion or quoting builds (``${X:-curl}``, ``${C}url``, ``w""get``), a variable, an assignment before
    the name, any other program. Every command counts, in pipelines, lists and nested substitutions; ``$(< FILE)``
    reads a file. The span is read as the evaluator gets it (:func:`_evaluated`). *spells a fetch* is whether that
    substitution's text names curl or wget in some reading. None when every substitution runs listed programs.
    Callers ask :func:`may_run_in_arithmetic` first, which is cheap; text it rejects holds none. *unmarked*: whether
    no command-start marker is written into *text* (by default, whether it is a :func:`variant_case.starts_unmarked`
    variant)."""
    bodies, unmarked = None, is_unmarked(text) if unmarked is None else unmarked
    for opened, closed in _merged(_spans(text)):
        piece = unquoted(text[opened:closed])
        if "$(" not in piece and "`" not in piece:
            continue
        if "<<" in text:  # a heredoc body a program reads that runs none of it as shell (CLMF7)
            bodies = _nonrunner_bodies(text) if bodies is None else bodies
            if any(start <= opened and closed <= end for start, end in bodies):
                continue
        evaluated = _evaluated(text[opened:closed])
        if (found := _first_unlisted(evaluated, unmarked)) is not None:
            return opened, bool(_SPELLED_FETCH_RE.search(unquoted(evaluated[found[0]:found[1]])))
    return None


def _merged(spans) -> list[tuple[int, int]]:
    """*spans* with the overlapping ones joined, so that each character is read once (a subscript in a ``let`` word,
    a ``$(( … ))`` in ``(( … ))``, spans that run to the end of an unclosed text)."""
    merged: list[list[int]] = []
    for opened, closed in sorted(spans):
        if merged and opened < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], closed)
        else:
            merged.append([opened, closed])
    return [(opened, closed) for opened, closed in merged]


# The heredoc owners that run nothing of the body as shell (fix round 1, CLMF7), a closed list: cat and tee (bare or
# in /bin or /usr/bin), `git commit` / `git tag` reading the message from stdin, gh reading a body file, and python3
# or node reading their program from stdin (code of another language: its own rules read it). The owner line is one
# simple command with no expansion, group or substitution; text before it is bash_reader's closed prefix grammar.
_NONRUNNER_RE = re.compile(
    r"\s*(?:(?:/usr)?/bin/)?(?P<data>cat|tee)(?=\s|$)"
    r"|\s*git\s+(?:commit|tag)\s(?=.*(?<!\S)(?:-F\s*-|--file(?:=|\s+)-)(?!\S))"
    r"|\s*gh\s+[\w-]+\s+[\w-]+\s(?=.*(?<!\S)(?:--body-file|-F)(?:=|\s))"
    r"|\s*(?:(?:/usr)?/bin/)?(?:python3?|node)\s+-(?=\s|$)")
# A script's extension, taken off a written file's name before shell_heredoc's run-later check: a script in a plain
# directory runs only when later text names it, and nothing may follow a unit that writes one.
_SCRIPT_EXTENSION_RE = re.compile(r"\.(?:sh|bash|zsh|ksh|fish|py|pl|rb|js|mjs|ts|php|lua|r|ps1)$", re.IGNORECASE)


def _nonrunner_bodies(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each heredoc body of *text* that a :data:`_NONRUNNER_RE` owner reads and no shell runs: the
    owner's line is that one simple command, the text before it is the closed prefix grammar or earlier such units,
    and a unit that writes a file (a plain path no shell sources) has only whitespace and further cat or tee units
    after it (``cat > x.sh <<'EOF' … EOF`` then ``bash x.sh`` stays code). An unquoted body counts only when it
    expands nothing (``$(``, ``$((``, ``$[``, ``${``, a backtick): bash runs those itself. Empty past an unparsable or
    unterminated heredoc, and from the first unit that fails (fail closed)."""
    from approval.detection.shell_heredoc import _find_heredoc_close, _scan_heredoc_command_unit

    accepted, start, ok_until = [], 0, 0  # (line start, end of its bodies, bodies, writes a file, cat or tee)
    while start < len(text):
        # A `<\⏎<` is no opener here (round 3d, RT3MF3): no body is taken that was not before.
        end, specs, unknown, operators, _owner = _scan_heredoc_command_unit(text, start, split=False)
        if unknown:
            break
        if not specs:
            start = end + 1
            continue
        cursor, bodies = end + 1, []
        for delimiter, strip_tabs, quoted, _opener in specs:
            if (close := _find_heredoc_close(text, cursor, delimiter, strip_tabs, joins_continuations=not quoted)) is None:
                break
            bodies.append((cursor, close, quoted))
            cursor = close
        owner = None if operators or len(bodies) < len(specs) else _nonrunner_owner(text[start:end])
        if owner is None or not _prefix_runs_nothing(text[ok_until:start]):
            break
        accepted.append((start, cursor, bodies, *owner))
        start = ok_until = cursor
    found, tail_clear = [], not text[ok_until:].strip()
    for k in range(len(accepted) - 1, -1, -1):
        line_start, _end, bodies, writes, data = accepted[k]
        if tail_clear or not writes:
            found += [(s, e) for s, e, quoted in bodies if quoted or not _body_expands(text[s:e])]
        tail_clear = tail_clear and data and not text[accepted[k - 1][1] if k else 0:line_start].strip()
    return found


def _nonrunner_owner(line: str) -> tuple[bool, bool] | None:
    """``(writes a file, is cat or tee)`` for a heredoc owner line of :data:`_NONRUNNER_RE` whose redirections and
    tee's arguments write only plain files no shell sources, ``/dev/null`` or nothing; None for any other line."""
    from approval.detection.shell_heredoc import _CODE_FILE_RE, _PLAIN_PATH_RE, _REDIRECTION_RE, _TEE_ARGS_RE

    masked = _mask_simple_quotes(line)
    if (match := _NONRUNNER_RE.match(line)) is None or any(char in masked for char in "$`(){}"):
        return None
    targets = []
    for redirect in _REDIRECTION_RE.finditer(masked):
        fd, operator, word = redirect.groups()
        if operator in ("<<", "<<-", "<"):
            continue
        if operator not in (">", ">>", ">|") or fd not in ("", "1", "2"):
            return None
        targets.append(word)
    if match.group("data") == "tee":
        targets += [word for tee in _TEE_ARGS_RE.finditer(masked) for word in tee.group(1).split()
                    if not word.startswith("-")]
    targets = [target for target in targets if target != "/dev/null"]
    if not all(_PLAIN_PATH_RE.fullmatch(t) and not _CODE_FILE_RE.search(_SCRIPT_EXTENSION_RE.sub("", t)) for t in targets):
        return None
    return bool(targets), match.group("data") is not None


def _prefix_runs_nothing(prefix: str) -> bool:
    """Whether *prefix*, the text before a heredoc owner, is bash_reader's closed prefix grammar with no redirection,
    group or the words shell_heredoc names that may read the body or change what runs."""
    from approval.detection.bash_reader import first_foreign_command
    from approval.detection.shell_heredoc import _PREFIX_SYNTAX, _PREFIX_WORD_RE

    return not any(marker in prefix for marker in _PREFIX_SYNTAX) and not _PREFIX_WORD_RE.search(prefix) and \
        first_foreign_command(prefix) >= len(prefix)


def _body_expands(body: str) -> bool:
    """Whether the unquoted heredoc body *body* may run a substitution in arithmetic when bash expands it: a ``$((``,
    ``$[``, ``${`` or backtick, or a ``$(…)`` whose body holds another expansion or has no end. A ``$(…)`` without
    one runs its command and only puts the output in the text; arithmetic in it has no substitution to run. The
    detection variants drop a body's backslashes, so ``\\$(`` reads as ``$(`` (fail closed)."""
    if "`" in body:
        return True
    k = body.find("$")
    while k >= 0:
        if body.startswith(("$((", "$[", "${"), k):
            return True
        if body.startswith("$(", k):
            if (end := _scan_dollar_paren_end(body, k)) is None:
                return True
            inner = body[k + 2:end - 1]
            if "$" in inner or "`" in inner:
                return True
            k = end
        else:
            k += 1
        k = body.find("$", k)
    return False


def _bash_steps(text: str, start: int = 0, end: int | None = None, comments: bool = False):
    """``_scan_shell``'s steps over ``text[start:end]`` (substitutions unquoted and in double quotes), each ``$(``
    ending where bash ends it (CXMF1). The shared scanner counts only ``$(`` and ``)``, so a subshell's ``)`` ends
    ``$( (pwd); echo ')' ; docker ps -q )`` early, and what follows reads as the word's own text. Where
    :func:`substitution_end` ends a ``$(`` elsewhere (or the scanner cannot close it), the step runs to that end, and
    the walk goes on after it in the quote state the ``$(`` was read in, as bash's does. Where that reading cannot
    tell the end, the step keeps the scanner's: a caller that reads the text as arithmetic checks
    :func:`substitution_end` itself."""
    end = len(text) if end is None else end
    pos, quote = start, None
    while True:
        for kind, i, j, state in _steps_from(text, pos, end, quote, comments):
            if text.startswith("$(", i) and state != "'" and kind in ("subst", "char"):
                bash = substitution_end(text, i)
                if bash is not None and bash != j and bash <= end:
                    yield "subst", i, bash, state
                    pos, quote = bash, state
                    break
            yield kind, i, j, state
        else:
            return


def _steps_from(text: str, pos: int, end: int, quote: str | None, comments: bool):
    """``_scan_shell``'s steps from *pos* to *end*, read in the quote state *quote* (none, or a double quote): in
    double quotes step by step as ``_scan_shell`` reads them (an escape, a substitution by the shared scanner's end,
    the closing quote), then by ``_scan_shell`` itself."""
    while quote is not None and pos < end:
        charge(1)
        char, step = text[pos], ("char", pos, pos + 1, quote)
        if char == "\\" and pos + 1 < end:
            step = ("esc", pos, pos + 2, quote)
        elif char == '"':
            step, quote = ("quote", pos, pos + 1, quote), None
        elif char == "`" or text.startswith("$(", pos):
            close = _scan_backtick_end(text, pos) if char == "`" else _scan_dollar_paren_end(text, pos)
            step = step if close is None else ("subst", pos, close, quote)
        yield step
        pos = step[2]
    if pos < end:
        yield from _scan_shell(text, pos, end, subst="uq", comments=comments)


def _evaluated(span: str) -> str:
    """The text of *span* as the arithmetic evaluator gets it: the word's quotes taken out as bash takes them out
    (single-quoted text as written, ``\\$``, ``\\```, ``\\"`` and ``\\\\`` resolved in double quotes, a backslash-newline
    joined), each substitution the shell runs first kept as written to bash's end (:func:`_bash_steps`), so that its
    body keeps its own quoting. From a ``$(`` whose end bash's reading cannot tell, the rest is kept as written
    (CXMF1, fail closed: :func:`_first_unlisted` finds no end there)."""
    out = []
    for kind, i, j, quote in _bash_steps(span):
        if kind == "quote":
            continue
        if kind == "esc":
            char = span[i + 1]
            out.append("" if char == "\n" else char if quote is None or char in '$`"\\' else span[i:j])
            continue
        if span.startswith("$(", i) and quote != "'" and (kind == "char" or substitution_end(span, i) is None):
            out.append(span[i:])
            break
        out.append(span[i:j])
    return "".join(out)


def _first_unlisted(text: str, unmarked: bool) -> tuple[int, int] | None:
    """``(start, end)`` in *text* (evaluated arithmetic) of the first ``$(…)`` or backtick whose body runs anything
    but a listed program. Quotes and backslashes hide none here: the evaluator expands a subscript's text again, so a
    ``$(`` inside quotes counts (fail closed). An unclosed one counts. *unmarked*: no command-start marker is in it."""
    pos = 0
    while match := _SUBSTITUTION_OPEN_RE.search(text, pos):
        start = match.start()
        if (opened := _arithmetic_opener(text, start, unmarked)) is not None:  # its text is read on
            pos = opened
            continue
        tick = text[start] == "`"
        end = _scan_backtick_end(text, start) if tick else substitution_end(text, start)
        if end is None or not _runs_listed(text[start + (1 if tick else 2):end - 1]):
            return start, len(text) if end is None else end
        pos = end
    return None


def _arithmetic_opener(text: str, start: int, unmarked: bool) -> int | None:
    """The end of the opener when the ``$(`` at *start* opens an arithmetic expansion, else None. ``$((`` is one
    only when bash reads it so (:func:`is_arithmetic_expansion`). The variants that mark command starts write it as
    ``$(⏎(``: there, and only in a variant that may hold such marks (not :func:`variant_case.is_unmarked`), that form
    is read with the line break taken out; in the command's own text it is a substitution whose body opens a
    subshell. *text* is evaluated arithmetic or a substitution body."""
    if text.startswith("$((", start):
        return start + 3 if is_arithmetic_expansion(text, start) else None
    if unmarked or not (marked := _ARITHMETIC_OPEN_RE.match(text, start)) or not text.startswith("$(", start):
        return None
    end = substitution_end(text, start)
    content = text[start + 2:end - 1].lstrip(" \t\n") if end is not None else ""
    return marked.end() if content.startswith("(") and content.endswith(")") and _balanced(content[1:-1]) else None


def is_arithmetic_expansion(text: str, start: int) -> bool:
    """Whether the ``$((`` at *start* is an arithmetic expansion as bash decides (subst.c, ``param_expand``): the text
    up to the ``)`` that closes the ``$(`` starts with ``(`` and ends with ``)``, and its parentheses between those
    balance. ``$((a) + (b))`` and ``$((docker ps -q) | wc -l)`` are command substitutions."""
    end = substitution_end(text, start)
    return end is not None and _arithmetic_content(text, start, end)


def _arithmetic_content(text: str, start: int, end: int) -> bool:
    content = text[start + 2:end - 1]
    return content.startswith("(") and content.endswith(")") and _balanced(content[1:-1])


def _balanced(text: str) -> bool:
    """bash's ``chk_arithsub``: the parentheses of *text*, outside quotes, never close more than they opened and end
    balanced."""
    depth, k = 0, 0
    while k < len(text):
        char = text[k]
        if char == "\\":
            k += 1
        elif char in "'\"":
            if (k := text.find(char, k + 1)) < 0:
                return False
        elif char in "()":
            depth += 1 if char == "(" else -1
            if depth < 0:
                return False
        k += 1
    return depth == 0


def substitution_end(text: str, start: int) -> int | None:
    """The offset after the ``)`` that ends the ``$(`` at *start* where bash ends it (fix round 1, CLMF2): every
    unquoted ``(`` counts, so a subshell, ``<(…)``, ``>(…)``, ``f()`` and an arithmetic expansion's parentheses do;
    quotes, ``$'…'``, ``${…}`` and backslashes hide what they hold; a nested ``$(`` ends the same way and must end
    where the shared scanner (``parser_budget._scan_dollar_paren_end``) ends it, which the command-start walker reads
    nested bodies by. None where this reading cannot tell the end: a comment, a heredoc, ``case`` (its patterns end
    in ``)``), a backtick body holding a parenthesis, no end, or nesting too deep (fail closed)."""
    return _paren_end(text, start + 2)


def untold_substitution(text: str, *, unterminated: bool = True, suspects: bool = True) -> int | None:
    """The offset of the first ``$(`` the shell runs (outside single quotes and comments, nested in ``$(…)`` and
    backtick bodies too) whose end the shared scanner may not read where bash ends it: :func:`substitution_end` cannot
    tell the end (a ``case``, a heredoc, a comment, a backtick holding a parenthesis), or tells another end than the
    scanner, or neither closes it. After such a ``$(`` every walker built on the scanner may read the rest in a quote
    state bash is not in, so its readings fail closed there. A ``$((`` the scanner closes as arithmetic is read by
    its parentheses, as bash reads it. Where :func:`substitution_end` cannot tell the end only because of text the
    scanner reads as bash does (:func:`_told_end`), the end is told. Without *unterminated*, a ``$(`` neither closes is
    passed over. None when every ``$(`` ends where bash ends it. A quoted-delimiter heredoc body a data program reads
    (:func:`shell_heredoc.data_heredoc_bodies`) runs nothing and is read as blank.

    Round 3d: the told reading is a closed list (:func:`_told_end`). Also found: a backtick body whose bash
    de-escaping (``\\$``, ``\\```, ``\\\\``) holds such a ``$(``; a ``#`` after a ``)`` that closes no substitution,
    ``<(…)`` or ``>(…)``, whose line holds a quote, backslash, backtick or ``$`` (a subshell's ``)#`` starts a comment
    the walkers now read as code); and the start of a heredoc body bash may end elsewhere than the readers (:func:`heredoc_bodies`: one no
    line ends, counted only with *unterminated*, or one with a line near its delimiter, or a ``<<`` it cannot place).
    Without *suspects* (round 3d, RT2MF4) those heredoc readings are not counted: the reading before round 3d.

    Round 3d, RT2MF3: a ``#`` after ``)`` is part of the word only right after a substitution step the scanner read
    outside every heredoc body, or the ``)`` of a ``<(…)`` / ``>(…)`` opened outside heredoc bodies and outside the
    rest of a line after a ``)#`` that may start a comment."""
    hd_bodies, suspect = heredoc_bodies(text)
    text, pending, found = _blank_data_bodies(text), [(0, len(text))], []
    if suspects and suspect is not None and (
            unterminated or any(start == suspect and line < end for start, line, end, _q in hd_bodies)):
        found.append(suspect)
    while pending:
        start, end = pending.pop()
        # The end of the last substitution step and the `)` of the last `<(…)` / `>(…)` read in code (no heredoc body,
        # no line after a `)#` that may start a comment): a `#` there is part of the word, as bash reads it.
        after, opens, procsub, maybe_comment = -1, [], -1, -1
        for kind, i, j, quote in _scan_shell(text, start, end, subst="uq", comments=True):
            body_at = bisect.bisect_right(hd_bodies, (i, len(text) + 1)) - 1 if hd_bodies else -1
            in_body = body_at >= 0 and i < hd_bodies[body_at][1]
            prev, after = after, j if kind == "subst" and not in_body else -1
            if kind == "char" and quote is None and text[i] in "()":
                if text[i] == "(":
                    opens.append(text[i - 1:i] in ("<", ">") and not in_body and i > maybe_comment)
                elif opens and opens.pop():
                    procsub = i
            elif kind == "char" and quote is None and text[i] == "#" and text[i - 1:i] == ")" and i not in (prev, procsub + 1):
                maybe_comment = len(text) if (eol := text.find("\n", i)) < 0 else eol
            if kind == "subst" and text[i] == "`":
                body = text[i + 1:j - 1]
                if "\\" in body and untold_substitution(_BACKTICK_ESCAPE_RE.sub(r"\1", body)) is not None:
                    found.append(i)
                    break
                pending.append((i + 1, j - 1))
            elif kind == "char" and quote is None and text[i] == "#" and text[i - 1:i] == ")" and i not in (prev, procsub + 1) \
                    and _OPAQUE_RE.search(text, i, maybe_comment):
                found.append(i)
                break
            elif quote != "'" and text.startswith("$(", i):
                if kind == "subst" and text.startswith("$((", i) and _arithmetic_content(text, i, j):
                    pending.append((i + 3, j - 2))
                elif kind != "subst" or (substitution_end(text, i) != j and _told_end(text, i + 2) != j):
                    if kind == "subst" or unterminated:
                        found.append(i)  # the rest of this body is read no further: it starts no earlier one
                        break
                else:
                    pending.append((i + 2, j - 1))
    return min(found, default=None)


def untold_in_scripts(text: str, suspects: bool = True) -> bool:
    """Whether *text*, or a quoted string in it read as a script of its own (a ``-c`` payload, ``eval``'s words, the
    command a carrier runs), holds a ``$(`` :func:`untold_substitution` finds. In a quoted string only a ``$(`` the
    shared scanner closes counts: an unclosed one there is prose, or a payload bash refuses to parse."""
    pending, first = [text], True
    while pending:
        script = pending.pop()
        if untold_substitution(script, unterminated=first, suspects=suspects) is not None:  # it blanks the data bodies itself
            return True
        script = _blank_data_bodies(script) if first else script
        first, opened = False, 0
        for kind, i, _j, quote in _scan_shell(script, subst="uq", comments=True):
            if kind != "quote":
                continue
            if quote is None:
                opened = i + 1
            elif "$(" in (body := script[opened:i]):
                pending.append(re.sub(r'\\([$`"\\\n])', r"\1", body) if quote == '"' else body)
    return False


def _blank_data_bodies(text: str) -> str:
    """*text* with each quoted-delimiter heredoc body a data program reads (terminator line included) turned into
    spaces, its line breaks kept, so offsets hold. An unquoted body still runs its substitutions: it stays."""
    for start, end, quoted in data_heredoc_bodies(text) if "<<" in text else ():
        if quoted:
            text = text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]
    return text


_TOLD_STOP_RE = re.compile(r"""[\\'"`$()#<\n]|(?<![^\s;&|()])(?:case|esac)(?=[\s;&|()]|$)""")
_DELIMITER_RE = re.compile(r"""'([\w.-]+)'|"([\w.-]+)"|(\\?)([\w.-]+)""")  # a plain word, quoted whole or escaped
# Where a simple command starts, for reading `case` / `esac` as an argument word (round 3d, RTMF2): a separator or
# grouping character, or a reserved word that a command follows.
_SEGMENT_START_RE = re.compile(r"[;&|(){}!\n]|(?<![\w./-])(?:then|do|else|elif|if|while|until)(?![\w./-])")
# Round 3d, RT3L3: `=`, `*`, `?`, `,`, `+`, `:`, `@` and `%` too (`--include=*.py`): bash reads no reserved word after
# such a word, an assignment word included (bchk/bl3.sh in round 4's scratch).
_PLAIN_NAME_WORD_RE = re.compile(r"[\w./=*?,+:@%-]+")
# First words after which the next word may be a reserved word to bash (`coproc case`, `function f case`,
# `time -p -- case`, `for x in case`), or that are one: no plain command name.
_KEYWORD_LEADS = frozenset({"coproc", "function", "time", "case", "esac", "for", "select", "in", "fi", "done"})
_BACKTICK_ESCAPE_RE = re.compile(r"\\([$`\\])")  # what bash takes out of a backtick body before it parses it
_OPAQUE_RE = re.compile(r"""['"`\\$]""")  # text whose reading as code or as a comment differs in quote state


def _argument_word(text: str, body: int, pos: int) -> bool:
    """Whether the ``case`` or ``esac`` at *pos* is an argument word of a simple command, by a closed list: the text
    of its command, from the last separator, grouping character or reserved word after *body*, starts with a plain
    name that no reserved word may follow (not ``coproc``, ``function``, ``time``, ``for``, ``select``, …) and holds a
    word before it. Anything else may be a keyword to bash. Round 3d, RT2MF2: that start is an unescaped separator
    (``!``, ``{`` and ``}`` only as words of their own), and every word from it is plain (no quote, ``$``, backslash,
    ``!``, ``{`` or ``}``)."""
    before = text[body:pos]
    starts = list(_SEGMENT_START_RE.finditer(before))
    if starts and (_escaped_at(before, starts[-1].start()) or starts[-1][0] in "!{}" and not (
            before[starts[-1].start() - 1:starts[-1].start()] in ("", " ", "\t", "\n", ";", "&", "|", "(", ")")
            and before[starts[-1].end():starts[-1].end() + 1] in (" ", "\t", "\n"))):
        return False
    words = before[starts[-1].end() if starts else 0:].split()
    return bool(words) and all(map(_PLAIN_NAME_WORD_RE.fullmatch, words)) and words[0] not in _KEYWORD_LEADS


def _escaped_at(text: str, pos: int) -> bool:
    """Whether the character at *pos* follows an odd run of backslashes."""
    return (pos - len(text[:pos].rstrip("\\"))) % 2 == 1


def _told_end(text: str, pos: int) -> int | None:
    """The end of the ``$(`` whose body starts at *pos* as bash reads it, through text the shared scanner reads with
    no effect on what follows (:func:`_neutral`): a comment, a heredoc body, a backtick body, whose quotes and
    parentheses balance; ``case`` and ``esac`` as argument words. None for a ``case`` or ``esac`` keyword, an
    unterminated heredoc, any such text the scanner reads otherwise, and what :func:`substitution_end` cannot read.

    Round 3d makes this a closed list. On it: plain words and operators; ``'…'``, ``"…"`` and ``$"…"``; ``$name`` and
    the special parameters; ``${…}`` that :func:`_brace_end` reads; ``$(…)`` and backticks that are told themselves;
    ``$((…))`` with arithmetic content; ``$'…'`` outside double quotes; subshells, groups, ``f()``, ``<(…)``,
    ``>(…)``, arrays, extglob and ``[[ … =~ … ]]``, whose parentheses balance as bash's do; a comment after a blank,
    ``;``, ``&``, ``|``, ``(`` or a line break; a heredoc whose delimiter is a plain word, ended by bash's terminator
    rule with no line :func:`parser_budget.near_terminator` reads as its delimiter; a here-string; ``case`` and
    ``esac`` as argument words (:func:`_argument_word`). Everything else is None (untold): ``$[``, a funsub or valsub
    ``${ …; }``, ``${|…}``, a ``#`` after ``)``, a ``case`` or ``esac`` that may be a keyword, and any construct no one
    has named yet that the readers pass as plain text only if bash does too."""
    body, depth, heredocs = pos, 1, []
    while match := _TOLD_STOP_RE.search(text, pos):
        charge(match.start() - pos + 1)
        pos, char = match.start(), match.group()
        if char in ("case", "esac"):
            if not _argument_word(text, body, pos):
                return None
            pos += len(char)
        elif char == "\n":
            pos += 1
            for delimiter, strip_tabs, quoted in heredocs:
                close = _find_heredoc_close(text, pos, delimiter, strip_tabs, joins_continuations=not quoted,
                                            strict=True)
                if close is None or not _neutral(text, pos, close):
                    return None
                charge(close - pos)
                pos = close
            heredocs.clear()
        elif char == "#" and text[pos - 1] == ")":
            return None
        elif char == "#" and text[pos - 1] in " \t\n;&|(":
            stop = text.find("\n", pos)
            if stop < 0 or not _neutral(text, pos, stop):
                return None
            pos = stop
        elif char == "<" and text.startswith("<\\\n", pos):
            return None  # `<\⏎<` is `<<` to bash (round 3d, RT3MF3): not read here
        elif char == "<" and text.startswith("<<", pos) and not text.startswith("<<<", pos):
            if (opener := _HEREDOC_RE.match(text, pos)) is None or (word := _DELIMITER_RE.fullmatch(opener[2])) is None:
                return None  # a delimiter whose quote removal is not plain: not read here
            heredocs.append((word[1] or word[2] or word[4], bool(opener[1]), word[4] is None or bool(word[3])))
            pos = opener.end()
        elif char == "`":
            if (end := _scan_backtick_end(text, pos)) is None or not _neutral(text, pos + 1, end - 1):
                return None
            pos = end
        elif char in "()":
            depth += 1 if char == "(" else -1
            if depth == 0:
                return None if heredocs else pos + 1
            pos += 1
        elif char == "<":
            pos += 3 if text.startswith("<<<", pos) else 1
        elif (pos := _skip_quoted(text, pos)) is None:
            return None
    return None


def _neutral(text: str, start: int, end: int) -> bool:
    """Whether the shared scanner, reading ``text[start:end]`` (text bash does not parse as code there), leaves no
    quote open and balances its parentheses, so that it reads what follows as bash does."""
    depth, quote = 0, None
    for kind, i, _j, state in _scan_shell(text, start, end):
        if kind == "quote":
            quote = None if quote else text[i]
        elif kind == "char" and state is None and text[i] in "()":
            depth += 1 if text[i] == "(" else -1
            if depth < 0:
                return False
    return depth == 0 and quote is None


def _paren_end(text: str, pos: int) -> int | None:
    try:
        return _bash_end(text, pos)
    except RecursionError:
        return None


_BODY_STOP_RE = re.compile(r"""[\\'"`$()#<]|(?<![^\s;&|()])(?:case|esac)(?=[\s;&|()]|$)""")


def _ends(text: str) -> dict:
    """The ends already read in *text* (fix round 1, CLL4): ``("(", pos)`` for :func:`_bash_end` and ``("scan[",
    pos)`` for :func:`_closing`. A scan records the end of every parenthesis or bracket it opens and closes inside,
    which a scan started there would find the same way (the reading at that offset carries no state), so nested
    openers are read once: one linear pass, not one per opener. Inside a budget the record is the detection call's
    own (a later call spends its own budget, as :func:`_spans`); outside one, a cache no budgeted call reads."""
    if (budget := active()) is not None:
        return budget.memo.setdefault((_ends, text), {})
    return _unbudgeted_ends(text)


@functools.lru_cache(maxsize=16)
def _unbudgeted_ends(text: str) -> dict:
    return {}


def _bash_end(text: str, pos: int) -> int | None:
    """:func:`substitution_end` from *pos*, the first offset of the body."""
    ends = _ends(text)
    if ("(", pos) in ends:
        return ends[("(", pos)]
    depth, opened = 1, [pos]
    while match := _BODY_STOP_RE.search(text, pos):
        charge(match.start() - pos + 1)  # what this scan reads itself: a nested body charges its own
        pos, char = match.start(), match.group()
        if char in ("case", "esac") or (char == "#" and (pos == 0 or text[pos - 1] in " \t\n;&|()")):
            break
        if char == "<" and text.startswith(("<<", "<\\\n"), pos):  # `<\⏎<` is `<<` (round 3d, RT3MF3)
            if not text.startswith("<<<", pos):
                break
            pos += 3
            continue
        if char in "()":
            depth += 1 if char == "(" else -1
            if char == "(":
                opened.append(pos + 1)
            else:
                ends[("(", opened.pop())] = pos + 1
            if depth == 0:
                return pos + 1
            pos += 1
            continue
        if (pos := _skip_quoted(text, pos)) is None:
            break
    ends.update((("(", start), None) for start in opened)  # each still open meets the same stop
    return None


def _skip_quoted(text: str, pos: int) -> int | None:
    """The offset after the quoted text, escape, backtick body or expansion at *pos* (a stop of
    :data:`_BODY_STOP_RE` that is no parenthesis), or *pos* + 1 for a ``$``, ``#`` or ``<`` that opens none."""
    char = text[pos]
    if char == "\\":
        return pos + 2
    if char == "'":
        end = text.find("'", pos + 1)
        return None if end < 0 else end + 1
    if char == '"':
        return _double_quoted_end(text, pos + 1)
    if char == "`":
        end = _scan_backtick_end(text, pos)
        return None if end is None or "(" in text[pos:end] or ")" in text[pos:end] else end
    if text.startswith("$(", pos):  # an arithmetic expansion's end need not agree: no walker reads its text as commands
        end = _bash_end(text, pos + 2)
        agrees = end is not None and (_shared_agrees(text[pos:end]) or _arithmetic_content(text, pos, end))
        return end if agrees else None
    if text.startswith("${", pos):
        return _brace_end(text, pos + 2)
    if text.startswith("$[", pos):  # bash reads `$[ … ]` to its own `]`, a `)` inside too: off the list (RTMF1, RTMF4)
        return None
    if text.startswith("$'", pos):
        match = _ANSI_C_RE.match(text, pos)
        return match.end() if match else None
    return pos + 1


def _shared_agrees(piece: str) -> bool:
    """Whether the shared scanner ends the ``$(…)`` *piece* where it ends (it reads only up to its end, so the piece
    alone gives the answer). Read once per piece (CLL4): an argument word holding nested substitutions is read again
    for its literal text, and the same pieces recur in every word that encloses them. Inside a budget, the budget's
    memo (as :func:`_spans`)."""
    return memo(_ends_at_end, piece) if active() is not None else _unbudgeted_agrees(piece)


def _ends_at_end(piece: str) -> bool:
    return _scan_dollar_paren_end(piece, 0) == len(piece)


_unbudgeted_agrees = functools.lru_cache(maxsize=1024)(_ends_at_end)


_ANSI_C_RE = re.compile(r"\$'(?:\\.|[^'\\])*'", re.DOTALL)


def _double_quoted_end(text: str, pos: int) -> int | None:
    """The offset after the ``"`` that closes double-quoted text whose first character is at *pos*."""
    while pos < len(text):
        char = text[pos]
        if char == '"':
            return pos + 1
        if char == "\\":
            pos += 2
        elif text.startswith("${", pos):
            if (pos := _brace_end(text, pos + 2, quoted=True)) is None:
                return None
        elif char == "`" or (char == "$" and text.startswith(("$(", "$["), pos)):
            if (pos := _skip_quoted(text, pos)) is None:
                return None
        else:
            pos += 1
    return None


_BRACE_START_RE = re.compile(r"[A-Za-z0-9_#!@*?$-]")  # a name or special parameter, or the `#` / `!` prefix


def _brace_end(text: str, pos: int, quoted: bool = False) -> int | None:
    """The offset after the ``}`` that closes the ``${`` before *pos*: a bare ``{`` nests, as bash counts it. By a
    closed list (round 3d): None unless a name or special parameter (or the ``#`` / ``!`` prefix) comes first, so a
    funsub ``${ cmd; }`` or valsub ``${| cmd; }`` (bash 5.3, a command list whose comments and heredocs may hold a
    ``}``) is untold (RTMF3); None for a ``$[`` (RTMF4) and, in double quotes (*quoted*), for a ``'`` or ``$'``, which
    bash reads as a quote or as plain text by the operator."""
    if not _BRACE_START_RE.match(text, pos):
        return None
    depth = 1
    while pos < len(text):
        char = text[pos]
        if char in "{}":
            depth += 1 if char == "{" else -1
            if depth == 0:
                return pos + 1
            pos += 1
        elif quoted and (char == "'" or text.startswith("$'", pos)):
            return None
        elif char in "\\'\"`" or (char == "$" and text.startswith(("$(", "${", "$'", "$["), pos)):
            if (pos := _skip_quoted(text, pos)) is None:
                return None
        else:
            pos += 1
    return None


def _runs_listed(body: str) -> bool:
    """Whether every command of the substitution body *body* (each pipeline and list element, the substitutions
    nested in it, a subshell's or a group's commands) is a listed program named by a plain word: a bare name, or
    ``/bin/`` or ``/usr/bin/`` and a name, after one backslash that only turns an alias off (``\\wc``). Every other
    word of it, each argument and each redirection's target, is a literal word (:func:`_literal_text`; the redesign
    of item 118): a word of the shell's own text, which no expansion, quoting form or shell option turns into other
    text, so that a listed program's closed reading reads what it gets. The one exception is the file an input
    redirection reads (:func:`_redirection_closed`). A command of redirections only (``< FILE``) runs no program:
    it reads a file, and its targets are no program's words. Each command is read to its end (:func:`_simple_command`,
    LWMF1), and the redirections a subshell takes after its ``)`` are read as its commands' are."""
    from approval.detection.patterns import _iter_shell_command_starts

    for start in _iter_shell_command_starts(body):
        if (read := _simple_command(body, start)) is None:
            return False
        words, redirections, closing = read
        if not all(_redirection_closed(operator, target) and (operator != "<<<" or _literal_prints_no_code(target))
                   for operator, target in closing):
            return False
        if not words:
            continue
        name = words[0].removeprefix("\\")
        if not _PLAIN_NAME_RE.fullmatch(name) or name.rsplit("/", 1)[-1] not in ARITHMETIC_PROGRAMS:
            return False
        if any(_literal_text(word) is None for word in words[1:]) or not all(
                _redirection_closed(operator, target) for operator, target in redirections):
            return False
        here_strings = [target for operator, target in redirections if operator == "<<<"]
        if not _arguments_print_no_code(name.rsplit("/", 1)[-1], words[1:], here_strings):
            return False
    return True


_AND_REDIRECTION_RE = re.compile(r"&>>?")  # `&>` and `&>>` redirect stdout and stderr: a redirection, no separator


def _simple_command(text: str, pos: int) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]] | None:
    """The words of the simple command at *pos*, redirections left out, up to its end, its redirections as
    ``(operator, target)``, the operator as written with its descriptor (``<<<`` for a here-string), and the
    redirections of each subshell whose ``)`` ends it. A word of line continuations only (``\\`` and a newline) is no
    word: bash takes them out before it reads words, so the reader does too, lest such a word stand where printf's
    format does.

    The command ends at the end of *text*, at a separator ``;``, ``&`` or ``|`` (the next command starts after it), at
    the ``(`` of a subshell at its start or after a line break, or at the ``)`` that closes a subshell: what follows
    that ``)`` on its line is the subshell's redirections, read up to the next such end (a ``(`` there opens the next
    subshell: a detection variant may join the line break before it into a space). Anywhere else the reader stops
    where the command does not end, and the result is None (LWMF1, fail closed): at a ``(`` after a word or
    redirection (a process substitution ``<(…)`` or ``>(…)``, extglob, ``name()``), at a redirection whose target is
    empty (``< <(…)``), at a word after a subshell's ``)``. Each ``(`` starts a command of its own
    (:func:`patterns._iter_shell_command_starts`), so the text after it is read there."""
    from approval.detection.patterns import _SHELL_REDIRECTION_RE, _read_shell_word, _skip_shell_whitespace

    def next_word(pos):
        while (read := _read_shell_word(text, pos))[0] < read[1] and not read[2].replace("\\\n", ""):
            pos = read[1]
        return read

    words, redirections, closing = [], [], []
    fresh, after = True, False  # nothing read since the start or a newline; past a subshell's `)`
    while True:
        skipped = _skip_shell_whitespace(text, pos)
        if "\n" in text[pos:skipped]:
            if after:
                return words, redirections, closing
            fresh = True
        pos = skipped
        if redirect := _SHELL_REDIRECTION_RE.match(text, pos) or _AND_REDIRECTION_RE.match(text, pos):
            here = text.startswith("<<<", redirect.start())
            target_start, pos, target = next_word(redirect.end() + here)
            if target_start == pos:
                return None
            (closing if after else redirections).append((redirect.group() + "<" * here, target))
            fresh = False
            continue
        word_start, word_end, word = _read_shell_word(text, pos)
        if word_start < word_end:
            if word.replace("\\\n", ""):
                if after:
                    return None
                words.append(word)
                fresh = False
            pos = word_end
            continue
        if pos == len(text) or text[pos] in ";&|":
            return words, redirections, closing
        if text[pos] == ")":
            pos, after = pos + 1, True
            continue
        return (words, redirections, closing) if text[pos] == "(" and (fresh or after) else None


# The file an input redirection reads may also be named by one quoted expansion of a name (`< "$f"`): a file name
# there is no option, and what a file holds is out of this reading's scope (CLN14).
_INPUT_EXPANSION_RE = re.compile(r'"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})"')


def _redirection_closed(operator: str, target: str) -> bool:
    """Whether a redirection of a command in arithmetic is of the closed forms: a literal target, or for ``<``
    (``0<``) one of :data:`_INPUT_EXPANSION_RE`. A heredoc (``<<``, ``<<-``) is off the list: its body is text the
    reading would have to read line by line (fail closed)."""
    if operator.endswith("<<") and not operator.endswith("<<<"):
        return False
    return _literal_text(target) is not None or (operator in ("<", "0<") and bool(_INPUT_EXPANSION_RE.fullmatch(target)))


# What a listed program prints from its own words (fix round 1, CLMF3): the text is evaluated again, and a `$(` or a
# backtick in it runs. Every word is a literal word (:func:`_literal_text`), and each argument and here-string word a
# program prints may hold only printable ASCII, and no `$`, no backtick and no backslash but `\n` and `\t` (printf's,
# echo -e's and date's escapes would build any character; with only those two, neither `-e`, `xpg_echo` nor
# POSIXLY_CORRECT changes what echo prints). No word of the command may hold a character above 0x7E (fix round 2,
# CLFMF2: `cat -v` prints the byte 0xA4 as `M-$`; a literal word holds none). Each program takes a closed option list
# (:data:`_GRAMMARS`). grep's pattern prints nothing of itself; tr and jq build their output from their sets and
# filter, so they take closed forms only.
_CODE_IN_LITERAL_RE = re.compile(r"[$`]|\\(?![nt])|[^\x20-\x7e]")
_HIGH_CHARACTER_RE = re.compile(r"[^\x00-\x7e]")


def _arguments_print_no_code(program: str, args: list[str], here_strings: list[str]) -> bool:
    if any(_HIGH_CHARACTER_RE.search(word) for word in [*args, *here_strings]):
        return False
    if program == "tr":
        return _tr_closed(args) and all(_literal_prints_no_code(word) for word in here_strings)
    if program == "jq":
        return _jq_closed(args) and all(_literal_prints_no_code(word) for word in here_strings)
    if program == "printf" and not _printf_closed(args):
        return False
    if program in _GRAMMARS and not _options_closed(program, args):
        return False
    printed = _grep_operands(args) if program == "grep" else args
    return all(_literal_prints_no_code(word) for word in [*printed, *here_strings])


# printf's directives (redesign, item 118): `%[flags][width][.precision][hjlLtz]*CONV`, with CONV a conversion that
# prints a number, a character or an argument's text (`%b` reads escapes in a literal argument, whose printed text
# holds none but `\n` and `\t`). Any other `%` blocks: `%q` and `%Q` quote with `$'…'`, `%n` assigns, `%(…)T`.
_PRINTF_DIRECTIVE_RE = re.compile(r"%[-+ #0']*(?:\d+|\*)?(?:\.(?:\d+|\*)?)?[hjlLtz]*[diouxXeEfFgGaAcsb%]")


def _printf_closed(args: list[str]) -> bool:
    """Whether printf's words *args* print only their text: the format, first, is no option (``-v`` assigns, and a
    subscript in the name runs a command), and each ``%`` in it starts a directive of :data:`_PRINTF_DIRECTIVE_RE`."""
    if not args:
        return True
    if (form := _literal_text(args[0])) is None or form.startswith("-"):
        return False
    pos = 0
    while (pos := form.find("%", pos)) >= 0:
        if (directive := _PRINTF_DIRECTIVE_RE.match(form, pos)) is None:
            return False
        pos = directive.end()
    return True


def _literal_prints_no_code(word: str) -> bool:
    literal = _literal_text(word)
    return literal is not None and not _CODE_IN_LITERAL_RE.search(literal)


# A literal word (redesign, item 118) is made only of these segments: unquoted characters from
# `[A-Za-z0-9_.,:=+/%@-]`; single-quoted printable ASCII (0x20-0x7E); double-quoted printable ASCII but `$` and the
# backtick, with a backslash only in `\n` or `\t` (bash keeps both characters); and a backslash-newline outside single
# quotes, a line continuation bash takes out before it reads words. Any other character makes the word non-literal,
# a closed list: `$` or a backtick outside single quotes, an unquoted `{`, `}`, `~`, `*`, `?`, `[`, `]`, `!`, `^`,
# `#` or backslash, `$'…'` and `$"…"`, any byte outside 0x20-0x7E, and every form nobody has named yet.
_LITERAL_SEGMENT_RE = re.compile(
    r"([A-Za-z0-9_.,:=+/%@-]+)|\\\n()|'([\x20-\x26\x28-\x7e]*)'"
    r'|"((?:[\x20\x21\x23\x25-\x5b\x5d-\x5f\x61-\x7e]|\\[nt]|\\\n)*)"')


def _literal_text(word: str) -> str | None:
    """The text of *word* after quote removal (line continuations taken out) when it is a literal word
    (:data:`_LITERAL_SEGMENT_RE`); None for any other word."""
    out, pos = [], 0
    while pos < len(word):
        if (segment := _LITERAL_SEGMENT_RE.match(word, pos)) is None:
            return None
        out.append(segment.group(segment.lastindex).replace("\\\n", ""))
        pos = segment.end()
    return "".join(out)


class _Grammar(NamedTuple):
    """A listed program's closed option list. *flags*: short options without a value; *valued*: short options whose
    value is the rest of the word or the next word; *longs* / *long_valued*: the same for long options (the value
    after ``=`` or the next word); *optional*: ``(name, pattern)`` of options whose value is optional, given bare or
    attached (``--name=VALUE``, ``-IVALUE``) and never the next word, the value (empty when bare) matching the
    pattern; *numeric*: what ``-NUM`` is (``"option"``, a count; ``"operand"``, a negative number); *permute*:
    options may follow operands (GNU getopt), else the first operand ends them."""

    flags: str = ""
    valued: str = ""
    longs: frozenset = frozenset()
    long_valued: frozenset = frozenset()
    optional: tuple = ()
    numeric: str = ""
    permute: bool = True


# Each listed program's closed option list (fix round 1, CLMF6, for sort and grep; fix round 2, CLFMF1 and CLFMF2, for
# every program but tr, jq, echo, printf and expr, which have readers of their own): an option is on it only when
# what it prints is the program's input, its own literal text, digits, spaces, tabs or newlines. Long options match
# whole: GNU programs take a unique prefix (`--com=sh`), so any other spelling blocks. Off the lists, among others:
# sort's --compress-program, --files0-from and --random-source; grep's --label (it prints its value), --color=always
# and ugrep's --filter, --pager, --config and `---FILE`; cat's -v, -A, -e, -t, -E and -T (a high byte prints as
# `M-$`, a line end as `$`); head's and tail's -v and -f; wc's --files0-from; ls's long, quoting and color forms;
# stat's default output, -t, -f and %N; id without -u, -g or -G; date's --set; df without --output.
_F = frozenset
_COLOR_VALUES = "|never|no|none|auto|tty|if-tty"
_ISO_VALUES = "|date|hours|minutes|seconds|ns"
_DF_FIELD = "(?:itotal|iused|iavail|ipcent|size|used|avail|pcent)"
_HEAD_GRAMMAR = _Grammar("qz", "nc", _F({"--quiet", "--silent", "--zero-terminated"}), _F({"--lines", "--bytes"}),
                         numeric="option")
_GRAMMARS = {
    "sort": _Grammar("bdfghiMnRrVcCsuzm", "ktSTo", _F({
        "--ignore-leading-blanks", "--dictionary-order", "--ignore-case", "--general-numeric-sort",
        "--human-numeric-sort", "--ignore-nonprinting", "--month-sort", "--numeric-sort", "--random-sort", "--reverse",
        "--version-sort", "--merge", "--stable", "--unique", "--zero-terminated"}), _F({
            "--key", "--field-separator", "--buffer-size", "--temporary-directory", "--output", "--parallel",
            "--sort"}), (("--check", "|diagnose-first|quiet|silent"),)),
    "grep": _Grammar("civwxEFGPqsnohHlLrRzaIUbTZ", "efmABCdD", _F({
        "--count", "--ignore-case", "--no-ignore-case", "--invert-match", "--word-regexp", "--line-regexp",
        "--extended-regexp", "--fixed-strings", "--basic-regexp", "--perl-regexp", "--quiet", "--silent",
        "--no-messages", "--line-number", "--only-matching", "--no-filename", "--with-filename",
        "--files-with-matches", "--files-without-match", "--recursive", "--dereference-recursive", "--null-data",
        "--text", "--byte-offset", "--initial-tab", "--null", "--line-buffered"}), _F({
            "--regexp", "--file", "--max-count", "--after-context", "--before-context", "--directories", "--devices",
            "--include", "--exclude", "--exclude-dir", "--binary-files"}),
        (("--color", _COLOR_VALUES), ("--colour", _COLOR_VALUES), ("--context", r"\d*"))),
    "nproc": _Grammar(longs=_F({"--all"}), long_valued=_F({"--ignore"})),
    "getconf": _Grammar(),
    "id": _Grammar("ugGrz", longs=_F({"--user", "--group", "--groups", "--real", "--zero"})),
    "tput": _Grammar(valued="T"),
    "date": _Grammar("uR", "dfr", _F({"--utc", "--universal", "--rfc-email"}),
                     _F({"--date", "--file", "--reference", "--rfc-3339"}),
                     (("I", _ISO_VALUES), ("--iso-8601", _ISO_VALUES))),
    "stat": _Grammar("L", "c", _F({"--dereference"}), _F({"--format", "--printf"})),
    "du": _Grammar("sbkmaxLlPDHS", "dt", _F({
        "--summarize", "--bytes", "--all", "--one-file-system", "--dereference", "--count-links", "--apparent-size",
        "--separate-dirs", "--no-dereference", "--dereference-args"}), _F({"--max-depth", "--threshold", "--exclude"})),
    "df": _Grammar("kPila", "tx", _F({"--local", "--all", "--inodes", "--portability"}),
                   _F({"--type", "--exclude-type"}), (("--output", f"{_DF_FIELD}(?:,{_DF_FIELD})*"),)),
    "ls": _Grammar("1aAdrtSUXvicuRCxfLH", longs=_F({
        "--all", "--almost-all", "--directory", "--reverse", "--recursive", "--dereference",
        "--dereference-command-line", "--inode"})),
    "pwd": _Grammar("LP", longs=_F({"--logical", "--physical"})),
    "basename": _Grammar("az", "s", _F({"--multiple", "--zero"}), _F({"--suffix"}), permute=False),
    "dirname": _Grammar("z", longs=_F({"--zero"})),
    "wc": _Grammar("lwcmL", longs=_F({"--lines", "--words", "--bytes", "--chars", "--max-line-length"})),
    "cat": _Grammar("usnb", longs=_F({"--squeeze-blank", "--number", "--number-nonblank"})),
    "head": _HEAD_GRAMMAR,
    "tail": _HEAD_GRAMMAR,
    "cut": _Grammar("nszw", "bcdfFO", _F({"--complement", "--only-delimited", "--zero-terminated", "--no-partial"}),
                    _F({"--bytes", "--characters", "--fields", "--delimiter", "--output-delimiter"}),
                    (("--whitespace-delimited", "|trimmed"),)),
    "uniq": _Grammar("cduiDz", "fsw", _F({"--count", "--repeated", "--unique", "--ignore-case", "--zero-terminated"}),
                     _F({"--skip-fields", "--skip-chars", "--check-chars"}),
                     (("--all-repeated", "|none|prepend|separate"), ("--group", "|separate|prepend|append|both")),
                     numeric="option"),
    "seq": _Grammar("w", "fs", _F({"--equal-width"}), _F({"--format", "--separator"}), numeric="operand",
                    permute=False),
}
_COUNT_RE = re.compile(r"-\d+")
_NEGATIVE_NUMBER_RE = re.compile(r"-\d[\d.]*")
_TPUT_NUMBERS = frozenset({"cols", "lines", "colors", "pairs", "it"})  # `init` and `reset`: $TERM's own strings
_STAT_FORMAT_RE = re.compile(r"(?:[^%]|%%|%[-#+ 0']*\d*(?:\.\d*)?[sbBihugXYZWxyzwadDtTofn])*")
_ID_PICKS = frozenset({"u", "g", "G", "--user", "--group", "--groups"})


def _options_closed(program: str, args: list[str]) -> bool:
    """Whether every option of *program*'s argument words *args* is on its closed list (:data:`_GRAMMARS`), and the
    program's own conditions hold. Its words are literal words (:func:`_runs_listed`). Words after ``--`` are
    operands."""
    grammar = _GRAMMARS[program]
    optional, operands, seen, values, k = dict(grammar.optional), [], set(), [], 0
    while k < len(args):
        word, plain = args[k], unquoted(args[k])
        if operands and not grammar.permute:
            operands += args[k:]
            break
        if plain == "--":
            operands += args[k + 1:]
            break
        if not plain.startswith("-") or plain == "-" or (
                grammar.numeric == "operand" and _NEGATIVE_NUMBER_RE.fullmatch(plain)):
            operands.append(word)
        elif grammar.numeric == "option" and _COUNT_RE.fullmatch(plain):
            pass
        elif plain.startswith("--"):
            name, eq, value = plain.partition("=")
            if name in optional:  # bare and then `--`: a grep that takes the next word would read on as options
                if not re.fullmatch(optional[name], value) or (
                        not eq and [unquoted(w) for w in args[k + 1:k + 2]] == ["--"]):
                    return False
            elif name in grammar.long_valued:
                values.append((name, value if eq else args[k + 1] if k + 1 < len(args) else ""))
                k += 0 if eq else 1
            elif not (name in grammar.longs and not eq):
                return False
            seen.add(name)
        else:
            for n, letter in enumerate(plain[1:], 2):
                seen.add(letter)
                if letter in optional:
                    if not re.fullmatch(optional[letter], plain[n:]):
                        return False
                    break
                if letter in grammar.valued:
                    values.append((letter, plain[n:] or (args[k + 1] if k + 1 < len(args) else "")))
                    k += 0 if plain[n:] else 1
                    break
                if letter not in grammar.flags:
                    return False
        k += 1
    return _operands_closed(program, operands, seen, values)


def _operands_closed(program: str, operands: list[str], seen: set, values: list) -> bool:
    """The conditions of *program* beyond its option list: id prints numbers only with -u, -g or -G; stat prints
    only by a format of the closed directives (read, as the options are, without quotes and backslashes: the printed
    text of the word holding it allows no backslash but ``\\n`` and ``\\t``); tput prints only the numbers its closed
    capabilities name, or ``init`` / ``reset`` for ``$TERM``; df prints numbers only with ``--output``'s fields."""
    if program == "id":
        return bool(seen & _ID_PICKS)
    if program == "stat":
        formats = [value for option, value in values if option in ("c", "--format", "--printf")]
        return bool(formats) and all(_STAT_FORMAT_RE.fullmatch(unquoted(value)) for value in formats)
    if program == "tput":
        caps = _TPUT_NUMBERS | (set() if "T" in seen else {"init", "reset"})
        return bool(operands) and all(unquoted(word) in caps for word in operands)
    if program == "df":
        return "--output" in seen
    return True


def _grep_operands(args: list[str]) -> list[str]:
    """grep's argument words but its patterns (the first operand, or each ``-e``/``--regexp`` value with which there
    is none): a pattern selects lines and prints nothing of itself. An option with an optional value (``--color``)
    never takes the next word."""
    grammar = _GRAMMARS["grep"]
    printed, k, patterns, operands = [], 0, False, []
    while k < len(args):
        plain = unquoted(args[k])
        if plain == "--":
            operands += args[k + 1:]
            break
        if plain.startswith("--") or not plain.startswith("-") or plain == "-":
            name = plain.partition("=")[0]
            patterns = patterns or name in ("--regexp", "--file")
            if name in grammar.long_valued and "=" not in plain:
                k += 1  # its value is the next word: a pattern (`--regexp`) or a name
            elif not plain.startswith("--"):
                operands.append(args[k])
            k += 1
            continue
        value_next = False
        for n, letter in enumerate(plain[1:], 2):
            if letter in grammar.valued:
                patterns, value_next = patterns or letter in "ef", not plain[n:]
                printed += [] if letter == "e" else [args[k]]
                break
        else:
            printed.append(args[k])
        k += 2 if value_next else 1
    return printed + (operands if patterns else operands[1:])


# tr's closed forms (CLMF3): it prints its input with characters deleted, squeezed or translated. Deleting and
# squeezing add no character; a translation's SET2 must be literal text of closed tokens (fix round 2, CLFMF3): the
# classes, the whole ranges `a-z`, `A-Z` and `0-9`, single plain characters, `\n`, `\t`, and `-` only first or last.
# Any other range builds what lies between its ends (`' -/'` holds `$`, `(` and `)`; `A-z` the backtick), and an
# octal escape such as `\044` makes a `$`; `[=c=]` and `[c*n]` are off the list too.
_TR_FLAGS = frozenset("dscCt")
_TR_LONG = frozenset({"--delete", "--squeeze-repeats", "--complement", "--truncate-set1"})
_TR_SET2_TOKENS_RE = re.compile(
    r"(?:\[:(?:upper|lower|digit|alpha|alnum|space|blank):\]|a-z|A-Z|0-9|[A-Za-z0-9 _.,:+/=]|\\[nt])*")


def _tr_closed(args: list[str]) -> bool:
    options, sets = "", []
    for word in args:
        plain = unquoted(word)
        if not sets and plain.startswith("--") and plain in _TR_LONG:
            options += {"--delete": "d", "--squeeze-repeats": "s"}.get(plain, "c")
        elif not sets and plain.startswith("-") and len(plain) > 1:
            if not set(plain[1:]) <= _TR_FLAGS:
                return False
            options += plain[1:]
        else:
            sets.append(word)
    if not 1 <= len(sets) <= 2 or (len(sets) == 2 and "d" in options and "s" not in options):
        return False
    if len(sets) == 1 or "d" in options:
        return True  # deleting and squeezing add no character
    if (literal := _literal_text(sets[1])) is None:
        return False
    inner = literal[literal.startswith("-"):len(literal) - (len(literal) > 1 and literal.endswith("-"))]
    return bool(_TR_SET2_TOKENS_RE.fullmatch(inner))


# jq's closed form (CLMF3): options that read no program or arguments from elsewhere, and a filter, one literal word,
# of fields, operators, numbers, plain string literals and a closed list of builtins. Off it: string escapes
# (`"\u0024"`), `@` formats, `$` variables and `$ENV`, `implode`, `ascii`, `env`, `input`, `-f`, `--arg` and the like.
# Fix round 2 (CLFMF2): `-C` and `-a` print escape sequences, so both are off; jq reads its options after the filter
# too, and an expansion anywhere may build one (`--help` prints backticks). CLFMF4: `fromjson` decodes any character
# from a quote, a backslash and plain text, and `tojson` makes the quote and the backslash, so both are off.
# `tostring` of an array makes them too (`[["a"]|tostring]|tostring` is `["[\"a\"]"]`), but no builtin left on the
# list decodes an escape.
_JQ_FLAGS = frozenset("rcesnjMSR")
_JQ_LONG = frozenset({"--raw-output", "--compact-output", "--exit-status", "--slurp", "--null-input",
                      "--join-output", "--monochrome-output", "--sort-keys", "--raw-input", "--tab"})
_JQ_TOKEN_RE = re.compile(
    r"\s+|\.\.|\.[A-Za-z_]\w*|\.|\[|\]|\(|\)|\|=?|,|==|!=|<=|>=|<|>|\+|-|\*|/|%|//|\?|\d+(?:\.\d+)?"
    r'|"[A-Za-z0-9 _.,:/+=-]*"|[A-Za-z_]\w*|;|:|\{|\}')
_JQ_BUILTINS = frozenset({
    "length", "utf8bytelength", "keys", "keys_unsorted", "values", "select", "map", "map_values", "add", "any", "all",
    "first", "last", "nth", "min", "max", "min_by", "max_by", "sort", "sort_by", "unique", "unique_by", "group_by",
    "flatten", "reverse", "type", "has", "in", "not", "empty", "floor", "ceil", "round", "sqrt", "abs", "tonumber",
    "test", "contains", "inside", "startswith", "endswith", "ltrimstr", "rtrimstr", "split", "join", "if", "then",
    "elif", "else", "end", "and", "or", "true", "false", "null", "range", "limit", "to_entries", "from_entries",
    "with_entries", "del", "recurse", "ascii_downcase", "ascii_upcase", "arrays", "objects", "numbers",
    "strings", "booleans", "nulls", "iterables", "scalars", "isnan", "infinite", "nan", "paths", "leaf_paths",
    "indices", "index", "rindex", "count", "tostring", "todate", "fromdate", "now",
    "splits", "getpath", "transpose", "until", "while", "repeat", "reduce", "foreach", "as", "try", "catch",
    "error", "halt", "debug", "input_line_number"})


def _jq_closed(args: list[str]) -> bool:
    filters = []
    for word in args:
        plain = unquoted(word)
        if plain == "--":
            return False
        if not plain.startswith("-") or plain == "-":
            filters.append(word)
        elif plain.startswith("--"):
            if plain not in _JQ_LONG:
                return False
        elif not set(plain[1:]) <= _JQ_FLAGS:
            return False
    if not filters or (program := _literal_text(filters[0])) is None:
        return False
    pos = 0
    while pos < len(program):
        if not (token := _JQ_TOKEN_RE.match(program, pos)):
            return False
        word = token.group()
        if (word[0].isalpha() or word[0] == "_") and word not in _JQ_BUILTINS:
            return False
        pos = token.end()
    return all(_literal_prints_no_code(word) for word in filters[1:])


def arithmetic_fetch(text: str) -> int | None:
    """Where in *text* a fetch's command substitution starts whose output bash evaluates as arithmetic, or None. Every
    such fetch counts, one that can print only numbers too (the fallback of group (d), item 107): a status check
    compares a string instead. Quoting hides none: the evaluator gets a word without its quotes and runs a ``$(…)``
    in a subscript of it (``let 'a[$(curl …)]=1'``), so a span whose unquoted text spells a fetch counts too, and then
    the span's start is the result."""
    if not _MAY_EVALUATE_RE.search(text) or not (_FETCH_OPEN_RE.search(text) or _FETCH_OPEN_RE.search(unquoted(text))):
        return None
    spans = _spans(text)
    for fetch, _end in _fetch_starts(text, 0, len(text)):
        if any(opened <= fetch < closed for opened, closed in spans):
            return fetch
    return next((opened for opened, closed in spans if _FETCH_OPEN_RE.search(unquoted(text[opened:closed]))), None)


_PARENTHESES_RE = re.compile(r"\(\(|[()]")
_OPERATOR_AHEAD_RE = re.compile(r"[ \t\n]*-(?:eq|ne|lt|le|gt|ge)(?![\w-])")


def word_in_arithmetic(text: str, start: int, end: int) -> bool:
    """Whether the command word ``text[start:end]`` stands in arithmetic by what is around it: inside ``(( … ))``,
    ``$(( … ))`` or ``$[ … ]``, or beside ``-eq`` and the like in ``[[ … ]]``. A fetch there may read as a command word
    (``(( $(curl …) > 0 ))``) and is then found before :func:`arithmetic_fetch` runs. This picks only the block's
    reason, never a verdict, so it reads the text before the word once and looks for no spans."""
    parentheses = []  # True for one of a ``((``
    for match in _PARENTHESES_RE.finditer(text, 0, start):
        if match.group() != ")":
            parentheses += (True, True) if match.group() == "((" else (False,)
        elif parentheses:
            parentheses.pop()
    if any(parentheses) or text.rfind("$[", 0, start) > text.rfind("]", 0, start):
        return True
    if text.rfind("[[", 0, start) <= text.rfind("]]", 0, start):
        return False
    return bool(_OPERATOR_AHEAD_RE.match(text, end)) or text[:start].rstrip()[-3:] in _ARITHMETIC_OPERATORS


def marks_in_code(code: str, marks: list[int]) -> bool:
    """Whether a mark (where a carrier's code holds a fetch's expanded output) stands in an arithmetic context or in
    the value of an assignment at a command position of *code*: the carrier parses the fetched text there as code."""
    if not marks or ("=" not in code and not _MAY_EVALUATE_RE.search(code)):
        return False
    return any(opened <= mark < closed for mark in marks for opened, closed in _code_spans(code))


def _spans(text: str) -> list[tuple[int, int]]:
    """:func:`arithmetic_spans` once per text and detection call: the fetch reading and the closed list read the same
    spans. Inside a budget, the budget's memo, not a cache across calls: a later call must spend its own budget on
    them. Outside one (the remote-exec floor runs unbudgeted), a cache that no budgeted call reads."""
    return memo(arithmetic_spans, text) if active() is not None else _unbudgeted_spans(text)


@functools.lru_cache(maxsize=64)
def _unbudgeted_spans(text: str) -> tuple:
    return tuple(arithmetic_spans(text))


@functools.lru_cache(maxsize=64)
def _code_spans(code: str) -> tuple:
    """:func:`marks_in_code`'s spans, once per text: the detection variants of one command carry the same code."""
    return tuple(arithmetic_spans(code) + _assignment_values(code))


def _fetch_starts(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """``(start, end)`` of the fetch substitutions in ``text[start:end]`` the shell runs (none in single quotes),
    nested too, each body read to bash's end (:func:`_bash_steps`)."""
    found = []
    for kind, i, j, _quote in _bash_steps(text, start, end, comments=True):
        if kind == "subst":
            if _FETCH_OPEN_RE.match(text, i):
                found.append((i, j))
            found += _fetch_starts(text, i + (1 if text[i] == "`" else 2), j - 1)
    return found


# A `-w` format of numeric variables only (curl 8.24 `man curl`), which writes no file (`%output{FILE}` writes one).
_NUMERIC_WRITE_OUT_RE = re.compile(
    r"(?:%\{(?:http_code|response_code|http_connect|http_version|num_\w+|size_\w+|speed_\w+|time_\w+|exitcode"
    r"|ssl_verify_result|proxy_ssl_verify_result|proxy_used|local_port|remote_port|urlnum|conn_id|xfer_id"
    r"|tls_earlydata)\}|[0-9 .\t]|\\?[ntr])+")  # a detection variant drops the backslash of `\n`
# curl's options this reading knows; any other one (`-D -`, `--trace -`, `--stderr`, `-K`, `--next`, `-O` …) counts
# as a write. Short options that take a value (`curl --help all`), then the no-value ones.
_CURL_SHORT_VALUE = frozenset("EKCbcdDFPHmoxUQreXYytzTuAw") - frozenset("KD")
_CURL_SHORT_FLAG = frozenset("sSfLkIiv46gqN#")
_CURL_LONG_VALUE = frozenset({
    "--output", "--write-out", "--max-time", "--connect-timeout", "--retry", "--retry-delay", "--retry-max-time",
    "--header", "--user-agent", "--user", "--request", "--data", "--data-raw", "--data-binary", "--data-urlencode",
    "--referer", "--cookie", "--cookie-jar", "--proxy", "--cacert", "--cert", "--key", "--resolve", "--interface",
    "--limit-rate", "--max-redirs", "--url", "--form", "--unix-socket", "--oauth2-bearer", "--range", "--connect-to",
    "--noproxy", "--speed-limit", "--speed-time"})
_CURL_LONG_FLAG = frozenset({
    "--silent", "--show-error", "--fail", "--fail-with-body", "--location", "--insecure", "--head", "--include",
    "--compressed", "--globoff", "--http1.1", "--http2", "--ipv4", "--ipv6", "--no-progress-meter", "--verbose",
    "--get", "--retry-connrefused", "--retry-all-errors"})
_SHORT_TO_LONG = {"o": "--output", "w": "--write-out"}
def _split(segment: str) -> list[str] | None:
    try:
        return shlex.split(segment)
    except ValueError:
        return None


# A fetch that writes no file (fix round 3, FD2MF2-4): curl's and wget's options this reading knows. Of curl's value
# options all but the cookie jar write nothing local; `-o` and `-w` are read by their values.
_FETCH_PROGRAMS = frozenset({"curl", "wget", "/usr/bin/curl", "/usr/bin/wget", "/bin/curl", "/bin/wget"})
_CURL_QUIET_VALUES = (_CURL_LONG_VALUE - {"--cookie-jar"}) | {"-" + letter for letter in _CURL_SHORT_VALUE - set("cow")}
# A detection variant breaks the line after `>&`.
_STAGE_REDIRECTION_RE = re.compile(
    r"(?<![\w<>&])(?:[12]?>&[ \t\n]*[12]|(?:[12]?>|&>)[ \t\n]*/dev/null)(?![\w./-])")
_WGET_SHORT_VALUE = frozenset("OTtU")
_WGET_SHORT_FLAG = frozenset("qSvc")
_WGET_LONG_VALUE = frozenset({"--output-document", "--timeout", "--tries", "--user-agent", "--header"})
_WGET_LONG_FLAG = frozenset({"--quiet", "--no-verbose", "--server-response", "--spider", "--no-check-certificate",
                             "--no-cache", "--continue"})


def fetch_writes_no_file(body: str) -> bool:
    """Whether the fetch command *body* (one simple command) provably writes no file and prints nowhere but its
    stdout and stderr: no expansion at all (a `$` may build an option or a ``/proc/…/fd/1`` path, FD2MF2), no
    redirection but ``2>&1``, ``1>&2`` and ``/dev/null`` targets, and ``curl`` or ``wget`` with only the options
    this reading knows, in forms that write nothing: curl's ``-o`` / ``--output`` only ``-`` or ``/dev/null``, a
    ``-w`` of numeric variables only (``%output{FILE}`` writes FILE), no ``--url @FILE``; wget only with ``-O -``,
    ``-O /dev/null`` or ``--spider`` (else it saves the document). Any other option (``-O``, ``-c``, ``-D``,
    ``--stderr``, ``--trace``, ``-K``, wget's ``-o``, ``-P``, ``-N`` …) counts as a write (fix round 3, FD2MF2-4)."""
    # The pattern pass lowercases a word unless it starts with a dash: a quoted `"-O"` would read as `-o`.
    if any(marker in body for marker in ("$", "`", "'-", '"-')):
        return False
    rest = _STAGE_REDIRECTION_RE.sub(" ", body)
    if any(char in _mask_simple_quotes(rest) for char in "<>;&|()"):
        return False
    words = _split(rest)
    if not words or words[0] not in _FETCH_PROGRAMS:
        return False
    if words[0].endswith("wget"):
        return _wget_writes_nothing(words[1:])
    values = _curl_values(words[1:])
    return values is not None and set(values) <= _CURL_QUIET_VALUES and all(
        out in ("-", "/dev/null") for out in values.get("--output", [])) and all(
        _NUMERIC_WRITE_OUT_RE.fullmatch(fmt) for fmt in values.get("--write-out", [])) and not any(
        url.startswith("@") for url in values.get("--url", []))


def _curl_values(args: list[str]) -> dict[str, list[str]] | None:
    """curl's value options among *args* (its words after the name), by long name (``-o`` as ``--output``, any
    other short one as ``-X``), with each operand under ``--url``; None for an option this reading does not know."""
    values: dict[str, list[str]] = {"--url": []}
    k = 0
    while k < len(args):
        word = args[k]
        if word.startswith("--"):
            name, eq, value = word.partition("=")
            if name in _CURL_LONG_VALUE:
                if not eq:
                    if k + 1 >= len(args):
                        return None
                    k, value = k + 1, args[k + 1]
                values.setdefault(name, []).append(value)
            elif name not in _CURL_LONG_FLAG or eq:
                return None
        elif word.startswith("-") and len(word) > 1:
            for n, letter in enumerate(word[1:], 2):
                if letter in _CURL_SHORT_VALUE:
                    value = word[n:]
                    if not value:
                        if k + 1 >= len(args):
                            return None
                        k, value = k + 1, args[k + 1]
                    values.setdefault(_SHORT_TO_LONG.get(letter, "-" + letter), []).append(value)
                    break
                if letter not in _CURL_SHORT_FLAG:
                    return None
        else:
            values["--url"].append(word)
        k += 1
    return values


def _wget_writes_nothing(args: list[str]) -> bool:
    documents, spider, k = [], False, 0
    while k < len(args):
        word = args[k]
        if word.startswith("--"):
            name, eq, value = word.partition("=")
            if name in _WGET_LONG_VALUE:
                if not eq:
                    if k + 1 >= len(args):
                        return False
                    k, value = k + 1, args[k + 1]
                documents += [value] if name == "--output-document" else []
            elif name in _WGET_LONG_FLAG and not eq:
                spider = spider or name == "--spider"
            else:
                return False
        elif word.startswith("-") and len(word) > 1 and word != "-nv":
            for n, letter in enumerate(word[1:], 2):
                if letter in _WGET_SHORT_VALUE:
                    value = word[n:]
                    if not value:
                        if k + 1 >= len(args):
                            return False
                        k, value = k + 1, args[k + 1]
                    documents += [value] if letter == "O" else []
                    break
                if letter not in _WGET_SHORT_FLAG:
                    return False
        k += 1
    return all(document in ("-", "/dev/null") for document in documents) and (spider or bool(documents))


def _span(text: str, start: int, opener: str, closer: str) -> tuple[int, int]:
    """The span from *start* to the *closer* that balances the *opener* before it; one that no closer balances counts
    from the start of the text (fail closed, fix round 1, CLL4): bash cannot parse the command, and where a scan of it
    once ran out of budget, read in one pass it would otherwise read nothing before the opener."""
    close = _closing(text, start, opener, closer)
    return (0 if close >= len(text) else start, close)


def _closing(text: str, start: int, opener: str, closer: str) -> int:
    """The offset of the *closer* that balances an *opener* just before *start*, or the end of *text*. A parenthesis
    closes where bash closes it (:func:`substitution_end`'s reading: a ``$((…))`` inside counts whole), and where that
    reading cannot tell, the shared scanner's, with each ``$(`` in it read to bash's end (:func:`_bash_steps`)."""
    if opener == "(" and (end := _paren_end(text, start)) is not None:
        return end - 1
    ends, key = _ends(text), "scan" + opener  # the shared scanner's ends, apart from _bash_end's
    if (key, start) in ends:
        return ends[(key, start)]
    opened = [start]
    for kind, i, _j, quote in _bash_steps(text, start, comments=True):
        if kind != "char" or quote is not None or text[i] not in (opener, closer):
            continue
        if text[i] == opener:
            opened.append(i + 1)
            continue
        ends[(key, opened.pop())] = i
        if not opened:
            return i
    ends.update(((key, at), len(text)) for at in opened)
    return len(text)


def arithmetic_spans(text: str) -> list[tuple[int, int]]:
    """``(open, close)`` of each stretch of *text* bash evaluates as arithmetic."""
    from approval.detection.patterns import _iter_shell_command_starts

    words_at = {start: _words(text, start) for start in sorted(_iter_shell_command_starts(text))}
    integer, declared, options_at = set(), {}, {}
    for start, words in words_at.items():  # attributes first: a later declaration still counts (fail closed)
        if words and words[0][2] in _DECLARATIONS:
            plain = [unquoted(word) if words[0][2] in _EVALUATING_DECLARATIONS else word for _, _, word in words[1:]]
            # `-i` gives the attribute; `+i` takes it away (`declare +i n=$(…)` assigns text).
            options = options_at[start] = "".join(word[1:] for word in plain if word.startswith("-"))
            names = declared[start] = {_ASSIGNMENT_RE.match(word).group(1) for word in plain
                                       if _ASSIGNMENT_RE.match(word)}
            integer |= names if "i" in options else set()
    assoc = _associative(text, words_at, declared, options_at)
    spans = _expansion_spans(text, 0, len(text), assoc)
    for start, words in words_at.items():
        if text.startswith("((", start):
            spans.append(_span(text, start + 2, "(", ")"))
            continue
        if not words:
            continue
        head = words[0][2]
        if head == "for" and text.startswith("((", _skip_blanks(text, words[0][1])):
            opened = _skip_blanks(text, words[0][1]) + 2
            spans.append(_span(text, opened, "(", ")"))
        elif head == "[[":
            for k, (_, word_end, word) in enumerate(words):
                if word in _ARITHMETIC_OPERATORS:
                    spans += [words[n][:2] for n in (k - 1, k + 1) if 0 < n < len(words)]
                elif word_end == len(text) and "$(" in word:  # a body whose end no reading tells: fail closed
                    spans.append(words[k][:2])
        elif head == "let":
            spans += [word[:2] for word in words[1:]]
        elif head in _EVALUATING_DECLARATIONS:
            for word_start, word_end, word in words[1:]:
                if _declared_word_evaluates(unquoted(word), "i" in options_at[start], integer,
                                            functools.partial(assoc.holds, pos=word_start)):
                    spans.append((word_start, word_end))
        else:
            for word_start, word_end, word in words[1:] if head in _DECLARATIONS else words:
                if (assignment := _assignment(text, word_start, word_end)) is None:
                    if head not in _DECLARATIONS:
                        break  # the command's name: its arguments are no assignments
                    continue
                name, subscript, value = assignment
                if subscript is not None and not assoc.holds(name, word_start):
                    spans.append(subscript)
                if name in integer and not text.startswith("(", word_end):  # a list is group (c)'s reading
                    spans.append((value, word_end))
    return spans + _untold_rest(text, _MAY_EVALUATE_RE)


def _untold_rest(text: str, opener: re.Pattern) -> list[tuple[int, int]]:
    """After a ``$(`` whose end the shared scanner may not read where bash ends it (:func:`untold_substitution`), the
    command starts and quotes of every walker may be wrong (CYMF2): the first *opener* after its ``(``, quotes ignored,
    starts a span that runs to the end of *text* (fail closed); none without one. Inside a detection call, only when
    a command it reads as written has such a ``$(`` (:func:`written_untold`): a variant that dropped a ``\\"``'s
    backslash reads a ``$(`` as unclosed that bash closes. A heredoc body no line ends is data to the end of the text
    in bash: the span starts at an untold ``$(`` before it, if any (one it leaves open is). Round 3d, RT2MF4: only for
    a body on :func:`parser_budget.unterminated_body`'s closed list; after any other, also the span as read before
    round 3d (no heredoc suspects)."""
    if (written := written_commands()) and not any(written_untold(command) for command in written):
        return []
    if (untold := untold_substitution(text)) is not None and (body := unterminated_body(text)) and untold == body[0]:
        cut = untold_substitution(text[:untold - 1])  # without the line break that starts the body
        untold = cut if body[1] else min((u for u in (cut, untold_substitution(text, suspects=False)) if u is not None),
                                         default=None)
    if untold is None or (match := opener.search(text, untold + 2)) is None:
        return []
    return [(match.start(), len(text))]


@functools.lru_cache(maxsize=32)
def written_untold(command: str) -> bool:
    """:func:`untold_in_scripts` on *command* as written, in each of its ``$'…'`` readings (round 3d, RT2MF1:
    :func:`ansi_c.ansi_c_readings`), up to a heredoc body no line ends when :func:`parser_budget.unterminated_body`
    places it (RT2MF4): bash reads that body as data to the end of the text (a ``$(`` it leaves open is still
    untold). After any other such body, also the whole text as read before round 3d (no heredoc suspects)."""
    for text in ansi_c_readings(command):
        body = unterminated_body(text)
        if untold_in_scripts(text if body is None else text[:body[0] - 1]) or (
                body is not None and not body[1] and untold_in_scripts(text, suspects=False)):
            return True
    return False


def _assignment(text: str, start: int, end: int):
    """``(name, subscript span or None, value start)`` when ``text[start:end]`` is ``NAME[sub]=…`` / ``NAME+=…``."""
    match = _ASSIGNMENT_RE.match(text, start, end)
    if not match:
        return None
    subscript, pos = None, match.end()
    if match.group(2):
        close = _closing(text, pos, "[", "]")
        subscript, pos = (pos, close), close + 1
    if text.startswith("+=", pos, end):
        pos += 1
    return (match.group(1), subscript, pos + 1) if text.startswith("=", pos, end) else None


def _declared_word_evaluates(plain: str, integer_option: bool, integer: set, is_assoc) -> bool:
    """Whether bash evaluates the argument word of ``declare``, ``local`` or ``typeset`` whose text without quotes is
    *plain* as arithmetic, by a closed list: an option, a bare ``NAME``, and ``NAME=VALUE`` / ``NAME+=VALUE`` of a
    name with no integer attribute are not; nor is ``NAME[…]`` of an associative array (*is_assoc* of the name, at
    the word) without one. Any other word is, whole: a subscript, an integer's value, or a word an expansion builds
    (``declare "$x"`` assigns what ``x`` holds)."""
    if plain.startswith(("-", "+")) or _NAME_RE.fullmatch(plain):
        return False
    name = _ASSIGNMENT_RE.match(plain)
    is_integer = integer_option or bool(name and name.group(1) in integer)
    if _NAME_VALUE_RE.match(plain):
        return is_integer
    return not (name and name.group(2) and is_assoc(name.group(1)) and not is_integer)


class _Associative:
    """Where a name reads as an associative array (fix round 1, CLMF4): only where bash makes it one at the point of
    use. ``globals``: ``(name, start)`` of a ``declare -A`` / ``typeset -A`` at the top level of the script, run
    unconditionally; ``locals``: ``(name, start, body)`` of one at the top level of a function body (``body`` a
    ``[open, close]`` list), which counts inside that body only. A global one does not count inside a function body
    when any function declares the name (bash's scoping is dynamic: a caller's ``local m`` hides it)."""

    def __init__(self, globals_=(), locals_=(), bodies=(), shadowed=frozenset()):
        self.globals, self.locals, self.bodies, self.shadowed = list(globals_), list(locals_), list(bodies), shadowed

    def holds(self, name: str, pos: int) -> bool:
        if not self.globals and not self.locals:
            return False
        inside = [body for body in self.bodies if body[0] < pos < body[1]]
        innermost = min(inside, key=lambda body: body[1] - body[0]) if inside else None
        if any(n == name and start < pos for n, start in self.globals) and (
                innermost is None or name not in self.shadowed):
            return True
        return any(n == name and start < pos and body is innermost for n, start, body in self.locals)


_NO_ASSOCIATIVE = _Associative()
# A command that could take the attribute away where this reading does not see it, or read a script it does not.
_UNSEEN_COMMANDS = frozenset({"case", "eval", "source", ".", "builtin", "command", "exec", "coproc", "time"})
_OPENERS, _CLOSERS = frozenset({"if", "while", "until", "for", "select"}), frozenset({"fi", "done"})
# A function's name and `()` before its body's `{` (a detection variant may break the line inside the parentheses).
_FUNCTION_HEAD_RE = re.compile(
    r"(?:^|[\s;&|(){}])(?:(?:function[ \t]+)?[\w.:-]+[ \t]*\([ \t\n]*\)|function[ \t]+[\w.:-]+)[ \t\n]*\Z")
_PREFIX_ASSIGNMENT_RE = re.compile(r"[A-Za-z_]\w*(?:\[[^\]]*\])?\+?=")


def _head(text: str, words: list) -> str:
    """The command name of a simple command's *words*, after its assignment words, without quotes."""
    return next((unquoted(word) for _, _, word in _line_words(text, words)
                 if not _PREFIX_ASSIGNMENT_RE.match(word)), "")


def _associative(text: str, words_at: dict, declared: dict, options_at: dict) -> _Associative:
    """The ``declare -A`` names of *text* and where each holds (:class:`_Associative`), read from the structure around
    each declaration: none when the text holds a heredoc, a ``case``, ``eval`` or another command of
    :data:`_UNSEEN_COMMANDS`, or a command name an expansion builds. A declaration counts when it is not inside a
    group, a subshell, a substitution, a loop or an ``if``, does not follow ``&&``, ``||``, ``|`` or ``&``, is not
    piped or sent to the background, and no ``unset`` runs but at the top level before it."""
    candidates = [start for start, names in declared.items() if "A" in options_at[start] and names]
    if not candidates or re.search(r"<(?:\\\n)*<", text):  # `<\⏎<` too (round 3d, RT3MF3)
        return _NO_ASSOCIATIVE
    heads = {start: _head(text, words) for start, words in words_at.items() if words}
    if any(head in _UNSEEN_COMMANDS or "$" in head or "`" in head for head in heads.values()):
        return _NO_ASSOCIATIVE
    if (frames_at := _frames(text, heads)) is None:
        return _NO_ASSOCIATIVE
    unsets = [start for start, head in heads.items() if head == "unset"]
    bodies = {id(frame): frame[1] for frames in frames_at.values() for frame in frames if frame[0] == "function"}
    shadowed = {name for start, names in declared.items() if heads[start] in _EVALUATING_DECLARATIONS
                and "g" not in options_at[start] and any(f[0] == "function" for f in frames_at[start])
                for name in names}
    globals_, locals_ = [], []
    for start in candidates:
        frames, head, words = frames_at[start], heads[start], _line_words(text, words_at[start])
        plain = [unquoted(word) for _, _, word in words[1:]]
        options = "".join(word[1:] for word in plain if word.startswith("-"))
        names = {_ASSIGNMENT_RE.match(word).group(1) for word in plain if _ASSIGNMENT_RE.match(word)}
        if "A" not in options or set(options) & set("pfFg") - ({"g"} if not frames else set()):
            continue
        if not _runs_alone(text, words) or any(char in word for _, _, word in words[1:] for char in "$`"):
            continue
        if any(not (u < start and not frames_at[u]) for u in unsets):
            continue
        names = {name for name in names if _first_lowercase_mention(text, name, start)}
        if not frames and head in ("declare", "typeset"):
            globals_ += [(name, start) for name in names]
        elif frames and frames[-1][0] == "function" and head in _EVALUATING_DECLARATIONS:
            locals_ += [(name, start, frames[-1][1]) for name in names]
    return _Associative(globals_, locals_, bodies.values(), shadowed) if globals_ or locals_ else _NO_ASSOCIATIVE


def _first_lowercase_mention(text: str, name: str, start: int) -> bool:
    """Whether the declaration at *start* may make *name* associative (fix round 2, CLFMF5): bash refuses to convert
    an indexed array (``m=(1)``, ``m[0]=1``, ``declare -a m``, ``read -a m``, ``mapfile m``) and keeps its own
    arrays indexed (``PIPESTATUS``, ``BASH_ARGV``), so the declaration counts only as the first mention of the name
    anywhere in the text, in any form, and only for a name holding a lowercase letter."""
    return any(char.islower() for char in name) and not re.search(
        rf"(?<!\w){re.escape(name)}(?!\w)", text[:start])


def _line_words(text: str, words: list) -> list:
    """*words* up to the first line break between two of them: the shared word reader steps over line breaks, and
    the next line is a command of its own."""
    for k in range(1, len(words)):
        if "\n" in text[words[k - 1][1]:words[k][0]]:
            return words[:k]
    return words


def _frames(text: str, heads: dict) -> dict | None:
    """The structure each command start of *heads* stands in: a list of frames, outermost first, each
    ``(kind, [open, close])`` with kind ``(``, ``{``, ``function`` (a function body's brace), ``keyword`` (``if`` …
    ``fi``, a loop … ``done``) or ``$`` (a substitution's body). None when the text does not balance, or when the
    shared scanner ends a ``$(`` elsewhere than bash's reading (CXMF1: a declaration inside the body would read as
    outside it)."""
    events = []  # (pos, order, action, kind): order 0 closes before a start is read, 2 opens after
    for kind, i, j, quote in _scan_shell(text, 0, subst="uq", comments=True):
        if kind == "subst" and text.startswith("$(", i) and substitution_end(text, i) != j:
            return None
        if kind == "subst":
            events += [(i, 2, "open", "$"), (j if j is not None else len(text), 0, "close", "$")]
        elif kind == "char" and quote is None and text[i] in "()":
            events.append((i, 2 if text[i] == "(" else 0, "open" if text[i] == "(" else "close", "("))
        elif kind == "char" and quote is None and text[i] == "{" and (i == 0 or text[i - 1].isspace() or
                                                                      text[i - 1] in "(;&|)"):
            events.append((i, 2, "open", "function" if _FUNCTION_HEAD_RE.search(text[max(0, i - 256):i]) else "{"))
    for start, head in heads.items():
        if head == "}":
            events.append((start, 0, "close", "{"))
        elif head in _OPENERS or head in _CLOSERS:
            events.append((start, 2 if head in _OPENERS else 0, "open" if head in _OPENERS else "close", "keyword"))
    events += [(start, 1, "start", None) for start in heads]
    stack, frames_at = [], {}
    for pos, _order, action, kind in sorted(events, key=lambda event: event[:2]):
        if action == "start":
            frames_at[pos] = list(stack)
        elif action == "open":
            stack.append((kind, [pos, len(text)]))
        elif not stack or (kind == "{") != (stack[-1][0] in ("{", "function")) or (
                kind != "{" and stack[-1][0] != kind):
            return None
        else:
            stack.pop()[1][1] = pos
    return frames_at


def _runs_alone(text: str, words: list) -> bool:
    """Whether the simple command of *words* runs whenever the list it stands in runs: no ``&&``, ``||``, ``|`` or
    ``&`` before it (line breaks a detection variant writes are stepped over), and no pipe or ``&`` after it."""
    before = text[:words[0][0]].rstrip(" \t\n")
    if before.endswith(("&", "|")):
        return False
    from approval.detection.patterns import _SHELL_REDIRECTION_RE, _read_shell_word

    pos = words[-1][1]
    while (pos := _skip_blanks(text, pos)) < len(text):
        if not (redirect := _SHELL_REDIRECTION_RE.match(text, pos)):
            break
        pos = _read_shell_word(text, redirect.end())[1]
    after = text[pos:pos + 2]
    return not (after[:1] in ("|", "&") and after not in ("||", "&&"))


def _expansion_spans(text: str, start: int, end: int, assoc: _Associative) -> list[tuple[int, int]]:
    """``$(( … ))``, ``$[ … ]`` and the subscript of ``${NAME[…]}`` (NAME not associative) in ``text[start:end]``,
    outside single quotes, each ``$(`` body read to bash's end (:func:`_bash_steps`)."""
    spans, single = [], []
    for kind, i, j, quote in _bash_steps(text, start, end, comments=True):
        if kind == "subst":
            body = i + (1 if text[i] == "`" else 2)
            # `$((`: its end where bash ends it (the shared scanner stops at its first `)`). A `$((` bash reads as a
            # command substitution counts whole, wherever it stands (fail closed): the closed list reads its body.
            if text.startswith("$((", i) and (close := _paren_end(text, i + 2)) is not None:
                spans.append((i + 3, close - 2) if _arithmetic_content(text, i, close) else (i, close))
            elif text.startswith("$((", i):
                spans.append((i + 3, j - 1))
            spans += _expansion_spans(text, body, j - 1, assoc)
        elif quote == "'":
            single.append(i)
        elif kind == "char" and text.startswith("$[", i):
            spans.append(_span(text, i + 2, "[", "]"))
    single_set = set(single)
    for match in _SUBSCRIPT_REF_RE.finditer(text, start, end):
        if match.start() not in single_set and not assoc.holds(match.group(1), match.start()) and \
                text[match.end():match.end() + 2] not in ("@]", "*]"):
            spans.append(_span(text, match.end(), "[", "]"))
    return spans


def _assignment_values(code: str) -> list[tuple[int, int]]:
    """The value part of each assignment word at a command position of *code* (after declarations too)."""
    from approval.detection.patterns import _iter_shell_command_starts

    values = []
    for start in _iter_shell_command_starts(code):
        words = _words(code, start)
        declaration = bool(words) and words[0][2] in _DECLARATIONS
        for word_start, word_end, _ in words[1:] if declaration else words:
            if (assignment := _assignment(code, word_start, word_end)) is None:
                if not declaration:
                    break
                continue
            values.append((assignment[2], word_end))
    return values + _untold_rest(code, _ASSIGNMENT_VALUE_RE)


def _skip_blanks(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t":
        pos += 1
    return pos


def _word_end(text: str, word_start: int, word_end: int) -> int:
    """The end of the word the shared scanner read as ``text[word_start:word_end]`` when each ``$(`` in it ends where
    bash ends it (:func:`substitution_end`): ``$( (true); x )`` and ``$((x) | y)`` are one word. A ``$(`` whose end
    this reading cannot tell runs the word to the end of *text* (fail closed). The word is read by
    :func:`_bash_steps`, each ``$(`` and backtick in double quotes one step too, so that after it the word goes on in
    double quotes (CXMF1: the shared reader reads ``x="$( (pwd); echo '"' )" y[…]=1`` as one word, whose second half
    is quoted); a ``${…}`` holds no break."""
    if text.find("$(", word_start, word_end) < 0:
        return word_end
    braces = 0
    for kind, i, _j, quote in _bash_steps(text, word_start):
        if text.startswith("$(", i) and substitution_end(text, i) is None:
            return len(text)
        if kind != "char" or quote == "'":
            continue
        if text.startswith("${", i):
            braces += 1
        elif text[i] == "}" and braces:
            braces -= 1
        elif not braces and quote is None and (text[i].isspace() or text[i] in ";&|<>()"):
            return i
    return len(text)


def _words(text: str, start: int) -> list[tuple[int, int, str]]:
    """``(start, end, raw)`` of each word of the simple command at *start*, up to its separator; ``[[``'s ``&&`` and
    ``||`` are stepped over."""
    from approval.detection.patterns import _read_shell_word

    words, pos, in_test = [], start, False
    while pos < len(text):
        word_start, word_end, word = _read_shell_word(text, pos)
        if (bash_end := _word_end(text, word_start, word_end)) != word_end:
            word_end, word = bash_end, text[word_start:bash_end]
        if word_start == word_end:
            if in_test and text.startswith(("&&", "||"), word_start):
                pos = word_start + 2
                continue
            if in_test and text[word_start:word_start + 1] in "()<>":
                pos = word_start + 1
                continue
            break
        words.append((word_start, word_end, word))
        in_test = in_test or (len(words) == 1 and word == "[[")
        if in_test and word == "]]":
            break
        pos = word_end
    return words
