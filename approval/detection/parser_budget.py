"""Work bounds for :mod:`approval.detection.patterns`'s shell scanners, and the budgeted lexer itself.

Two limits:

- the real ``$(`` nesting of the command as its author quoted it (``substitution_depth``), a
  hardline ``command parser limit exceeded`` refusal, and
- the steps the shell scanners take during one detection call (``parser_budget``), which ends the
  scan unfinished; the approval gates then ask for a one-shot approval (``record_scan``). Normalization
  strips escapes (``\\$\\(`` becomes ``$(``, ``\\"`` a bare quote), so the text the scanners walk
  can nest, or fail to close, far deeper than the shell ever would. Counting that nesting
  syntactically either hardline-blocks ordinary scripts (one ``\\"`` per line stacked a level) or
  misses spellings that stall; charging the scanners' actual work bounds the stall itself.

``_scan_shell`` (the one quote/escape state machine behind every scanner) and its substitution-end
finders live here because they are where that work is charged.
"""

from __future__ import annotations
from typing import Any

import contextlib
import contextvars
import functools
import hashlib
import re
from typing import Any
import threading

from approval.detection.ansi_c import _is_shell_comment_start

# Scanner steps allowed per detection call: one per character lexed, or handed to shlex by a word
# pass; ~3.5M steps run per second. A fixed ~1 s plus a linear allowance per command char: ordinary
# scripts cost under ~10 steps per char (a 90 KB loop script: ~0.8M), and even quote shapes whose
# normalized text never closes a `$(` (one `\"` per line) stay inside it for ~300 lines. Only the
# super-linear rescans the #7485 stalls need (thousands of steps per char) run it out.
MAX_SCAN_UNITS, SCAN_UNITS_PER_CHAR = 4_000_000, 16

_active: contextvars.ContextVar[_Budget | None] = contextvars.ContextVar("approval_parser_budget", default=None)


class ParserBudgetExceeded(Exception):
    """One detection call spent more than its scanner budget."""


class _Budget:
    __slots__ = ("command", "memo", "partial", "remaining", "side")

    def __init__(self, limit: int) -> None:
        self.remaining, self.command = limit, None  # command: the detection call's command, as written
        # The allowance of the extra readings (:func:`side_scan`; None while they run), kept apart from the main
        # scan's, and whether they ran out of it.
        self.side: int | None = limit
        self.partial = False
        # (fn, *args) -> result of a pure scanner call: every command-start and word pass re-asks
        # for the same substitution ends and command words, and only a fresh call is real work.
        self.memo: dict[tuple, object] = {}

    def spend(self, units: int) -> None:
        self.remaining -= units
        if self.remaining < 0:
            raise ParserBudgetExceeded


@contextlib.contextmanager
def parser_budget(command: str):
    """Bound the scanner work of one detection call on *command*; a nested call shares the outer budget."""
    if _active.get() is not None:
        yield
        return
    budget = _Budget(MAX_SCAN_UNITS + SCAN_UNITS_PER_CHAR * len(command))
    budget.command = command
    token = _active.set(budget)
    try:
        yield
    finally:
        _active.reset(token)


def active() -> _Budget | None:
    return _active.get()


_written: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("approval_written_commands", default=())


def reads_as_written(detector):
    """Decorate ``detector(command, *args)``: while it runs, *command* is one of the call's commands as bash reads
    them (:func:`written_commands`), for the readers it calls outside a parser budget (a carried command too)."""
    def run(command: str, *args):
        token = _written.set((*_written.get(), command))
        try:
            return detector(command, *args)
        finally:
            _written.reset(token)
    return run


def written_commands() -> tuple[str, ...]:
    """The detection call's commands as written, not its normalized variants: its budget's, and each that
    :func:`reads_as_written` holds; empty outside both."""
    budget = _active.get()
    return ((budget.command,) if budget is not None and budget.command is not None else ()) + _written.get()


def side_scan(steps):
    """Run the generator *steps* on the detection call's side allowance, an equal budget of its own, so the
    extra readings it makes (hardening round 3) can never spend what the main scan needs for the checks it
    makes anyway. Once the allowance is spent, *steps* stops and the call's scan is marked partial: the
    hardline scan then counts as incomplete (:func:`partial_scan`), as for a spent main budget."""
    budget = _active.get()
    if budget is None or budget.side is None:  # outside a detection call, or inside a side scan already
        yield from steps
        return
    try:
        while True:
            main, budget.remaining, budget.side = budget.remaining, budget.side, None
            try:
                step = next(steps)
            except StopIteration:
                return
            except ParserBudgetExceeded:
                budget.partial = True
                return
            finally:
                budget.side, budget.remaining = budget.remaining, main
            yield step
    finally:
        steps.close()


@contextlib.contextmanager
def partial_scan():
    """Yield a list that holds True after the block when a :func:`side_scan` in it ran out of its allowance."""
    budget, seen = _active.get(), []
    if budget is None:
        yield seen
        return
    before, budget.partial = budget.partial, False
    try:
        yield seen
    finally:
        seen.append(budget.partial)
        budget.partial = before or budget.partial


def charge(units: int) -> None:
    """Spend *units* of the active budget (no-op outside one); raises once it is spent."""
    budget = _active.get()
    if budget is not None:
        budget.spend(units)


def memo(fn, *args):
    """``fn(*args)`` for a pure *fn*, memoized for the active detection call (a plain call outside
    one). A repeat costs one unit; the work of a fresh call is charged by the scanners it runs."""
    budget = _active.get()
    if budget is None:
        return fn(*args)
    key = (fn, *args)
    if key not in budget.memo:
        budget.memo[key] = fn(*args)
    budget.spend(1)
    return budget.memo[key]


# Whether the last hardline scan of a command finished, so the dangerous scan and the approval
# gate that follow it in the same guard pass need not repeat that (up to ~1.5 s) scan.
_scans: dict[bytes, bool] = {}
_scans_lock = threading.Lock()
_MAX_RECORDED_SCANS = 256


def _scan_key(command: str) -> bytes:
    return hashlib.sha256(command.encode("utf-8", "surrogatepass")).digest()


def record_scan(command: str, complete: bool) -> None:
    """Remember whether the hardline scan of *command* read all of it."""
    with _scans_lock:
        _scans.pop(_scan_key(command), None)
        _scans[_scan_key(command)] = complete
        while len(_scans) > _MAX_RECORDED_SCANS:
            del _scans[next(iter(_scans))]


def recorded_scan(command: str) -> bool | None:
    """What :func:`record_scan` last stored for *command*, or None."""
    with _scans_lock:
        return _scans.get(_scan_key(command))


# A carriage return is a word character to bash: `<<E\r` ends its body at the line `E\r` only (round 3d, RTMF8).
_HEREDOC_RE = re.compile(r"""<<(-?)[ \t]*((?:'[^'\n]*'|"[^"\n]*"|\\.|[^ \t\n;&|<>()'"\\])+)""")


def _quoted_heredoc_body_spans(
    command: str, newline: int, pending: list[tuple[str, bool, bool]]
) -> list[tuple[int, int]]:
    """Bodies of quoted-delimiter heredocs, even after earlier unquoted bodies.

    Heredoc bodies follow their redirections in order. Only quoted ones are skipped by the
    substitution-depth walk: unquoted bodies still expand command substitutions. In an unquoted
    body bash joins a backslash-newline before it compares a line with the delimiter, so `a\\`
    then `D` is the body line `aD`, not the end of a `<<D` body: matching physical lines would
    end that body early and skip the rest of it, expanding nesting included, as a quoted one.
    """
    spans: list[tuple[int, int]] = []
    for delimiter, strip_tabs, quoted in pending:
        body_start = newline + 1
        line = ""
        while newline < len(command):
            end = command.find("\n", newline + 1)
            end = len(command) if end < 0 else end
            line += command[newline + 1:end]
            newline = end
            if not quoted and end < len(command) and (len(line) - len(line.rstrip("\\"))) % 2:
                line = line[:-1]  # a continuation: the next physical line belongs to this one
                continue
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                break
            line = ""
        if quoted:
            spans.append((body_start, newline))
        if newline == len(command):
            break
    return spans


def substitution_depth(command: str) -> int:
    """Deepest ``$(`` nesting under shell quoting of the raw command: a quoted ``)`` or ``$(``
    is data, ``\\"`` inside double quotes is one literal quote, and double quotes nest per level.
    A single-quoted region is literal at its level but is also measured as its own script on top
    of the current depth (a ``-c`` payload runs it); its quote state never leaks out. A comment and
    the body of a quoted-delimiter heredoc (``<<'E'``, ``<<"E"``, ``<<\\E``) are data too; an
    unquoted-delimiter body expands ``$(`` and is counted."""
    frames: list[list[Any]] = [[None, 0, False]]  # per open `$(`: [quote state, unquoted `(` count, is `$((`]
    heredocs: list[tuple[str, bool, bool]] = []  # delimiter, strip-tabs flag, quoted flag
    skip_spans: list[tuple[int, int]] = []
    deepest, i, n = 0, 0, len(command)
    while i < n:
        if skip_spans and i == skip_spans[0][0]:
            i = skip_spans.pop(0)[1]
            continue
        char, frame = command[i], frames[-1]
        # A `#` glued to a `)` that closes `$(`/`$((` is inside the same word, so it is literal and
        # what follows runs. Not telling that `)` from a subshell or case `)` here only over-counts.
        if (char == "#" and frame[0] is None and command[i - 1:i] != ")"
                and _is_shell_comment_start(command, i)):
            i = command.find("\n", i)
            if i < 0:
                break
            continue
        if command.startswith("<<<", i):  # a here-string, not a heredoc
            i += 3
            continue
        # `$((1<<'E'))` is a shift. A misread elsewhere hides nesting only from this count; the scan
        # budget still bounds what the scanners then walk.
        if char == "<" and frame[0] is None and not frame[2] and (match := _HEREDOC_RE.match(command, i)):
            word = match[2]
            quoted = any(c in word for c in "'\"\\")
            delimiter = re.sub(r"\\(.)", r"\1", word).replace("'", "").replace('"', "")
            heredocs.append((delimiter, bool(match[1]), quoted))
            i = match.end()
            continue
        if char == "\n" and frame[0] is None and heredocs:
            # A quoted body stays inert even if an earlier heredoc delimiter was unquoted.
            skip_spans.extend(_quoted_heredoc_body_spans(command, i, heredocs))
            heredocs.clear()
        if char == "'" and frame[0] is None:
            end = command.find("'", i + 1)
            end = n if end < 0 else end
            deepest = max(deepest, len(frames) - 1 + substitution_depth(command[i + 1:end]))
            i = end
        elif char == "\\":
            i += 1
        elif char == "$" and command.startswith("(", i + 1):
            frames.append([None, 0, command.startswith("((", i + 1)])
            deepest = max(deepest, len(frames) - 1)
            i += 1
        elif frame[0] == '"':
            frame[0] = None if char == '"' else '"'
        elif char == '"':
            frame[0] = char
        elif char == "(":
            frame[1] += 1
        elif char == ")":
            if frame[1]:
                frame[1] -= 1
            elif len(frames) > 1:
                frames.pop()
        i += 1
    return deepest


def near_terminator(line: str, delimiter: str) -> bool:
    """Whether the heredoc body line *line* (leading tabs already taken off for ``<<-``) is not *delimiter* but
    reads as it once a carriage return, a trailing backslash or blanks are taken off, or starts with it and then a
    ``)``: inside a ``$(…)`` bash 5.3 ends the body at ``E)`` (with a warning) and the ``)`` closes the substitution.
    A reader that ends the body elsewhere than bash may read what follows in another quote state (round 3d, RTMF8)."""
    if not delimiter or line == delimiter:
        return False
    return line.strip(" \t\r\\") == delimiter or _paren_terminator(line, delimiter)


def _paren_terminator(line: str, delimiter: str) -> bool:
    """Whether *line* is *delimiter* and then a ``)``, blanks allowed: where bash 5.3 ends a body inside ``$(…)``."""
    rest = line.lstrip(" \t")
    return rest.startswith(delimiter) and rest[len(delimiter):].lstrip(" \t\r\\").startswith(")")


def heredoc_bodies(command: str) -> tuple[list[tuple[int, int, int, bool]], int | None]:
    """``(bodies, suspect)``: ``(start, terminator line start, end, quoted)`` of each heredoc body, inside ``$(…)`` too,
    as bash reads it (round 3d, RTMF6 and RTMF8): an opener outside quotes, comments and ``$((…))``; the body from the
    next unquoted line break; the terminator a line equal to the delimiter, only the line break taken off, a
    backslash-newline joined only for an unquoted delimiter, the delimiter after quote removal (:func:`_unquote_word`).
    *end* is the end of the terminator line. *suspect* is the start of the first body that no line ends (an
    unterminated body runs to the end of the text) or whose lines :func:`_read_heredoc_body` finds near its delimiter,
    else None: a reader may end such a body elsewhere than bash."""
    bodies: list[tuple[int, int, int, bool]] = []
    if "<<" not in command:
        return bodies, None
    frames: list[list[Any]] = [[None, 0, False]]  # per open `$(`: [quote state, unquoted `(` count, is `$((`]
    pending: list[tuple[str, bool, bool]] = []
    suspect, i, n = None, 0, len(command)
    charge(n)
    while i < n:
        char, frame = command[i], frames[-1]
        if char == "\\":
            i += 2
            continue
        if frame[0] is None:
            if char == "#" and _is_shell_comment_start(command, i):
                i = command.find("\n", i)
                i = n if i < 0 else i
                continue
            if char == "'":
                end = command.find("'", i + 1)
                i = n if end < 0 else end + 1
                continue
            if command.startswith("<<<", i):
                i += 3
                continue
            if char == "<" and not frame[2] and (match := _HEREDOC_RE.match(command, i)):
                word = match[2]
                pending.append((_unquote_word(word), bool(match[1]), any(c in word for c in "'\"\\")))
                i = match.end()
                continue
            if char == "\n" and pending:
                for delimiter, strip_tabs, quoted in pending:
                    body, near, ended = _read_heredoc_body(command, i, delimiter, strip_tabs, quoted)
                    bodies.append(body)
                    i = body[2]
                    if not ended:  # an unterminated body runs to the end of the text
                        return bodies, body[0] if suspect is None else suspect
                    if near and suspect is None:
                        suspect = body[0]
                pending.clear()
                continue
        if char == "$" and command.startswith("(", i + 1):
            frames.append([None, 0, command.startswith("((", i + 1)])
            i += 2
            continue
        if char == '"' and frame[0] in (None, '"'):
            frame[0] = None if frame[0] else '"'
        elif frame[0] is None and char == "(":
            frame[1] += 1
        elif frame[0] is None and char == ")":
            if frame[1]:
                frame[1] -= 1
            elif len(frames) > 1:
                frames.pop()
        i += 1
    return bodies, suspect


def _unquote_word(word: str) -> str:
    """*word* after bash's quote removal: ``'…'`` kept as written, ``\\`` taking the next character, and in ``"…"``
    a ``\\`` taken off only before ``"``, ``\\``, ``$`` or a backtick."""
    out, i, n = [], 0, len(word)
    while i < n:
        char = word[i]
        if char == "\\":
            out.append(word[i + 1:i + 2])
            i += 2
        elif char == "'":
            close = word.find("'", i + 1)
            close = n if close < 0 else close
            out.append(word[i + 1:close])
            i = close + 1
        elif char == '"':
            i += 1
            while i < n and word[i] != '"':
                step = 2 if word[i] == "\\" and word[i + 1:i + 2] in ('"', "\\", "$", "`") else 1
                out.append(word[i + step - 1])
                i += step
            i += 1
        else:
            out.append(char)
            i += 1
    return "".join(out)


_PLAIN_BODY_RE = re.compile(r"""['`\\]|<<|\$\(""")


def _read_heredoc_body(command: str, i: int, delimiter: str, strip_tabs: bool, quoted: bool):
    """``(body, near, ended)`` for the heredoc body after the line break at *i*, by bash's terminator rule (see
    :func:`heredoc_bodies`): *body* is ``(start, terminator line start, end, quoted)``, ``(start, n, n, quoted)`` when
    no line ends it (*ended* False). *near* is whether a body line ends in ``)`` what bash ends inside ``$(…)`` (see
    :func:`near_terminator`), or reads as the delimiter by the other near forms while the body after it is not plain
    text (it holds a quote, backtick, backslash, ``<<``, ``$(`` or an odd count of ``"``): a reader that ended the body
    at such a line would read the rest of the body in another quote state. Plain text after it it would read as
    code, which hides nothing."""
    n = len(command)
    start = line_start = i + 1
    line, paren, after = "", False, None
    while True:
        end = command.find("\n", i + 1)
        end = n if end < 0 else end
        line += command[i + 1:end]
        i = end
        if not quoted and end < n and (len(line) - len(line.rstrip("\\"))) % 2:
            line = line[:-1]  # a continuation: the next physical line belongs to this one
            continue
        read = line.lstrip("\t") if strip_tabs else line
        if read == delimiter:
            rest = command[after:line_start] if after is not None else ""
            near = paren or bool(rest) and (bool(_PLAIN_BODY_RE.search(rest)) or rest.count('"') % 2 == 1)
            return (start, line_start, end, quoted), near, True
        if near_terminator(read, delimiter):
            paren = paren or _paren_terminator(read, delimiter)
            after = end + 1 if after is None else after
        if end >= n:
            return (start, n, n, quoted), paren or after is not None, False
        line, line_start = "", end + 1


def heredocs_blanked(command: str) -> tuple[str, ...]:
    """*command* with every heredoc body :func:`heredoc_bodies` finds taken out, whatever program owns it, each
    terminator line kept (round 3d, RTMF6): one more detection source, beside the raw command, so that a quote in a body
    bash reads as data (``git commit -F - <<'E'`` and ``fix: don't crash``) cannot hide the command after it. Empty
    when there is no body. Removed, not blanked: long whitespace runs make ``\\s*`` prefixes backtrack."""
    bodies, _suspect = heredoc_bodies(command)
    if not bodies:
        return ()
    parts, cursor = [], 0
    for start, line_start, _end, _quoted in bodies:
        parts.append(command[cursor:start])
        cursor = line_start
    return ("".join(parts) + command[cursor:],)


def _scan_shell(text: str, start: int = 0, end: int | None = None, *, subst: str = "",
                brace: bool = False, stop_unterminated: bool = False, naive_backtick: bool = False,
                comments: bool = False):
    """Yield ``(kind, i, j, quote)`` lexical steps over ``text[start:end]`` without expanding.

    The single quote/escape state machine behind every detection scanner. ``kind`` is ``"char"``
    (one char), ``"esc"`` (backslash + the char it escapes; never inside single quotes), ``"quote"``
    (an opening/closing quote char) or ``"subst"`` (a ``$(...)`` / backtick / ``${...}`` span);
    With *comments*, ``"comment"`` spans are skipped without interpreting their quote syntax.
    ``quote`` is the state the step was read in (``None``, ``'`` or ``"``). Substitutions are
    recognized unquoted when ``"u"`` is in *subst*, inside double quotes when ``"q"`` is; *brace*
    adds unquoted ``${...}``. An unterminated substitution falls through as plain chars unless
    *stop_unterminated*, which yields ``("subst", i, None, quote)`` and ends the scan (the caller
    descends to *end* itself). *naive_backtick* closes a backtick at the next backtick even if
    escaped (the quoted-prose masker's historical behavior)."""
    n = len(text) if end is None else end
    quote: str | None = None
    i = start
    budget = active()
    while i < n:
        if budget is not None:  # one unit per lexed char; inline, this loop is the hot path
            budget.remaining -= 1
            if budget.remaining < 0:
                raise ParserBudgetExceeded
        ch = text[i]
        kind, j = "char", i + 1
        if comments and quote is None and _is_shell_comment_start(text, i):
            kind, j = "comment", text.find("\n", i, n)
            if j < 0:
                j = n
        elif quote != "'" and ch == "\\" and i + 1 < n:
            kind, j = "esc", i + 2
        elif ch == quote or (quote is None and ch in "'\""):
            kind = "quote"
        elif quote != "'" and ("q" if quote else "u") in subst and (
            ch == "`" or text.startswith("$(", i) or (brace and not quote and text.startswith("${", i))
        ):
            if ch == "`":
                close = text.find("`", i + 1) + 1 or None if naive_backtick else _scan_backtick_end(text, i)
            elif text[i + 1] == "(":
                close = _scan_dollar_paren_end(text, i)
            else:
                close = text.find("}", i + 2) + 1 or None
            if close is not None:
                kind, j = "subst", close
            elif stop_unterminated:
                yield ("subst", i, None, quote)
                return
        yield (kind, i, j, quote)
        if kind == "quote":
            quote = None if quote else ch
        i = j


def _scan_dollar_paren_end(command: str, start: int) -> int | None:
    """Return the offset after a balanced ``$(...)`` command substitution."""
    return memo(_dollar_paren_end, command, start)


def _dollar_paren_end(command: str, start: int) -> int | None:
    """Every unquoted ``(`` of the body counts, so a subshell, ``$((…))``, ``<(…)`` and ``f()`` do not end the ``$(``
    early: where the parentheses balance, this is bash's end. Where they never do (a ``case`` pattern's ``)``, a
    parenthesis in a heredoc body or a comment, which bash reads apart), the first ``)`` that closes the ``$(`` when
    only ``$(`` and ``)`` count, as before. Neither reading tells bash's end there: ``arith_code.untold_substitution``
    finds such a ``$(``, and the hardline scan then counts as incomplete (fail closed). A ``$(`` or backtick inside
    double quotes is read to its own end, as bash reads it: its quotes start afresh. The ``$(`` bodies opened inside
    double quotes are kept on a stack, not read by recursion, so a long chain of them (a ``"`` that a variant lost
    turns every later line's ``$(`` into a nested one) costs budget, not stack depth. Outside a budget (the fetch
    floor) the ends are kept per command across calls (round 3d, RTL1): a nested end does not depend on where the
    reading started, and each start position's call re-read every level that never balances."""
    n, budget, levels = len(command), active(), []  # levels: the enclosing bodies; ends: each nested end
    ends = {} if budget is not None else _unbudgeted_paren_ends(command)
    if start in ends:
        return ends[start]
    opened, pos, quote, depth, plain, fallback = start, start + 2, None, 1, 1, None
    while True:
        if pos < n:
            if budget is not None:  # one unit per lexed char, as _scan_shell charges
                budget.remaining -= 1
                if budget.remaining < 0:
                    raise ParserBudgetExceeded
            char = command[pos]
            if quote != "'" and char == "\\" and pos + 1 < n:
                pos += 2
                continue
            if char == quote or (quote is None and char in "'\""):
                quote, pos = None if quote else char, pos + 1
                continue
            if quote == '"' and command.startswith("$(", pos):
                if pos in ends:  # read before: its end, or its `$` as a plain char
                    pos = ends[pos] or pos + 1
                else:
                    levels.append((opened, depth, plain, fallback))
                    opened, pos, quote, depth, plain, fallback = pos, pos + 2, None, 1, 1, None
                continue
            if quote == '"' and char == "`":
                pos = _scan_backtick_end(command, pos) or pos + 1
                continue
            if quote is not None or (depth := depth + (char == "(") - (char == ")")) != 0:
                if quote is None and fallback is None:
                    plain += command.startswith("$(", pos) - (char == ")")
                    fallback = pos + 1 if plain == 0 else None
                pos += 1
                continue
            end = pos + 1  # balanced
        else:
            end = fallback  # never balanced: the old end, or None (its `$` reads as a plain char, as _scan_shell's)
        ends[opened] = end
        if not levels:
            return end
        resume, (opened, depth, plain, fallback) = end or opened + 1, levels.pop()
        pos, quote = resume, '"'


@functools.lru_cache(maxsize=32)
def _unbudgeted_paren_ends(command: str) -> dict:
    return {}


def _scan_backtick_end(command: str, start: int) -> int | None:
    return memo(_backtick_end, command, start)


def _backtick_end(command: str, start: int) -> int | None:
    # Backticks have no quote awareness: only a backslash escapes the next char.
    match = re.compile(r"(?:\\.|[^`\\])*`", re.DOTALL).match(command, start + 1)
    charge((match.end() if match else len(command)) - start)
    return match.end() if match else None


def _skip_shell_whitespace(command: str, pos: int) -> int:
    while pos < len(command) and command[pos].isspace():
        pos += 1
    return pos


def _read_shell_word(command: str, pos: int) -> tuple[int, int, str]:
    """Read one shell word without executing expansions."""
    start = end = _skip_shell_whitespace(command, pos)
    for kind, i, j, quote in _scan_shell(command, start, subst="u", brace=True):
        if kind == "char" and quote is None and (command[i].isspace() or command[i] in ";&|<>()"):
            break
        end = j
    return (start, end, command[start:end])
