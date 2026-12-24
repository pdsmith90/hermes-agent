"""The words of a bash command as bash reads them, for the closed prefix grammar before a data heredoc (hardening
round 3 group (d), decision 86, 2026-12-23).

:func:`first_foreign_command` reads that grammar with the word reader here: quotes and escapes removed, expansions
kept apart, comments skipped where bash skips them, heredoc bodies stepped over. The grammar is a closed list of what
may appear; text the reader does not take raises :class:`Refused`, and the grammar fails closed.
"""

import re


class Refused(Exception):
    """Text this reading does not take (a syntax it does not read, an unclosed quote or substitution)."""


_SET_OPTION_RE = re.compile(r"[-+][euxo]+|pipefail|errexit|nounset|xtrace")
_NAME_RE = re.compile(r"[A-Za-z_]\w*")
_DEFAULT_RE = re.compile(r"([A-Za-z_]\w*):?-([\w./,:=+%@~ -]*)")
# A printf directive that only prints (RDMF4): no `%n` (it assigns the count so far to a name), no `*` (an argument
# read as a number), no `%(…)T`; flags, a width and a precision in digits.
_PRINTF_DIRECTIVE_RE = re.compile(r"%[-+ #0]*[0-9]*(?:\.[0-9]*)?[sdiuxXocbqfeEgG%]")
_FD_RE = re.compile(r"\d+(?=[<>])")
# Unquoted characters that hold no glob, brace, expansion or quote: the unquoted part of each prefix-grammar word
# (decision 86).
_PLAIN_CHARS_RE = re.compile(r"[\w./,:=+%@~-]*")
_PREFIX_COMMANDS = frozenset({"mkdir", "echo", "printf", "set", "touch", "rm", "ls", "true", ":"})
_PREFIX_SEPARATORS = frozenset({";", "&&", "||", "|", "|&", "\n"})
_OPERATORS = (";;&", "&>>", "<<<", "<<-", "&&", "||", ";;", ";&", "|&", "&>", "<<", ">>", "<&", ">&", "<>", ">|",
              ";", "&", "|", "(", ")", "<", ">")
_REDIRECTIONS = frozenset({"&>>", "<<<", "<<-", "&>", "<<", ">>", "<&", ">&", "<>", ">|", "<", ">"})
_META = frozenset(" \t\n;&|()<>")


class Expansion:
    """A ``$…`` or backtick expansion: *kind* var, special, default, arith, cmd, tick or other."""

    __slots__ = ("end", "inner", "kind", "name", "nested", "start")

    def __init__(self, kind, start, end, name=None, inner=None, nested=()):
        self.kind, self.start, self.end, self.name, self.inner, self.nested = kind, start, end, name, inner, nested


class Word:
    """A word: its quote-removed *value* (expansions keep their text), whether any of it was quoted, its unquoted
    characters, and its expansions."""

    __slots__ = ("end", "expansions", "quoted", "start", "unquoted", "value")

    def __init__(self, start, end, value, quoted, unquoted, expansions):
        self.start, self.end, self.value, self.quoted, self.unquoted = start, end, value, quoted, unquoted
        self.expansions = expansions

    @property
    def plain(self) -> bool:
        """Unquoted, with no expansion: a command name or a reserved word (``[[``, ``{``, ``[``)."""
        return not self.quoted and not self.expansions


def _close(text: str, k: int, opener: str = "(", closer: str = ")") -> int:
    """The offset of the *closer* that balances an *opener* just before *k*, quotes, escapes and substitutions
    stepped over."""
    depth, n = 1, len(text)
    while k < n:
        char = text[k]
        if char == "\\":
            k += 2
            continue
        if char == "'":
            close = text.find("'", k + 1)
            if close < 0:
                raise Refused
            k = close + 1
            continue
        if char == '"':
            k = _double_end(text, k + 1)
            continue
        if char == "`":
            k = _tick_end(text, k)
            continue
        if char == "$" and text.startswith(("$(", "${", "$["), k):
            pair = {"(": ")", "{": "}", "[": "]"}[text[k + 1]]
            k = _close(text, k + 2, text[k + 1], pair) + 1
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return k
        k += 1
    raise Refused


def _double_end(text: str, k: int) -> int:
    """The offset after the double quote that closes a string opened just before *k*."""
    while k < len(text):
        char = text[k]
        if char == '"':
            return k + 1
        if char == "\\":
            k += 2
        elif char == "`":
            k = _tick_end(text, k)
        elif char == "$" and text.startswith(("$(", "${"), k):
            k = _close(text, k + 2, text[k + 1], ")" if text[k + 1] == "(" else "}") + 1
        else:
            k += 1
    raise Refused


def _tick_end(text: str, k: int) -> int:
    j = k + 1
    while j < len(text) and text[j] != "`":
        j += 2 if text[j] == "\\" else 1
    if j >= len(text):
        raise Refused
    return j + 1


def _expansion(text: str, k: int, quoted: bool) -> Expansion | None:
    """The expansion at the ``$`` or backtick at *k*, or None for a ``$`` that expands nothing."""
    if text[k] == "`":
        end = _tick_end(text, k)
        return Expansion("tick", k, end, inner=text[k + 1:end - 1])
    if text.startswith("$((", k):
        inner_close = _close(text, k + 3)
        if text.startswith(")", inner_close + 1):
            return Expansion("arith", k, inner_close + 2, inner=(k + 3, inner_close),
                             nested=tuple(_expansions_in(text, k + 3, inner_close)))
    if text.startswith("$(", k):
        return Expansion("cmd", k, _close(text, k + 2) + 1, inner=(k + 2, _close(text, k + 2)))
    if text.startswith("$[", k):
        return Expansion("other", k, _close(text, k + 2, "[", "]") + 1)
    if text.startswith("${", k):
        end = _close(text, k + 2, "{", "}") + 1
        inner = text[k + 2:end - 1]
        if match := re.fullmatch(r"#?([A-Za-z_]\w*)", inner):
            return Expansion("var", k, end, name=match.group(1))
        if match := _DEFAULT_RE.fullmatch(inner):
            return Expansion("default", k, end, name=match.group(1), inner=match.group(2))
        if re.fullmatch(r"[0-9]|[@*#?$!-]", inner):
            return Expansion("special", k, end, name=inner)
        return Expansion("other", k, end)
    following = text[k + 1:k + 2]
    if following and (following.isalpha() or following == "_") and following.isascii():
        match = _NAME_RE.match(text, k + 1)
        return Expansion("var", k, match.end(), name=match.group())
    if following and following in "0123456789@*#?$!-":
        return Expansion("special", k, k + 2, name=following)
    if following in ("'", '"') and following and not quoted:
        end = _double_end(text, k + 2) if following == '"' else _single_c_end(text, k + 2)
        return Expansion("other", k, end)
    return None


def _single_c_end(text: str, k: int) -> int:
    while k < len(text):
        if text[k] == "\\":
            k += 2
        elif text[k] == "'":
            return k + 1
        else:
            k += 1
    raise Refused


def _expansions_in(text: str, start: int, end: int) -> list[Expansion]:
    """The expansions of arithmetic text ``text[start:end]`` (its quotes are refused where it is read)."""
    found, k = [], start
    while k < end:
        if text[k] in "$`" and (expansion := _expansion(text, k, True)) is not None:
            found.append(expansion)
            k = expansion.end
        else:
            k += 1
    return found


class _Lexer:
    """Bash's tokens: words, operators and redirections (``(fd, operator, target word)``), heredoc bodies stepped
    over at the line break that ends their command, comments skipped where a word could start."""

    def __init__(self, text: str):
        self.text, self.pos, self.heredocs, self._peeked = text, 0, [], None

    def peek(self):
        if self._peeked is None:
            self._peeked = self._read()
        return self._peeked

    def take(self):
        token = self.peek()
        self._peeked = None
        return token

    def _read(self):
        text, k = self.text, self.pos
        while True:
            while k < len(text) and text[k] in " \t":
                k += 1
            if text.startswith("\\\n", k):
                k += 2
                continue
            if k < len(text) and text[k] == "#":
                k = text.find("\n", k) if "\n" in text[k:] else len(text)
            break
        if k >= len(text):
            self.pos = len(text)
            return ("end", k, k, None)
        if text[k] == "\n":
            self.pos = k + 1
            if self.heredocs:
                self._skip_bodies()
            return ("op", k, k + 1, "\n")
        fd = _FD_RE.match(text, k)
        at = fd.end() if fd else k
        operator = next((op for op in _OPERATORS if text.startswith(op, at)), None)
        if operator is not None and (fd is None or operator in _REDIRECTIONS):
            self.pos = at + len(operator)
            if operator not in _REDIRECTIONS:
                return ("op", k, self.pos, operator)
            if operator in ("<", ">") and text.startswith("(", self.pos):
                raise Refused  # a process substitution
            target = self._word_after()
            if operator in ("<<", "<<-"):
                self.heredocs.append((target, operator == "<<-"))
            return ("redir", k, self.pos, (text[k:at], operator, target))
        word = self.word(k)
        self.pos = word.end
        return ("word", k, word.end, word)

    def _word_after(self) -> Word:
        text, k = self.text, self.pos
        while k < len(text) and text[k] in " \t":
            k += 1
        if k >= len(text) or text[k] in _META:
            raise Refused
        word = self.word(k)
        self.pos = word.end
        return word

    def _skip_bodies(self) -> None:
        text, pos = self.text, self.pos
        for target, strip in self.heredocs:
            if target.expansions:
                raise Refused
            while True:
                line_end = text.find("\n", pos)
                line = text[pos:] if line_end < 0 else text[pos:line_end]
                if (line.lstrip("\t") if strip else line) == target.value:
                    pos = len(text) if line_end < 0 else line_end + 1
                    break
                if line_end < 0:
                    raise Refused
                pos = line_end + 1
        self.heredocs, self.pos = [], pos

    def word(self, k: int) -> Word:
        """The word at *k* (empty at a blank or operator)."""
        text, start = self.text, k
        value, unquoted, expansions, quoted = [], [], [], False
        while k < len(text):
            char = text[k]
            if char in _META:
                break
            if char == "\\":
                if text.startswith("\\\n", k):
                    k += 2
                    continue
                value.append(text[k + 1:k + 2])
                quoted, k = True, k + 2
            elif char == "'":
                close = text.find("'", k + 1)
                if close < 0:
                    raise Refused
                value.append(text[k + 1:close])
                quoted, k = True, close + 1
            elif char == '"':
                k, quoted = self._double(k + 1, value, expansions), True
            elif char in "$`" and (expansion := _expansion(text, k, False)) is not None:
                expansions.append(expansion)
                value.append(text[expansion.start:expansion.end])
                k = expansion.end
            else:
                value.append(char)
                unquoted.append(char)
                k += 1
        return Word(start, k, "".join(value), quoted, "".join(unquoted), expansions)

    def _double(self, k: int, value: list, expansions: list) -> int:
        text = self.text
        while k < len(text):
            char = text[k]
            if char == '"':
                return k + 1
            if char == "\\" and text[k + 1:k + 2] in ('$', '`', '"', '\\', '\n'):
                value.append("" if text[k + 1] == "\n" else text[k + 1])
                k += 2
            elif char in "$`" and (expansion := _expansion(text, k, True)) is not None:
                expansions.append(expansion)
                value.append(text[expansion.start:expansion.end])
                k = expansion.end
            else:
                value.append(char)
                k += 1
        raise Refused


def _printf_format(value: str) -> bool:
    """A format word (after quote removal) that is no option (``-v``, ``--``) and whose every ``%`` opens a directive
    of :data:`_PRINTF_DIRECTIVE_RE`; an escape (``\\x25``) forms no directive in bash 5.3."""
    k = value.find("%")
    while k >= 0:
        if (directive := _PRINTF_DIRECTIVE_RE.match(value, k)) is None:
            return False
        k = value.find("%", directive.end())
    return not value.startswith("-")


def first_foreign_command(text: str) -> int:
    """Where the first command of *text* starts that is not in the closed prefix grammar before a data heredoc
    (decision 86), or the end of *text*: ``mkdir`` (``-p`` its only option), ``echo``, ``printf`` (its first word a
    format that only prints: :func:`_printf_format`), ``set`` with error and trace options, ``touch``, ``rm``, ``ls``,
    ``true`` and ``:``, joined by ``;``, ``&&``, ``||``, ``|`` or a line break, with every word a literal after quote
    removal whose unquoted characters are plain (:data:`_PLAIN_CHARS_RE`: no ``$``, backtick, glob or brace) and no
    redirection, group or background job."""
    lexer, start = _Lexer(text), 0
    try:
        while (token := lexer.peek())[0] != "end":
            if token[0] == "op" and token[3] in _PREFIX_SEPARATORS:
                lexer.take()
                continue
            start, words = token[1], []
            while (token := lexer.peek())[0] == "word":
                words.append(lexer.take()[3])
            if token[0] == "redir" or (token[0] == "op" and token[3] not in _PREFIX_SEPARATORS) or \
                    not _prefix_plain(words):
                return start
    except (Refused, RecursionError):
        return start
    return len(text)


def _prefix_plain(words: list[Word]) -> bool:
    if not words or not words[0].plain or words[0].value not in _PREFIX_COMMANDS:
        return False
    if not all(not word.expansions and _PLAIN_CHARS_RE.fullmatch(word.unquoted) for word in words):
        return False
    name, args = words[0].value, [word.value for word in words[1:]]
    if name == "printf":
        return not args or _printf_format(args[0])
    if name == "set":
        return all(_SET_OPTION_RE.fullmatch(arg) for arg in args)
    if name == "mkdir":
        return all(arg == "-p" or not arg.startswith("-") for arg in args)
    return True
