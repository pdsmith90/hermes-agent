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

import functools
import re

from approval.detection.parser_budget import _scan_shell

# A fetch's command substitution: `$(curl`, `` `wget`` (a path before the name too).
_FETCH_OPEN_RE = re.compile(r"(?:\$\(|`)\s*(?:[\w./~-]*/)?(?:curl|wget)(?![\w-])", re.IGNORECASE)
# Text that may hold one of the arithmetic contexts above: checked first so most commands skip the walk.
_MAY_EVALUATE_RE = re.compile(r"\(\(|\$\[|\[|(?<![\w-])let(?![\w-])|-(?:eq|ne|lt|le|gt|ge)(?![\w-])|-[A-Za-z]*i")
_ARITHMETIC_OPERATORS = frozenset({"-eq", "-ne", "-lt", "-le", "-gt", "-ge"})
_DECLARATIONS = frozenset({"declare", "local", "typeset", "readonly", "export"})
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*)(\[)?")
_SUBSCRIPT_REF_RE = re.compile(r"\$\{[#!]?([A-Za-z_]\w*)\[")


def arithmetic_fetch(text: str) -> int | None:
    """Where in *text* a fetch's command substitution starts whose output bash evaluates as arithmetic, or None."""
    if not _FETCH_OPEN_RE.search(text) or not _MAY_EVALUATE_RE.search(text):
        return None
    spans = arithmetic_spans(text)
    return next((fetch for fetch in _fetch_starts(text, 0, len(text))
                 if any(opened <= fetch < closed for opened, closed in spans)), None)


def marks_in_code(code: str, marks: list[int]) -> bool:
    """Whether a mark (where a carrier's code holds a fetch's expanded output) stands in an arithmetic context or in
    the value of an assignment at a command position of *code*: the carrier parses the fetched text there as code."""
    if not marks or ("=" not in code and not _MAY_EVALUATE_RE.search(code)):
        return False
    return any(opened <= mark < closed for mark in marks for opened, closed in _code_spans(code))


@functools.lru_cache(maxsize=64)
def _code_spans(code: str) -> tuple:
    """:func:`marks_in_code`'s spans, once per text: the detection variants of one command carry the same code."""
    return tuple(arithmetic_spans(code) + _assignment_values(code))


def _fetch_starts(text: str, start: int, end: int) -> list[int]:
    """Offsets of the fetch substitutions in ``text[start:end]`` the shell runs (none in single quotes), nested too."""
    found = []
    for kind, i, j, _quote in _scan_shell(text, start, end, subst="uq", comments=True):
        if kind == "subst":
            if _FETCH_OPEN_RE.match(text, i):
                found.append(i)
            found += _fetch_starts(text, i + (1 if text[i] == "`" else 2), j - 1)
    return found


def _closing(text: str, start: int, opener: str, closer: str) -> int:
    """The offset of the *closer* that balances an *opener* just before *start*, or the end of *text*."""
    depth = 1
    for kind, i, _j, quote in _scan_shell(text, start, subst="uq", comments=True):
        if kind != "char" or quote is not None:
            continue
        depth += (text[i] == opener) - (text[i] == closer)
        if depth == 0:
            return i
    return len(text)


def arithmetic_spans(text: str) -> list[tuple[int, int]]:
    """``(open, close)`` of each stretch of *text* bash evaluates as arithmetic."""
    from approval.detection.patterns import _iter_shell_command_starts

    words_at = {start: _words(text, start) for start in sorted(_iter_shell_command_starts(text))}
    integer, assoc = set(), set()
    for words in words_at.values():  # attributes first: a later declaration still counts (fail closed)
        if words and words[0][2] in _DECLARATIONS:
            options = "".join(word[1:] for _, _, word in words[1:] if word.startswith(("-", "+")))
            names = {_ASSIGNMENT_RE.match(word).group(1) for _, _, word in words[1:] if _ASSIGNMENT_RE.match(word)}
            integer |= names if "i" in options else set()
            assoc |= names if "A" in options else set()
    spans = _expansion_spans(text, 0, len(text), assoc)
    for start, words in words_at.items():
        if text.startswith("((", start):
            spans.append((start + 2, _closing(text, start + 2, "(", ")")))
            continue
        if not words:
            continue
        head = words[0][2]
        if head == "for" and text.startswith("((", _skip_blanks(text, words[0][1])):
            opened = _skip_blanks(text, words[0][1]) + 2
            spans.append((opened, _closing(text, opened, "(", ")")))
        elif head == "[[":
            for k, (_, _, word) in enumerate(words):
                if word in _ARITHMETIC_OPERATORS:
                    spans += [words[n][:2] for n in (k - 1, k + 1) if 0 < n < len(words)]
        elif head == "let":
            spans += [word[:2] for word in words[1:]]
        else:
            for word_start, word_end, word in words[1:] if head in _DECLARATIONS else words:
                if (assignment := _assignment(text, word_start, word_end)) is None:
                    if head not in _DECLARATIONS:
                        break  # the command's name: its arguments are no assignments
                    continue
                name, subscript, value = assignment
                if subscript is not None and name not in assoc:
                    spans.append(subscript)
                if name in integer and not text.startswith("(", word_end):  # a list is group (c)'s reading
                    spans.append((value, word_end))
    return spans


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


def _expansion_spans(text: str, start: int, end: int, assoc: set) -> list[tuple[int, int]]:
    """``$(( … ))``, ``$[ … ]`` and the subscript of ``${NAME[…]}`` (NAME not associative) in ``text[start:end]``,
    outside single quotes."""
    spans, single = [], []
    for kind, i, j, quote in _scan_shell(text, start, end, subst="uq", comments=True):
        if kind == "subst":
            body = i + (1 if text[i] == "`" else 2)
            if text.startswith("$((", i):
                spans.append((i + 3, j - 1))
            spans += _expansion_spans(text, body, j - 1, assoc)
        elif quote == "'":
            single.append(i)
        elif kind == "char" and text.startswith("$[", i):
            spans.append((i + 2, _closing(text, i + 2, "[", "]")))
    single_set = set(single)
    for match in _SUBSCRIPT_REF_RE.finditer(text, start, end):
        if match.start() not in single_set and match.group(1) not in assoc and \
                text[match.end():match.end() + 2] not in ("@]", "*]"):
            spans.append((match.end(), _closing(text, match.end(), "[", "]")))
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
    return values


def _skip_blanks(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t":
        pos += 1
    return pos


def _words(text: str, start: int) -> list[tuple[int, int, str]]:
    """``(start, end, raw)`` of each word of the simple command at *start*, up to its separator; ``[[``'s ``&&`` and
    ``||`` are stepped over."""
    from approval.detection.patterns import _read_shell_word

    words, pos, in_test = [], start, False
    while pos < len(text):
        word_start, word_end, word = _read_shell_word(text, pos)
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
