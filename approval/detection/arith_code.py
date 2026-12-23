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
import shlex

from approval.detection.parser_budget import _scan_shell
from approval.detection.shell_heredoc import _DEQUOTE, _PIPE_FILTER_RE, _mask_simple_quotes
from approval.detection.variant_case import original_case

# A fetch's command substitution: `$(curl`, `` `wget`` (a path before the name too).
_FETCH_OPEN_RE = re.compile(r"(?:\$\(|`)\s*(?:[\w./~-]*/)?(?:curl|wget)(?![\w-])", re.IGNORECASE)
# Text that may hold one of the arithmetic contexts above: checked first so most commands skip the walk.
_MAY_EVALUATE_RE = re.compile(r"\(\(|\$\[|\[|(?<![\w-])let(?![\w-])|-(?:eq|ne|lt|le|gt|ge)(?![\w-])|-[A-Za-z]*i")
_ARITHMETIC_OPERATORS = frozenset({"-eq", "-ne", "-lt", "-le", "-gt", "-ge"})
_DECLARATIONS = frozenset({"declare", "local", "typeset", "readonly", "export"})
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*)(\[)?")
_SUBSCRIPT_REF_RE = re.compile(r"\$\{[#!]?([A-Za-z_]\w*)\[")


def arithmetic_fetch(text: str) -> int | None:
    """Where in *text* a fetch's command substitution starts whose output bash evaluates as arithmetic, or None. A
    fetch that can print only numbers is data there (fix round 1 DMF5: the HTTP status check)."""
    if not _FETCH_OPEN_RE.search(text) or not _MAY_EVALUATE_RE.search(text):
        return None
    spans = arithmetic_spans(text)
    fetches = [(fetch, end) for fetch, end in _fetch_starts(text, 0, len(text))
               if any(opened <= fetch < closed for opened, closed in spans)]
    if not fetches:
        return None
    # A relative output path follows a `cd` (fix round 2, FDMF6 (a)). A program's name is read in the case the
    # command spells it too (`WC -l`, `CURL`: other programs; fix round 3, FD2L1).
    cased, relative = original_case(text), not _CHANGES_DIRECTORY_RE.search(text.translate(_DEQUOTE))
    for fetch, end in fetches:
        if cased is None or not text.startswith("$(", fetch) or not all(
                numeric_output(t[fetch + 2:end - 1], relative) for t in (text, cased)):
            return fetch
    # Each prints numbers only if nothing around it changes what it runs (fix round 3, FD2MF1).
    return None if plain_around(cased, fetches) else fetches[0][0]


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


def _fetch_starts(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """``(start, end)`` of the fetch substitutions in ``text[start:end]`` the shell runs (none in single quotes),
    nested too."""
    found = []
    for kind, i, j, _quote in _scan_shell(text, start, end, subst="uq", comments=True):
        if kind == "subst":
            if _FETCH_OPEN_RE.match(text, i):
                found.append((i, j))
            found += _fetch_starts(text, i + (1 if text[i] == "`" else 2), j - 1)
    return found


# What a fetch prints when its stdout can only be numbers (curl 8.24 `man curl`; the group (d) review's DMF5 list):
# the last command of a pipeline counts, or curl itself writes the body to a file (`-o`) and prints only `-w`.
_NUMERIC_WRITE_OUT_RE = re.compile(
    r"(?:%\{(?:http_code|response_code|http_connect|http_version|num_\w+|size_\w+|speed_\w+|time_\w+|exitcode"
    r"|ssl_verify_result|proxy_ssl_verify_result|proxy_used|local_port|remote_port|urlnum|conn_id|xfer_id"
    r"|tls_earlydata)\}|[0-9 .\t]|\\?[ntr])+")  # a detection variant drops the backslash of `\n`
# curl's options this reading knows; any other one (`-D -`, `--trace -`, `--stderr`, `-K`, `--next`, `-O` …) makes
# the output unknown. Short options that take a value (`curl --help all`), then the no-value ones.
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
# A path part that names no device or descriptor (`-o //dev/stdout`, `-o /tmp/../dev/stdout`, `-o ../../dev/fd/1`;
# fix round 2, FDMF6 (a)): no empty, `.` or `..` part, nothing hidden, no `-` (stdout) or other part opening with a
# dash, no part a digit or a device directory's name.
_OUTPUT_PART_RE = re.compile(r"[\w+,][\w.+,-]*")
_DEVICE_PARTS = frozenset({"dev", "proc", "fd", "self", "thread-self", "stdin", "stdout", "stderr", "tty", "pts"})
# A change of directory, after which a relative output path names another file (FDMF6 (a)).
_CHANGES_DIRECTORY_RE = re.compile(r"(?<![\w./-])(?:cd|pushd|popd)(?![\w./-])")


def numeric_output(body: str, relative: bool = True) -> bool:
    """Whether the command substitution body *body* prints only numbers: one pipeline from the fetch through text
    filters (:data:`shell_heredoc._PIPE_FILTER_RE`) to ``wc -l``, ``wc -c``, ``grep -c PAT`` (no glob) or ``jq
    length``, or one ``curl`` of one URL that writes the body to a file (``-o /dev/null`` or a plain path, relative
    only when *relative*) and prints a literal ``-w`` of numeric variables only."""
    segments = _pipeline_segments(body)
    if segments is None:
        return False
    if len(segments) > 1:
        # An unquoted glob or variable in the counter's words may expand to file names (`grep -c *`, `grep -c $x`).
        plain = all(not dollar and "<" not in stage and ">" not in stage for stage, dollar in segments[1:])
        return plain and all(_PIPE_FILTER_RE.search(middle) for middle, _dollar in segments[1:-1]) and not any(
            char in _mask_simple_quotes(segments[-1][0]) for char in "*?[") and _numeric_filter(segments[-1][0])
    segment, dollar = segments[0]
    return not dollar and "<" not in segment and ">" not in segment and _numeric_curl(segment, relative)


def _plain_output(path: str, relative: bool) -> bool:
    if path == "/dev/null":
        return True
    absolute = path.startswith("/")
    return (absolute or relative) and all(
        _OUTPUT_PART_RE.fullmatch(part) and part not in _DEVICE_PARTS and not part.isdigit()
        for part in (path[1:] if absolute else path).split("/"))


def _pipeline_segments(body: str) -> list[tuple[str, bool]] | None:
    """The ``|``-separated commands of *body* with whether each holds an unquoted ``$``, or None when *body* is no
    single pipeline (a list, a background job, a line break, a nested substitution or group)."""
    segments, start, quote, dollar, k = [], 0, None, False, 0
    while k < len(body):
        char = body[k]
        if quote == "'":
            quote = None if char == "'" else quote
        elif quote == '"':
            if char == "`" or body.startswith("$(", k):
                return None
            k += char == "\\"  # `"%{http_code}\n"`: the escaped character stays in the word
            quote = None if char == '"' else quote
        elif char in "'\"":
            quote = char
        elif char == "&" and (body[k - 1:k] in ("<", ">") or body.startswith(">", k + 1)):
            pass  # a redirection: `2>&1`, `&>`
        elif char == "\n" and (not body[start:k].strip() or body[start:k].rstrip(" \t").endswith((">&", "<&"))):
            pass  # a command's start, after `$(` or `|` (bash goes on there), or `2>&` (a detection variant's break)
        elif char in ";&\n`()\\{}":
            return None
        elif char == "|":
            if body.startswith("|", k + 1):
                return None  # `curl … || true | wc -l` prints the body when curl succeeds
            segments.append((body[start:k], dollar))
            start, dollar = k + 1, False
        elif char == "$":
            dollar = True
        k += 1
    if quote is not None:
        return None
    segments.append((body[start:], dollar))
    return segments


def _split(segment: str) -> list[str] | None:
    try:
        return shlex.split(segment)
    except ValueError:
        return None


def _numeric_filter(segment: str) -> bool:
    words = _split(segment)
    if not words:
        return False
    if words[0] == "wc":
        return words[1:] in (["-l"], ["-c"])
    if words[0] == "jq":
        return words[-1] == "length" and all(word in ("-r", "-c", "-M") for word in words[1:-1])
    if words[0] == "grep":
        options, operands = [w for w in words[1:] if w.startswith("-")], [w for w in words[1:] if not w.startswith("-")]
        return len(operands) == 1 and any("c" in option for option in options) and all(
            re.fullmatch(r"-[civwxFE]+", option) for option in options)
    return False


def _numeric_curl(segment: str, relative: bool) -> bool:
    # The pattern pass lowercases a word unless it starts with a dash: a quoted `"-D"` would read as `-d`.
    words = _split(segment)
    if not words or words[0] != "curl" or "'-" in segment or '"-' in segment:
        return False
    values: dict[str, list[str]] = {"--output": [], "--write-out": [], "--url": []}
    k = 1
    while k < len(words):
        word = words[k]
        if word.startswith("--"):
            name, eq, value = word.partition("=")
            if name in _CURL_LONG_VALUE:
                if not eq:
                    if k + 1 >= len(words):
                        return False
                    k, value = k + 1, words[k + 1]
                values.setdefault(name, []).append(value)
            elif name not in _CURL_LONG_FLAG or eq:
                return False
        elif word.startswith("-") and len(word) > 1:
            for n, letter in enumerate(word[1:], 2):
                if letter in _CURL_SHORT_VALUE:
                    value = word[n:]
                    if not value:
                        if k + 1 >= len(words):
                            return False
                        k, value = k + 1, words[k + 1]
                    values.setdefault(_SHORT_TO_LONG.get(letter, "-" + letter), []).append(value)
                    break
                if letter not in _CURL_SHORT_FLAG:
                    return False
        else:
            values["--url"].append(word)
        k += 1
    urls, outputs, formats = values["--url"], values["--output"], values["--write-out"]
    return (len(urls) == 1 and not re.search(r"[\[\]{}]", urls[0]) and bool(outputs) and bool(formats)
            and all(_plain_output(out, relative) for out in outputs)
            and all(_NUMERIC_WRITE_OUT_RE.fullmatch(fmt) for fmt in formats))


# What may stand around a numeric fetch (fix round 3, FD2MF1). Bash changes what `wc` or `curl` runs in more ways
# than a list of them can hold (`BASH_CMDS[wc]=…`, `for PATH in`, `read PATH`, `printf -v PATH`, a nameref,
# `mapfile`, `getopts`, `${PATH:=…}`, a sourced file, a built `eval`), so the reading lists what may appear instead:
# the test and arithmetic commands, the control words, builtins that set nothing, assignments and declarations of
# lower-case names (bash's own variables are upper case: PATH, BASH_CMDS, BASH_ALIASES, CDPATH, BASH_ENV, IFS), a
# function the reading does not trust by name, and no redirection but to /dev/null or a descriptor. Any other command,
# substitution, heredoc or expansion that is more than a read (`${PATH:=…}`, `$'…'`) keeps the fetch arithmetic.
_AROUND_COMMANDS = frozenset({"echo", "printf", "sleep", "true", "false", "exit", "return", "break", "continue", "cd",
                              "[", "test", "for", "let"} | {"declare", "local", "typeset"})
_AROUND_KEYWORDS = frozenset({"if", "then", "elif", "else", "fi", "while", "until", "do", "done", "!", "{", "}"})
_TRUSTED = frozenset({"curl", "wget", "wc", "grep", "egrep", "fgrep", "jq", "head", "tail", "uniq", "cut", "tr",
                      "column", "cat"})
_LOWER_NAME_RE = re.compile(r"[a-z_][a-z0-9_]*")
_AROUND_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*)(\[[^\]]*\])?\+?=(.*)", re.DOTALL)
_READ_EXPANSION_RE = re.compile(r"\$(?:[A-Za-z_]\w*|\{#?[A-Za-z_]\w*\}|[0-9?#@*$!-])")
_AROUND_REDIRECTION_RE = re.compile(r"\d*(?:>>|>&|<&|>\||<>|<<|>|<)|&>>?")
_BLANKS_RE = re.compile(r"[ \t\n]*")
# A name an arithmetic or test text may assign (`(( PATH = 5 ))`, `[[ 1 -eq PATH=5 ]]`, `let BASH_CMDS[wc]=1`): bash
# removes the quotes first, so after quote removal and the test operators (`-eq`) every bare name is lower case.
_TEST_OPERATOR_RE = re.compile(r"(?<![\w-])-[a-z]+\b")
_BARE_NAME_RE = re.compile(r"(?<![\w${#])[A-Za-z_]\w*")


def plain_around(text: str, fetches: list[tuple[int, int]]) -> bool:
    """Whether every command of *text* outside the numeric fetch substitutions *fetches* (``(start, end)``) is one the
    list above takes, in the forms it takes: nothing there can change what the fetches run."""
    parts, cursor = [], 0
    for start, end in fetches:
        parts += [text[cursor:start], "0" * (end - start)]
        cursor = end
    rest = "".join(parts) + text[cursor:]
    tokens = _around_tokens(rest) if _expansions_read_only(rest) else None
    return tokens is not None and _around_commands_plain(tokens)


def _expansions_read_only(text: str) -> bool:
    """Whether every expansion of *text* outside single quotes reads a variable (``$x``, ``${x}``, ``$?``) and no
    more: no substitution (``$(…)``, a backtick, ``$[…]``), no ``${x:=…}``, no ``$'…'``."""
    quote, k = None, 0
    while k < len(text):
        char = text[k]
        if quote == "'":
            quote = None if char == "'" else quote
        elif char == "\\":
            k += 1
        elif char == "`" or (char == "$" and not _READ_EXPANSION_RE.match(text, k)):
            return False
        elif char in "'\"" and quote in (None, char):
            quote = None if quote else char
        k += 1
    return quote is None


def _around_tokens(text: str) -> list[tuple[str, object]] | None:
    """*text* as ``("word", RAW)``, ``("op", OPERATOR)`` (``;`` ``&&`` ``|`` ``(`` a newline …), ``("redir",
    (OPERATOR, TARGET))`` and ``("test", TEXT)`` for a ``[[ … ]]`` or ``(( … ))``; None for what this reading does
    not take: a heredoc, a here-string, a process substitution, a ``case`` terminator, an unclosed quote."""
    tokens, k = [], 0
    while k < len(text):
        char = text[k]
        if char in " \t" or text.startswith("\\\n", k):
            k += 1 + (char == "\\")
        elif char == "#" and (k == 0 or text[k - 1] in " \t\n;&|()"):
            k = len(text) if text.find("\n", k) < 0 else text.find("\n", k)
        elif text.startswith("((", k):
            close = _closing(text, k + 2, "(", ")")
            if not text.startswith("))", close):
                return None
            tokens.append(("test", text[k + 2:close]))
            k = close + 2
        elif redirect := _AROUND_REDIRECTION_RE.match(text, k):
            target = _BLANKS_RE.match(text, redirect.end()).end()  # a detection variant breaks the line after `>&`
            end = _around_word_end(text, target)
            if "<<" in redirect.group() or text.startswith("(", redirect.end()) or end is None:
                return None
            tokens.append(("redir", (redirect.group(), text[target:end])))
            k = end
        elif char in ";&|()\n":
            operator = text[k:k + 2] if text[k:k + 2] in (";;", ";&", "&&", "||", "|&") else char
            if operator in (";;", ";&"):
                return None
            tokens.append(("op", operator))
            k += len(operator)
        elif (end := _around_word_end(text, k)) is None or (text[k:end] == "[[" and _test_close(text, end) is None):
            return None
        elif text[k:end] == "[[":
            close = _test_close(text, end)
            tokens.append(("test", text[end:close]))
            k = close + 2
        else:
            tokens.append(("word", text[k:end]))
            k = end
    return tokens


def _around_word_end(text: str, k: int) -> int | None:
    """Where the word at *k* ends (an unquoted blank or operator), or None when a quote is left open."""
    quote = None
    while k < len(text):
        char = text[k]
        if quote is not None:
            k += char == "\\" and quote == '"'
            quote = None if char == quote else quote
        elif char == "\\":
            k += 1
        elif char in "'\"":
            quote = char
        elif char in " \t\n;&|()<>":
            break
        k += 1
    return None if quote is not None else min(k, len(text))


def _test_close(text: str, k: int) -> int | None:
    """Where the ``]]`` that closes a ``[[`` before *k* starts, or None."""
    while k < len(text):
        k = _skip_blanks(text, k)
        if k < len(text) and text[k] in "\n;&|()<>!":
            k += 1
            continue
        end = _around_word_end(text, k)
        if end is None or end == k:
            return None
        if text[k:end] == "]]":
            return k
        k = end
    return None


def _around_commands_plain(tokens: list[tuple[str, object]]) -> bool:
    """Whether each command of *tokens* is on the list: a keyword, an assignment of a lower-case name, a function of
    a name the reading does not trust, or a listed command with its arguments in the forms it takes."""
    expect = True  # at a command position
    for k, (kind, value) in enumerate(tokens):
        if kind == "op":
            expect = True
        elif kind == "redir":
            operator, target = value
            if not (re.fullmatch(r"\d+|-", target) if operator.lstrip("0123456789") in (">&", "<&")
                    else target == "/dev/null"):
                return False
        elif kind == "test":
            if not _names_lower(value):
                return False
            expect = False
        elif not expect or value in _AROUND_KEYWORDS:
            continue
        elif assignment := _AROUND_ASSIGNMENT_RE.fullmatch(value):
            name, subscript, assigned = assignment.groups()
            if not (_LOWER_NAME_RE.fullmatch(name) and _names_lower(f"{subscript or ''} {assigned}")):
                return False
        elif [token for token in tokens[k + 1:k + 4] if token != ("op", "\n")][:2] == [("op", "("), ("op", ")")]:
            if not _LOWER_NAME_RE.fullmatch(value) or value in _TRUSTED:  # a variant breaks the line in `f()`
                return False
        elif not _command_plain(value, _arguments(tokens, k + 1)):
            return False
        else:
            expect = False
    return True


def _arguments(tokens: list[tuple[str, object]], k: int) -> list[str]:
    """The words of the command whose arguments start at ``tokens[k]``, up to its operator."""
    words = []
    while k < len(tokens) and tokens[k][0] != "op":
        words += [tokens[k][1]] if tokens[k][0] == "word" else []
        k += 1
    return words


def _command_plain(name: str, args: list[str]) -> bool:
    """Whether the listed command *name* takes *args* in a form that sets nothing: ``for`` a lower-case name,
    ``let`` lower-case names, a declaration only ``-i`` and lower-case names, ``printf`` no option (a word that
    starts with a dash after quote removal, or an expansion that may be one)."""
    if name not in _AROUND_COMMANDS:
        return False
    if name == "for":
        return not args or bool(_LOWER_NAME_RE.fullmatch(args[0]))
    if name == "let":
        return all("$" not in arg and _names_lower(arg) for arg in args)
    if name in ("declare", "local", "typeset"):
        return all(arg == "-i" or (re.fullmatch(r"[a-z_][a-z0-9_]*(?:=.*)?", arg, re.DOTALL) and "$" not in arg
                                   and _names_lower(arg.partition("=")[2])) for arg in args)
    if name == "printf":
        return not args or ("$" not in args[0] and not args[0].translate(_DEQUOTE).startswith("-"))
    return True


def _names_lower(text: str) -> bool:
    """Whether every bare name of the arithmetic or test *text* is lower case, after quote removal."""
    bare = _TEST_OPERATOR_RE.sub(" ", text.translate(_DEQUOTE))
    return all(name == name.lower() for name in _BARE_NAME_RE.findall(bare))


# The files a fetch writes (fix round 2, FDMF5): curl's and wget's options this reading knows, the ones that write
# a file named by their value or by the URL, and an output redirection. Any other option (`-K`, `-J`, `--output-dir`,
# `-D`, `--trace`, wget's `-P`, `-r`, `--content-disposition` …) makes the files unknown.
_FETCH_PROGRAMS = frozenset({"curl", "wget", "/usr/bin/curl", "/usr/bin/wget", "/bin/curl", "/bin/wget"})
_CURL_WRITE_VALUE = {"o": "--output", "c": "--cookie-jar"}
_CURL_REMOTE_NAME = frozenset({"--remote-name", "--remote-name-all"})
_WGET_SHORT_VALUE = frozenset("OTtU")
_WGET_SHORT_FLAG = frozenset("qSvc")
_WGET_LONG_VALUE = frozenset({"--output-document", "--timeout", "--tries", "--user-agent", "--header"})
_WGET_LONG_FLAG = frozenset({"--quiet", "--no-verbose", "--server-response", "--spider", "--no-check-certificate",
                             "--no-cache", "--continue"})
_BODY_REDIRECTION_RE = re.compile(r"(?:\d*|&)(>>?|<)(&?)\s*([^\s;&|<>()]*)")


def fetch_outputs(body: str) -> list[str] | None:
    """The files the fetch command *body* (one simple command) writes, or None when they are unknown: ``curl -o
    FILE``, ``-O`` (the URL's name), ``-c JAR``, ``wget`` (``-O FILE``, else the URL's name), and a ``>`` / ``>>``
    target other than ``/dev/null``. Stdout (``-o -``, ``-O -``) and ``--spider`` write none."""
    outputs = []
    for redirect, dup, target in _BODY_REDIRECTION_RE.findall(body):
        if redirect != "<" and not dup and target != "/dev/null":
            outputs.append(target)
    words = _split(_BODY_REDIRECTION_RE.sub(" ", body))
    if not words or words[0] not in _FETCH_PROGRAMS:
        return None
    found = (_curl_outputs if words[0].endswith("curl") else _wget_outputs)(words[1:])
    if found is None or not all(re.fullmatch(r"[\w./~+,-]+", out) for out in outputs + found):
        return None
    return outputs + found


def _url_name(url: str) -> str:
    """The file name a fetch gives the URL's document: the last part of its path, without query or fragment."""
    path = url.partition("://")[2].partition("/")[2] if "://" in url else url.partition("/")[2]
    return re.split(r"[?#]", path)[0].rpartition("/")[2]


def _curl_outputs(args: list[str]) -> list[str] | None:
    outputs, urls, remote, k = [], [], False, 0
    while k < len(args):
        word = args[k]
        if word.startswith("--"):
            name, eq, value = word.partition("=")
            if name in _CURL_REMOTE_NAME and not eq:
                remote = True
            elif name in _CURL_LONG_VALUE:
                if not eq:
                    if k + 1 >= len(args):
                        return None
                    k, value = k + 1, args[k + 1]
                if name in ("--output", "--cookie-jar") and value not in ("-", "/dev/null"):
                    outputs.append(value)
                urls += [value] if name == "--url" else []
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
                    if letter in _CURL_WRITE_VALUE and value not in ("-", "/dev/null"):
                        outputs.append(value)
                    break
                if letter == "O":
                    remote = True
                elif letter not in _CURL_SHORT_FLAG:
                    return None
        else:
            urls.append(word)
        k += 1
    return outputs + [name for name in map(_url_name, urls) if name] if remote else outputs


def _wget_outputs(args: list[str]) -> list[str] | None:
    document, spider, urls, k = None, False, [], 0
    while k < len(args):
        word = args[k]
        if word.startswith("--"):
            name, eq, value = word.partition("=")
            if name in _WGET_LONG_VALUE:
                if not eq:
                    if k + 1 >= len(args):
                        return None
                    k, value = k + 1, args[k + 1]
                document = value if name == "--output-document" else document
            elif name in _WGET_LONG_FLAG and not eq:
                spider = spider or name == "--spider"
            else:
                return None
        elif word == "-nv":
            pass
        elif word.startswith("-") and len(word) > 1:
            for n, letter in enumerate(word[1:], 2):
                if letter in _WGET_SHORT_VALUE:
                    value = word[n:]
                    if not value:
                        if k + 1 >= len(args):
                            return None
                        k, value = k + 1, args[k + 1]
                    document = value if letter == "O" else document
                    break
                if letter not in _WGET_SHORT_FLAG:
                    return None
        else:
            urls.append(word)
        k += 1
    if spider or document in ("-", "/dev/null"):
        return []
    return [document] if document is not None else [_url_name(url) or "index.html" for url in urls]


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
