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

import collections
import functools
import re
import shlex

from approval.detection.ansi_c import expand_ansi_c_quotes
from approval.detection.bash_reader import listed_substitution, read_command
from approval.detection.parser_budget import _scan_shell
from approval.detection.shell_heredoc import _DEQUOTE, _PIPE_FILTER_RE, _mask_simple_quotes
from approval.detection.variant_case import original_case, variant_sources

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
    # Each fetch is judged on the commands the variant was read from, as bash reads them (decision 82): the variant's
    # line breaks and lowering are no bash. Every fetch the variant shows (in arithmetic or not) uses up one verified
    # fetch of each source with the same words (:func:`_fetch_key`), one for one (RDMF1): a fetch the raw reading
    # missed (`$(c''url …)`, a trap's or a carrier's string) finds none left. Its own body must print only numbers
    # too, as 4c10 read it, in the case the command spells it where that is known (a floor; the source gives each
    # `$name` its value).
    cased, relative = original_case(text), not _CHANGES_DIRECTORY_RE.search(text.translate(_DEQUOTE))
    needed = collections.Counter()
    for fetch, end in _fetch_starts(text, 0, len(text)):
        key = _fetch_key(text[fetch + 2:end - 1])
        if key is None or not text.startswith("$(", fetch) or not all(
                numeric_output(_NAME_REF_RE.sub("x", t[fetch + 2:end - 1]), relative) for t in (text, cased) if t):
            return fetches[0][0]
        needed[key] += 1
    sources = variant_sources(text)
    for source in sources:
        verified = _source_verdicts(source)
        if verified is None or any(verified[key] < count for key, count in needed.items()):
            return fetches[0][0]
    return None if sources else fetches[0][0]


_NAME_REF_RE = re.compile(r"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})")


def _fetch_key(body: str) -> tuple[str, ...] | None:
    """The words of a fetch's body after quote removal, or None when they cannot be read: ``…/a evil.com`` is two
    words and ``…/aevil.com`` one (RDMF1). Escapes and empty quotes go first, as the detection variants' normalizer
    drops them; an operator is a word of its own, since a variant marks a command start with a line break, also inside
    ``2>&1``; every word is lowered. A source and its variants then agree, and counting keeps fetches that agree only
    so far apart."""
    body = re.sub(r"''|\"\"", "", re.sub(r"\\([^\n])", r"\1", body.replace("\\\n", "")))
    lexer = shlex.shlex(body, posix=True, punctuation_chars=True)
    lexer.whitespace_split, lexer.commenters = True, ""
    try:
        return tuple(word.lower() for word in lexer)
    except ValueError:
        return None


@functools.lru_cache(maxsize=64)
def _source_verdicts(source: str, depth: int = 0) -> collections.Counter | None:
    """How many fetches of the command *source* have each body (by :func:`_fetch_key`) and are verified: the fetch
    prints only numbers (its ``$name`` words given the values the text gives them) and nothing that may run before it
    can change what it runs (:meth:`bash_reader.Reading.plain_before`). None when the source fails as a whole: a
    fetch that is not verified, or a substitution :func:`_substitutions_known` does not take (RDMF2). A
    relative output path follows a `cd` (fix round 2, FDMF6 (a)); a program's name is read in the case the command
    spells it (fix round 3, FD2L1). The code a carrier runs (``bash -c '…'``, ``eval '…'``) is read as a command of
    its own, as the detection variants read it, and its verified fetches count here when the carrier is all the
    command is (:meth:`bash_reader.Reading.runs_only_its_payload`): else what runs around the carrier, or an
    environment it sets (``PATH=/tmp bash -c …``), is not read, and a fetch in its code fails the source."""
    from approval.detection.patterns import _nested_payloads

    text = expand_ansi_c_quotes(source)
    relative = not _CHANGES_DIRECTORY_RE.search(text.translate(_DEQUOTE))
    reading, numeric, verified = read_command(text), {}, collections.Counter()
    if reading is None:
        return None
    carried = reading.runs_only_its_payload()
    for payload, payload_depth in _nested_payloads(text, depth, None):
        if len(payload) < len(text):
            found = _source_verdicts(payload, payload_depth)
            if found is None or (not carried and _fetch_starts(payload, 0, len(payload))):
                return None
            verified += found if carried else collections.Counter()

    def prints_numbers(start: int, end: int) -> bool:
        if (start, end) not in numeric:
            body = reading.resolved_body(start, end)
            numeric[start, end] = body is not None and numeric_output(body, relative)
        return numeric[start, end]

    known = {}
    for start, end in _fetch_starts(text, 0, len(text)):
        if not (text.startswith("$(", start) and reading.substitutions.get(start, (None,))[0] == end and
                prints_numbers(start, end) and reading.plain_before(start, lambda e: prints_numbers(e.start, e.end))):
            return None
        if (key := _fetch_key(text[start + 2:end - 1])) is None:
            return None
        verified[key] += 1
        known[start] = end
    return verified if _substitutions_known(text, reading, known) else None


def _substitutions_known(text: str, reading, known: dict[int, int]) -> bool:
    """Whether every command substitution and backtick of *text*, at any depth, is a verified fetch (*known*) or on
    the closed list of :func:`bash_reader.listed_substitution` (RDMF2): once a command holds a fetch, one in a list,
    a group or a wrapper (`$(true; c''url …)`, `$(command curl …)`) is none the raw reading took. The substitutions
    are those the reader read and those :func:`_scan_shell` finds, which must agree, with heredoc bodies blanked: a
    quoted body runs nothing, and an unquoted one that may run something fails, as does a heredoc the reader did not
    reach."""
    scan = text
    for body_start, body_end, quoted in reading.bodies:
        if not quoted and re.search(r"\$\(|`", text[body_start:body_end]):
            return False
        scan = scan[:body_start] + " " * (body_end - body_start) + scan[body_end:]
    if not reading.complete and "<<" in text[reading.items[-1][0][1] if reading.items else 0:]:
        return False
    found: dict[int, int] = {}

    def walk(start: int, end: int) -> None:
        for kind, i, j, _quote in _scan_shell(scan, start, end, subst="uq", comments=True):
            if kind == "subst":
                found[i] = j
                walk(i + (1 if scan[i] == "`" else 2), j - 1)

    walk(0, len(scan))
    read = [(start, end) for start, (end, _in_function) in reading.substitutions.items()] + list(reading.ticks.items())
    if any(found.setdefault(start, end) != end for start, end in read):
        return False
    return all(known.get(start) == end or listed_substitution(scan, start, end) for start, end in found.items())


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
        # The fetch stage prints into the pipe only: a file it writes may be the capture itself (`-o
        # /proc/$[BASHPID+1]/fd/1`, `2>/proc/…`, `-w '%output{…}'`; fix round 3, FD2MF2).
        if not fetch_writes_no_file(segments[0][0]):
            return False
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
    if (values := _curl_values(words[1:])) is None:
        return False
    urls, outputs, formats = values["--url"], values.get("--output", []), values.get("--write-out", [])
    return (len(urls) == 1 and not re.search(r"[\[\]{}]", urls[0]) and bool(outputs) and bool(formats)
            and all(_plain_output(out, relative) for out in outputs)
            and all(_NUMERIC_WRITE_OUT_RE.fullmatch(fmt) for fmt in formats))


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
