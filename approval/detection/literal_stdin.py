"""Literal text a shell reads from its stdin, for the hardline floor (fork, 2026-12-20).

``echo reboot | sh``, ``printf '%s\\n' reboot | bash -s``, ``sh <<< reboot``, ``echo reboot | at now`` and
``sh < <(echo reboot)`` run ``reboot`` exactly as the plain command does, but the command-position walk reads
``reboot`` as echo's argument. When the text is literal (no expansion or substitution in the producing
command), :func:`literal_stdin_programs` yields it so the hardline floor reads it as a command of its own.
Text computed at run time stays out of reach. Heuristic hardening, not a security boundary.
"""

import bisect
import itertools
import posixpath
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
_PRINTER_RE = re.compile(r"(?<!\S)(?:\S*/)?['\"]?(?:echo|printf)\b", re.IGNORECASE)  # first, or after a wrapper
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
    "fish": frozenset({"-o", "-C", "-d", "-f", "-D", "--init-command", "--debug", "--debug-output", "--profile",
                       "--profile-startup", "--features"}),
}
# Shells whose -s (alone or in a bundle: `-es`, `-xs`) reads the program from stdin, the words after it being
# positional parameters (`bash -s x`, `sh -s -- a b`): every family above but fish, whose -s is something else.
_STDIN_FLAG_SHELLS = frozenset(_SHELL_VALUED_OPTIONS) - {"fish"}
# csh and tcsh read their program from stdin with -s too, so `| csh -s x` is a stdin shell (review S4); they keep
# the plain first-word rule otherwise, and ENV is not theirs.
_S_FLAG_SHELLS = _STDIN_FLAG_SHELLS | {"csh", "tcsh"}
# The startup file a shell runs before its script: BASH_ENV for a non-interactive bash, ENV for an interactive
# sh (and bash in posix mode). Named by an assignment before the program (`BASH_ENV=/dev/stdin bash x.sh`).
_ENV_STARTUP_RE = re.compile(r"(?<![\w$])(?:BASH_)?ENV=")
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


def _reads_stdin_program(argv: list[str], rcfile: bool = True, depth: int = 0) -> bool:
    """Whether *argv* is a shell (or at / batch, or ``source /dev/stdin``) that runs its stdin. With *rcfile*
    False, a stdin ``--rcfile`` / ``--init-file`` does not count: the question is then whether a ``<(…)``
    word after *argv* is the script, and the rcfile reads stdin, not that word. A ``-c`` string whose command
    is itself such a program (``fish -c bash``, ``bash -c 'cd /; sh'``) hands it the same stdin (2026-12-22)."""
    from approval.detection.patterns import _SHELL_NAMES, _bash_exec_payload, _deobfuscate_shell_word_for_detection
    from approval.detection.stdin_programs import is_stdin_path

    if not argv:
        return False
    name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower()
    if name in _QUEUEING:
        return True
    if name in ("source", "."):
        return len(argv) > 1 and is_stdin_path(argv[1])
    if name not in _SHELL_NAMES:
        return False
    # bash's walk decides whether a -c string stands (a fish `--command` with no value is no command: fish refuses
    # it and the stdin reading stays); the shell's own grammar adds the commands it runs (`fish -c ls -c bash`).
    # A command fish -C or nu -e runs is a payload too (`fish -C bash -c true`), though it is no bash -c.
    found, _ = _bash_exec_payload(argv[1:])
    payload = _bash_exec_payload(argv[1:], name)[1]
    # Past the depth cut the payload is not read, and counts as reading stdin (fail closed, review MF3).
    if payload and (depth >= _MAX_PAYLOAD_DEPTH or _payload_reads_stdin(payload, depth + 1)):
        return True
    word = _script_word(argv, rcfile)
    if found and word is not None and argv[word - 1] in _RCFILE_OPTIONS and is_stdin_path(argv[word]):
        return _interactive(argv)  # `bash --rcfile /dev/stdin -i -c CMD`: -i runs the rcfile before CMD
    return not found and (word is None or is_stdin_path(argv[word]))


_MAX_PAYLOAD_DEPTH = 3


def _payload_reads_stdin(payload: str, depth: int) -> bool:
    """Whether a command of *payload* that heads its pipeline (the shell's own stdin reaches it) runs stdin. A
    head that shlex cannot split (bash still may: `sh -s "$(printf '"')"`) counts as reading it when it names a
    program that may (fail closed)."""
    spans = _pipeline_spans(payload)
    return any(span is not None and not (index and spans[index - 1] is not None)
               and _head_reads_stdin(payload, span, depth) for index, span in enumerate(spans))


def _head_reads_stdin(text: str, span: tuple[int, int], depth: int) -> bool:
    """Whether the pipeline head at *span* of *text* runs its stdin (:func:`_payload_reads_stdin`)."""
    stage = text[span[0]:span[1]]
    body, tokens = _payload_head(stage, arm=bool(_ARM_OPENER_RE.match(stage)) and _opens_arm(text, span[0]))
    if tokens is None:
        return bool(_MAY_FEED_SHELL_RE.search(stage))
    return _reads_stdin_program(tokens, True, depth) or _env_reads_stdin(body)


# What may open a payload's pipeline head before its program: a subshell or group, the compound keywords, and a
# case's first pattern (`case x in x) sh;; esac`). After `;;` (or `;&`) a pattern opens the next arm.
_HEAD_OPENER_RE = re.compile(
    r"\s*+(?:\(|\{(?=\s)|(?:if|then|else|elif|do|while|until|!)(?=\s)|case\s++\S++\s++in\s++\(?[^\s()]++\))")
_ARM_OPENER_RE = re.compile(r"\s*+\(?[^\s()]++\)")


def _opens_arm(text: str, start: int) -> bool:
    """Whether a case pattern may open the stage at *start* of *text*: it follows a case's ``in`` or ``;;`` /
    ``;&`` / ``;;&``, with blanks and newlines between (``case x in⏎  x) sh ;;⏎esac``; fix-2 review F2SF4). Only
    a stage that starts with a pattern looks back, over the blank run before it, so the cost stays linear."""
    while start and text[start - 1] in " \t\n":
        start -= 1
    if start >= 2 and text.startswith((";;", ";&"), start - 2):
        return True
    return start >= 2 and text.startswith("in", start - 2) and (start == 2 or text[start - 3] in " \t\n")
_OUTPUT_REDIRECT_RE = re.compile(r">[>|]?")
# An explicit fd 0 for stdin: `sh 0</dev/stdin` is `sh < /dev/stdin` (fix review FSF4).
_FD0_INPUT_RE = re.compile(r"(?<![^\s;&|(])0<(?![<&(])")
# Output redirections that may follow a subshell's `)`: `(sh) 2>&1`. The stage split ends a stage at each `&`, so
# `2>&1` reaches it as `2>`: the file word may be missing.
_REDIRECTS_ONLY_RE = re.compile(r"(?:\s*+\d*+(?:>[>|&]?|&>>?)\s*+[^\s()<>;&|]*+)*+\s*+")


def _payload_head(stage: str, arm: bool = False) -> tuple[str, list[str] | None]:
    """``(body, argv)`` of a payload's pipeline head, read as the top level reads a stage (review SF1): past a
    subshell, group or compound opener (and the subshell's own ``)``), its wrappers, assignments and leading
    redirections peeled (``wrappers._wrapper_prefix_end``), and its output redirections dropped
    (``sh 2>/dev/null``). An input redirection stays: it replaces stdin, and its file reads as the script.
    A ``)`` with no ``(`` before it in the stage closes a subshell an earlier stage opened (``(cd /tmp && sh)``),
    and *arm* (the stage follows ``;;``) lets a case pattern open it. *argv* is None when shlex cannot split the
    head."""
    from approval.detection.patterns import _shell_segment_tokens
    from approval.detection.wrappers import _wrapper_prefix_end

    pos, subshells = 0, 0
    if arm and (opener := _ARM_OPENER_RE.match(stage)):
        pos = opener.end()
    while opener := _HEAD_OPENER_RE.match(stage, pos):
        subshells, pos = subshells + stage.endswith("(", 0, opener.end()), opener.end()
    body = _strip_closers(_FD0_INPUT_RE.sub("<", stage[pos:]).strip(), subshells)
    tokens = _shell_segment_tokens(body, _wrapper_prefix_end(body, 0))
    if tokens is None:
        return body, None
    argv, index = [], 0
    while index < len(tokens):
        if _OUTPUT_REDIRECT_RE.fullmatch(tokens[index]) and not (argv and argv[-1] == "0"):
            if argv and argv[-1].isdigit():
                argv.pop()  # the fd of `2>`
            index += 2  # the operator and its file
            continue
        argv.append(tokens[index])
        index += 1
    return body, argv


def _strip_closers(body: str, subshells: int) -> str:
    """*body* without the ``)`` at its end (output redirections may follow it: ``sh) 2>&1``) of each subshell it
    is in: one per opener of its own stage, and one per ``)`` with no ``(`` for it in *body*, whose ``(`` an
    earlier stage holds."""
    unmatched = body.count(")") - body.count("(")
    while subshells > 0 or unmatched > 0:
        close = body.rfind(")")
        if close < 0 or body[close - 1:close] == "\\" or not _REDIRECTS_ONLY_RE.fullmatch(body, close + 1):
            break
        body = body[:close].rstrip() + body[close + 1:]
        subshells, unmatched = subshells - 1, unmatched - 1
    return body


def _interactive(argv: list[str]) -> bool:
    """Whether a short option bundle among the shell's options (before its script or -c string) holds ``i``."""
    end = _script_word(argv, rcfile=False) or len(argv)
    return any(re.fullmatch(r"-[A-Za-z]*i[A-Za-z]*", word) for word in argv[1:end])


def _script_word(argv: list[str], rcfile: bool = True) -> int | None:
    """Index of the first word after ``argv[0]`` that is not an option, an option's value
    (_SHELL_VALUED_OPTIONS) or a redirection: the script the shell runs. With *rcfile*, a stdin path given to
    ``--rcfile`` / ``--init-file`` is returned instead, so it reads as stdin: under ``-i`` bash runs it before
    the script (``-o`` / ``-O`` values stay skipped: bash rejects ``-o /dev/stdin``).
    With *rcfile*, a ``-s`` bundle (``_S_FLAG_SHELLS``) ends the walk with None: the shell reads stdin and the
    words after it are its arguments. A bundle with two value letters (``-oO pipefail extglob``) takes two words.
    :func:`_decisive_prefix` relies on this walk deciding each index from the words before it."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection
    from approval.detection.stdin_programs import _BASH_SHORT_OPTION_LETTERS, is_stdin_path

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
        if rcfile and word in valued & _RCFILE_OPTIONS and index + 1 < len(argv) and is_stdin_path(argv[index + 1]):
            return index + 1
        if rcfile and name in _S_FLAG_SHELLS and re.fullmatch(r"-[A-Za-z]*s[A-Za-z]*", word):
            return None
        bundle = word[1:2] not in ("-", "") and set(word[1:]) <= _BASH_SHORT_OPTION_LETTERS
        values = 1 if word in valued else sum(f"-{letter}" in valued for letter in word[1:] if letter in "oO") * bundle
        index += 1 + values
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
    spans = _pipeline_spans(command)
    stages = [None if span is None else command[span[0]:span[1]] for span in spans]
    groups = None
    for (left, right), (_, right_span) in zip(itertools.pairwise(stages), itertools.pairwise(spans)):
        if left is None or right is None or not _PRINTER_RE.search(left) or _expands(left):
            continue
        if opens := _GROUP_OPEN_RE.match(right):
            groups = _GroupHeads(command, spans) if groups is None else groups
            if groups.redirected(right_span):
                continue
        if not (_MAY_FEED_SHELL_RE.search(right) and reads_stdin_stage(right)):
            if not opens or not groups.feeds(right_span):
                continue
        if text := _printed(argv(left)):
            yield text
    for stage in stages:
        if stage is None or "<" not in stage or _expands(stage):
            continue
        for reading in filter(None, (stage, fd_stdin_stage(stage))):
            yield from _redirected_stdin_texts(reading, argv)


# A compound command that a pipe feeds as a whole: a subshell, a brace group, a case, an if or a loop (not `((`,
# arithmetic; fix-2 review F2SF4: the pipe feeds every pipeline head in its body).
_GROUP_OPEN_RE = re.compile(r"\s*+(?:\((?!\()|\{(?=\s)|(?:case|if|for|while|until|select)(?=\s))")
_GROUP_CLOSERS = {"{": "}", "case": "esac", "if": "fi", "for": "done", "select": "done", "while": "done",
                  "until": "done"}
_GROUP_WORD_RE = re.compile(r"(?:\{|\}|case|esac|if|fi|for|select|while|until|done)(?=[\s;&|()]|\Z)")
# Reserved words after which a command starts: the word after them is at a command position too.
_LEADER_RE = re.compile(r"(?:then|else|elif|do|time|!)(?=[\s;&|()]|\Z)")
_IN_RE = re.compile(r"in(?=[\s;&|()]|\Z)")
_ESAC_RE = re.compile(r"esac(?=[\s;&|()]|\Z)")
# One redirection after a group's closer, and whether it replaces the group's stdin: `< file`, `0<file`, `<> f`,
# `0<&3`, `<&-` (fix-3 review F3N1). A here-document, a here-string and `< <(…)` are left fed (read elsewhere).
_REDIRECTION_RE = re.compile(r"\s*+(\d*+)(&>>?|>>?\|?|>&|<&|<>|<(?![<(]))\s*+([^\s;&|()<>]++)")


class _GroupHeads:
    """Whether a subshell, brace group, case, if or loop of *command* that a pipe feeds runs a program that reads
    the group's stdin. The stage split cuts ``| (cd /tmp && sh)`` and ``| { cd /tmp && sh; }`` into stages the pipe
    does not join, though every pipeline head in the group reads what the pipe feeds (item 29). Each head is read
    once, as a ``-c`` payload's head is, and each group's ends are found in one pass, so nested groups cost what
    one does."""

    def __init__(self, command: str, spans: list):
        self.command, self.ends = command, _group_ends(command)
        self.starts, reads = [], []
        for index, span in enumerate(spans):
            if span is not None and (index == 0 or spans[index - 1] is None):
                self.starts.append(span[0])
                reads.append(_head_reads_stdin(command, span, 1))
        self.counts = list(itertools.accumulate(reads, initial=0))

    def redirected(self, span: tuple[int, int]) -> bool:
        """Whether redirections after the closer of the group at *span* give it a stdin other than the pipe."""
        end = self.ends.get(len(self.command) - len(self.command[span[0]:].lstrip()))
        return end is not None and _stdin_redirected(self.command, end)

    def feeds(self, span: tuple[int, int]) -> bool:
        if not _GROUP_OPEN_RE.match(self.command, span[0]):
            return False
        first = len(self.command) - len(self.command[span[0]:].lstrip())
        end = self.ends.get(first)
        if end is None:
            return False
        # The group's first stage, up to its closer: what follows it is read by redirected() (`(sh) < /dev/stdin`)
        if _head_reads_stdin(self.command, (first, min(span[1], end)), 1):
            return True
        low, high = bisect.bisect_right(self.starts, first), bisect.bisect_left(self.starts, end)
        return self.counts[high] > self.counts[low]


def _stdin_redirected(command: str, end: int) -> bool:
    """Whether the redirections after a group's closer at *end* give the group a stdin other than the pipe. The
    whole run is followed in order, the last one winning, with the set of fds that are the pipe: fd 0 at first,
    then any fd copied from one of them (``3<&0``) or opened on ``/dev/stdin``, ``/dev/fd/N`` or
    ``/proc/self/fd/N`` while N is the pipe (fix-4 review F4MF2). Only an input redirection takes fd 0 off the pipe
    (``0>`` is left fed), and a target the shell expands, or a redirection this does not read, leaves it fed."""
    pipe = {0}
    while redirection := _REDIRECTION_RE.match(command, end):
        fd, operator, target = redirection.groups()
        end = redirection.end()
        moved = target.removesuffix("-")
        copies = operator in ("<&", ">&") and (moved.isdigit() or target == "-")
        if operator[0] == "&" or (operator == ">&" and not fd and not copies):  # `&>file`, `>&file`
            fds = (1, 2)
        else:
            fds = (int(fd) if fd else 0 if operator[0] == "<" else 1,)
        is_pipe = (moved.isdigit() and int(moved) in pipe) if copies else _target_is_pipe(target, pipe)
        for number in fds:
            if is_pipe is not False:  # the pipe, or a target that may be it
                pipe.add(number)
            elif number != 0 or operator[0] == "<":
                pipe.discard(number)
        if copies and moved.isdigit() and target.endswith("-"):  # `<&3-` moves fd 3
            pipe.discard(int(moved))
    return 0 not in pipe and not _UNREAD_INPUT_RE.match(command, end)


_UNREAD_INPUT_RE = re.compile(r"\s*+\d*+<")  # a here-document, a here-string or `< <(…)`
_PIPE_PATH_RE = re.compile(r"/+(?:dev/+stdin|dev/+fd/+(\d+)|proc/+(?:self|thread-self)/+fd/+(\d+))")


def _target_is_pipe(target: str, pipe: set) -> bool | None:
    """Whether a file a redirection opens is one of the *pipe* fds: None when the shell expands the word, or its
    quotes do not close (fail closed)."""
    word = re.sub(r"""['"\\]""", "", target)
    if re.search(r"[$`*?\[]", word) or target.count('"') % 2 or target.count("'") % 2:
        return None
    path = _PIPE_PATH_RE.fullmatch(posixpath.normpath(word))
    return path is not None and int(path[1] or path[2] or 0) in pipe


def _group_ends(command: str) -> dict[int, int]:
    """Offset of each ``(``, ``{``, ``case``, ``if`` and loop of *command* -> the end of the ``)``, ``}``,
    ``esac``, ``fi`` or ``done`` that closes it, in one pass. Quotes and substitutions are skipped. A word is a
    keyword only at a command position, the first word of a command or the word after a reserved word that
    starts one (``echo case`` opens nothing, ``echo }`` closes nothing; fix-2 review F2SF3). A case's subject, and
    each pattern list (after ``in``, ``;;``, ``;&`` or ``;;&``, across blanks and newlines, up to its ``)``), is
    no command position: a pattern opens and closes nothing, and only an ``esac`` in a pattern's place ends the
    case (``if) …``; fix-3 review F3SF2)."""
    from approval.detection.parser_budget import _scan_shell

    opened: list[tuple[int, str]] = []
    ends: dict[int, int] = {}
    at_word, command_position = True, True
    # In a case: "subject", "in" (its `in` is next) or "pattern" (a pattern list); `seen`: the list has a word.
    case, seen, skip = None, False, 0
    for kind, i, j, quote in _scan_shell(command, subst="uq", comments=True):
        if i < skip:
            continue
        char = command[i] if kind == "char" and quote is None else ""
        if case == "pattern":
            if char == ")":
                case, at_word, command_position = None, True, True
            elif kind == "comment" or (char and char in " \t\n|("):
                at_word, seen = True, seen or char == "("
            elif at_word and not seen and (closer := _ESAC_RE.match(command, i)):
                ends[opened.pop()[0]] = skip = closer.end()
                case, at_word, command_position = None, False, False
            else:
                at_word, seen = False, True
            continue
        if case and at_word and not (char and char in " \t\n"):
            if case == "in" and (word := _IN_RE.match(command, i)):
                case, seen, skip = "pattern", False, word.end()
                continue
            case = "in" if case == "subject" else None
        if char and char in " \t\n;&|()":
            if char == "(":
                opened.append((i, ")"))
            elif char == ")" and opened and opened[-1][1] == ")":
                ends[opened.pop()[0]] = j
            elif command.startswith((";;", ";&"), i) and opened and opened[-1][1] == "esac":
                case, seen, skip = "pattern", False, i + 3 if command.startswith(";;&", i) else i + 2
            at_word, command_position = True, command_position or char not in " \t"
            continue
        word = _GROUP_WORD_RE.match(command, i) if char and at_word and command_position else None
        leads = word is None and char and at_word and command_position and _LEADER_RE.match(command, i)
        # The rest of a word keeps what its first character set (`then`, `do`: a command starts after them).
        at_word, command_position = False, bool(leads) if at_word else command_position
        if word is None:
            continue
        command_position = word.group() not in ("case", "for", "select")  # a subject or a name follows them
        case = "subject" if word.group() == "case" else case
        if word.group() in _GROUP_CLOSERS:
            opened.append((i, _GROUP_CLOSERS[word.group()]))
        elif opened and opened[-1][1] == word.group():
            ends[opened.pop()[0]] = word.end()
    return ends


def _redirected_stdin_texts(stage: str, argv):
    """The literal text a here-string or a printing process substitution in *stage* hands a shell."""
    tokens = argv(stage) if "<<<" in stage else []
    if "<<<" in tokens and (_reads_stdin_program(tokens[:tokens.index("<<<")])
                            or _env_reads_stdin(stage[:stage.index("<<<")])):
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
        stdin = match.group() != "<("
        if end is not None and (text := _printed(argv(stage[match.end():end]))) \
                and (heads.feeds(match.start(), rcfile=stdin) or (stdin and _env_reads_stdin(stage[:match.start()]))):
            yield text


def reads_stdin_stage(segment: str, rcfile: bool = True) -> bool:
    """:func:`_reads_stdin_program` for the head of the command *segment*, read as a payload's head is
    (:func:`_payload_head`: past a subshell or group opener, wrappers peeled, output redirections dropped, so
    ``| sh 2>&1`` and ``| (sh)`` read stdin; item 29), or a stdin startup file named by an assignment before it
    (:func:`_env_reads_stdin`)."""
    body, argv = _payload_head(segment)
    return _reads_stdin_program(argv or [], rcfile) or _env_reads_stdin(body)


def _env_reads_stdin(segment: str) -> bool:
    """``BASH_ENV=/dev/stdin bash x.sh``, ``env BASH_ENV=/dev/stdin bash x.sh``, ``ENV=/dev/stdin sh -i x.sh``:
    the startup file a shell runs before its script is stdin (fix review 7 S2). BASH_ENV counts for bash (and
    sh, bash on many systems), ENV for an interactive shell of the sh families."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _shell_segment_tokens
    from approval.detection.stdin_programs import is_stdin_path
    from approval.detection.wrappers import _wrapper_prefix_end

    if not _ENV_STARTUP_RE.search(segment):
        return False
    segment = segment.strip()
    program = _wrapper_prefix_end(segment, 0)
    argv = _shell_segment_tokens(segment, program) or []
    if not argv:
        return False
    name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower()
    startup = dict(word.partition("=")[::2] for word in _shell_segment_tokens(segment[:program], 0) or []
                   if "=" in word)
    if name in ("bash", "rbash", "sh") and is_stdin_path(startup.get("BASH_ENV", "")):
        return True
    return name in _STDIN_FLAG_SHELLS and is_stdin_path(startup.get("ENV", "")) and _interactive(argv)


def fd_stdin_stage(stage: str) -> str | None:
    """*stage* with a process substitution opened on fd N moved to stdin when the shell reads fd N
    (``--rcfile /dev/fd/3``, ``bash /dev/fd/3``, ``<&3``; fix review 7 S4): ``bash --rcfile /dev/fd/3 -i x.sh
    3< <(…)`` reads as ``bash --rcfile /dev/stdin -i x.sh < <(…)``. None when it has no such pair."""
    from approval.detection.stdin_programs import _FD_PROCSUB_RE

    for match in _FD_PROCSUB_RE.finditer(stage):
        fd = match.group(1)
        reads = re.compile(rf"(?<![\w/])(?:/dev/fd/{fd}|/proc/(?:self|thread-self)/fd/{fd})(?![\w/])|<&\s*{fd}(?!\d)")
        if reads.search(stage, 0, match.start()):
            head = reads.sub(lambda m: "" if m.group().startswith("<") else "/dev/stdin", stage[:match.start()])
            return f"{head}< <({stage[match.end():]}"
    return None


def _expands(text: str) -> bool:
    """Whether *text* holds a ``$`` or backtick the shell expands; one inside single quotes is literal text
    (``printf '%s' '$(sudo -ll reboot)' | bash`` prints it as written)."""
    from approval.detection.parser_budget import _scan_shell

    if not _EXPANSION_RE.search(text):
        return False
    if "'" not in text:
        return True
    return any(kind != "esc" and quote != "'" and text[i] in "$`" for kind, i, _, quote in _scan_shell(text))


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
    return [None if span is None else command[span[0]:span[1]] for span in _pipeline_spans(command)]


def _pipeline_spans(command: str) -> list[tuple[int, int] | None]:
    """:func:`_pipeline_stages` as ``(start, end)`` offsets into *command*."""
    from approval.detection.parser_budget import _scan_shell

    spans: list[tuple[int, int] | None] = []
    start = 0
    for kind, i, j, quote in _scan_shell(command, comments=True):
        if kind == "comment" or (kind == "char" and quote is None and command[i] in ";&|\n"):
            spans.append((start, i))
            single_pipe = command[i] == "|" and command[i + 1:i + 2] != "|" and command[i - 1:i] != "|"
            if not single_pipe:
                spans.append(None)
            start = j
    spans.append((start, len(command)))
    return spans
