"""Conservative heredoc masking for shell-command scanners ('&' guard, blocked-command checks,
cron lifecycle_guard) that false-positive on heredoc *bodies*. Stripping every body is unsafe the
other way (a fake ``<<`` in quotes can swallow an operator; unquoted bodies expand; ``bash <<'EOF'``
executes), so a body is masked ONLY when every delimiter is quoted, every heredoc has an exact
terminator line, the simple command that owns the heredoc (after env assignments, bare ``env`` and
value-only wrappers like ``timeout 600``) is an allowlisted non-shell interpreter, nothing but pipes
follows the heredoc on its line, and every command those pipes feed is a known text filter named
bare (``| grep``, never ``| bash`` or ``| ./grep``). Any ``;``/``&&``/``||``/``&`` after the heredoc
keeps it visible, since a later command may run what the first one wrote (``cat > f; bash "$f"``).
Otherwise the body is left untouched: a false positive is acceptable, hiding shell syntax from a
guard is not.
Masked bodies keep their newline count (re.MULTILINE)."""

from __future__ import annotations

import bisect
import re
import shlex

# Non-shell interpreters whose quoted heredoc bodies are data for THAT interpreter; optional
# VAR=... assignments, ``env`` and a path prefix allowed. Narrow on purpose: unmatched = visible.
# ``python``/``osascript`` bodies are code, not data (``os.system``/``do shell script`` reach a
# shell at runtime), so they are masked for UX-grade scanners only: a security guard scanning for
# forbidden substrings must pass ``mask_code_consumers=False`` or the payload hides in the blanked
# body (#127698).
# Wrappers that run their argument tail and take only numeric/flag operands, so no option can
# smuggle in a command string (unlike ``env -S`` / ``su -c`` / ``sudo -s``): ``timeout 600 python3``
# still hands the heredoc to python3. A subset of lifecycle_guard's ``_TRANSPARENT_COMMAND_PREFIXES``.
_VALUE_ONLY_WRAPPER_NAMES = (
    r"timeout(?:\s+(?:-[sk]\s*[\w.]+|--(?:signal|kill-after)=[\w.]+|--?[a-z][-a-z]*))*"
    r"\s+\d+(?:\.\d+)?[smhd]?"
    r"|nice(?:\s+-n\s*-?\d+|\s+-\d+)?|nohup|stdbuf(?:\s+-[ioe]\s*[0-9LKMG]+)*"
    r"|ionice(?:\s+-[cn]\s*\d+)*")
_VALUE_ONLY_WRAPPERS = rf"(?:(?:[A-Za-z0-9_./-]+/)?(?:{_VALUE_ONLY_WRAPPER_NAMES})\s+)*"
_CONSUMER_PREFIX = (r"^\s*(?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:env\s+)?" + _VALUE_ONLY_WRAPPERS
                    + r"(?:[A-Za-z0-9_./-]+/)?")
_INERT_HEREDOC_CONSUMER_RE = re.compile(
    _CONSUMER_PREFIX + r"(?:python(?:3(?:\.\d+)*)?|osascript|cat)(?=\s|$)", re.IGNORECASE)
_STRICT_INERT_HEREDOC_CONSUMER_RE = re.compile(_CONSUMER_PREFIX + r"cat(?=\s|$)", re.IGNORECASE)
# Commands a heredoc owner's stdout may be piped into without the body reaching a shell: they
# print or count text and have no option that runs a command. Anything else downstream (``| bash``,
# ``| xargs sh``, ``| tee run.sh``) keeps the body visible; so do ``sort --compress-program=sh``,
# ``rg --pre CMD`` and the ``!cmd`` escapes of ``less``/``more``, which is why those are not listed.
# Bare names only: a path-qualified ``./grep`` is whatever that file is.
_PIPE_FILTER_RE = re.compile(r"^\s*(?:grep|egrep|fgrep|head|tail|uniq|wc|cut|tr|column|jq|cat)(?=\s|$)")
# The subset whose body is pure data (written out, never interpreted): `cat` only.
_DATA_HEREDOC_CONSUMER_RE = _STRICT_INERT_HEREDOC_CONSUMER_RE


def _span_end(command: str, cursor: int, closer: str) -> int:
    """Index just past the backslash-aware span opened at ``cursor``."""
    end = cursor + 1
    while end < len(command):
        if command[end] == closer:
            return end + 1
        end += 2 if command[end] == "\\" and end + 1 < len(command) else 1
    return end


def _mask_simple_quotes(command: str) -> str:
    """Blank inert quoted spans; keep ``$(``/backtick-bearing ones visible."""
    result = []
    cursor = 0
    while cursor < len(command):
        char = command[cursor]
        if char in "'\"":  # single quotes have no escapes; double quotes are backslash-aware
            end = (command.find("'", cursor + 1) + 1 if char == "'"
                   else _span_end(command, cursor, '"'))
            segment = command[cursor:end]
            if not segment.endswith(char):
                result.append(command[cursor:])
                break
            keep = char == '"' and ("$(" in segment or "`" in segment)
            result.append(segment if keep else char * 2)
            cursor = end
        elif char == "`":
            end = _span_end(command, cursor, "`")
            result.append(command[cursor:end])
            cursor = end
        else:
            result.append(char)
            cursor += 1
    return "".join(result)


def _parse_heredoc_operator(command: str, index: int):
    """Parse one ``<<`` opener -> ``(end_index, delimiter, strip_tabs, quoted)`` or None."""
    if not command.startswith("<<", index) or command.startswith("<<<", index):
        return None
    strip_tabs = command.startswith("-", index + 2)
    cursor = index + 3 if strip_tabs else index + 2
    while cursor < len(command) and command[cursor] in " \t":
        cursor += 1
    if cursor >= len(command) or command[cursor] in "\r\n":
        return None
    delimiter: list[str] = []
    quoted = False
    while cursor < len(command) and not (command[cursor].isspace() or command[cursor] in ";&|<>()"):
        char = command[cursor]
        if char == "$":  # ``$'E'`` / ``$"E"``: bash ends at ``E``, not ``$E`` — never guess, mask nothing
            return None
        if char == "\\":  # backslash-escaped char: quoted, literal
            if cursor + 1 >= len(command) or command[cursor + 1] in "\r\n":
                return None
            quoted = True
            delimiter.append(command[cursor + 1])
            cursor += 2
        elif char in "'\"":
            quoted = True
            cursor += 1
            while cursor < len(command) and command[cursor] != char:
                current = command[cursor]
                if current in "\r\n":
                    return None
                if char == '"' and current == "\\":
                    if cursor + 1 >= len(command):
                        return None
                    if command[cursor + 1] in '$`"\\\n':  # else backslash is literal in dquotes
                        cursor += 1
                        current = command[cursor]
                delimiter.append(current)
                cursor += 1
            if cursor >= len(command):  # unterminated quote
                return None
            cursor += 1
        else:
            delimiter.append(char)
            cursor += 1
    if not delimiter and not quoted:
        return None
    return cursor, "".join(delimiter), strip_tabs, quoted


def _is_fd_redirect_ampersand(command: str, index: int) -> bool:
    """Return whether ``&`` at ``index`` belongs to ``>&``/``<&``/``&>`` redirection."""
    before = command[index - 1] if index else ""
    after = command[index + 1] if index + 1 < len(command) else ""
    return before in "<>" or after == ">"


def _scan_heredoc_command_unit(command: str, start: int):
    """Scan one logical command.

    Return ``(end, specs, unknown_operator, operators, owner_start)``: each spec is
    ``(delimiter, strip_tabs, quoted, opener_index)``; ``operators`` lists every unquoted
    ``(index, operator)`` (``;``, ``|``, ``|&``, ``||``, ``&``, ``&&``) so a caller can find the
    simple command that owns each heredoc and the pipeline its output feeds. ``owner_start`` is
    where the simple command owning the FIRST heredoc begins.
    """
    cursor = start
    quote = None
    comment = False
    specs = []
    unknown_operator = False
    operators: list[tuple[int, str]] = []
    owner_start = start
    while cursor < len(command):
        char = command[cursor]
        if char == "\n" and (comment or quote is None):
            break
        # Backslash escapes (incl. line continuations) outside single quotes skip the next char.
        escaped = char == "\\" and quote != "'" and not comment and cursor + 1 < len(command)
        if comment or quote is not None or escaped:
            if char == quote:
                quote = None
            cursor += 2 if escaped else 1
        elif char in "'\"`":
            quote = char
            cursor += 1
        elif char == "#" and (cursor == start or command[cursor - 1].isspace()
                              or command[cursor - 1] in ";&|()"):
            comment = True
            cursor += 1
        elif command.startswith("<<<", cursor):
            cursor += 3
        elif command.startswith("<<", cursor):
            parsed = _parse_heredoc_operator(command, cursor)
            if parsed is None:
                unknown_operator = True
                cursor += 2
            else:
                opener_index = cursor
                cursor, delimiter, strip_tabs, quoted = parsed
                specs.append((delimiter, strip_tabs, quoted, opener_index))
        elif char in ";|&" and not (char == "&" and _is_fd_redirect_ampersand(command, cursor)):
            pair = command[cursor:cursor + 2]
            operator = pair if pair in ("||", "|&", "&&") else char
            operators.append((cursor, operator))
            cursor += len(operator)
            if not specs:
                owner_start = cursor
        else:
            cursor += 1
    return cursor, specs, unknown_operator, operators, owner_start


def _heredoc_feeds_only_inert_owner(
        command: str, start: int, end: int, first_opener: int,
        operators: list[tuple[int, str]], consumer_re: re.Pattern) -> bool:
    """Whether the simple command owning the line's first heredoc is an allowlisted consumer and
    everything after it on the line is ``|``-piped text filters. One pass over the operators."""
    before = [i + len(op) for i, op in operators if i < first_opener]
    after = [(i, op) for i, op in operators if i > first_opener]
    if any(op not in ("|", "|&") for _i, op in after):
        return False
    bounds = [i for i, _op in after] + [end]
    if not consumer_re.search(_mask_simple_quotes(command[before[-1] if before else start:bounds[0]])):
        return False
    return all(_PIPE_FILTER_RE.search(_mask_simple_quotes(command[i + len(op):bounds[k + 1]]))
               for k, (i, op) in enumerate(after))


def _find_heredoc_close(
        command: str, body_start: int, delimiter: str, strip_tabs: bool, *, joins_continuations: bool = False,
) -> int | None:
    """Return the position after an exact shell heredoc terminator line. With *joins_continuations*
    (an unquoted delimiter), a line ending in an odd run of backslashes is joined to the next one
    before the comparison, as bash does: `x\\` then `EOF` is the body line `xEOF`."""
    cursor, line = body_start, ""
    while True:
        newline = command.find("\n", cursor)
        after = len(command) if newline == -1 else newline + 1
        line += command[cursor:after].removesuffix("\n").removesuffix("\r")
        cursor = after
        if joins_continuations and newline != -1 and (len(line) - len(line.rstrip("\\"))) % 2:
            line = line[:-1]
            continue
        candidate = line.lstrip("\t") if strip_tabs else line
        if candidate == delimiter:
            return after
        if newline == -1:
            return None
        line = ""


def iter_heredoc_bodies(command: str):
    """Yield ``(command_unit, body)`` per command line that opens heredocs, quoted or not.

    ``command_unit`` is the opener line from its owning simple command onward (so its redirects
    are visible); ``body`` joins that line's heredoc bodies without terminator lines. Stops at the
    first unparsable or unterminated heredoc: callers use this to scan MORE text, never less.
    """
    if "<<" not in command:
        return
    command_start = 0
    while command_start < len(command):
        command_end, specs, unknown_operator, _post, owner_start = _scan_heredoc_command_unit(
            command, command_start)
        if unknown_operator:
            return
        if not specs:
            command_start = command_end + 1
            continue
        body_cursor = command_end + 1
        bodies: list[str] = []
        for delimiter, strip_tabs, _quoted, _opener in specs:
            close_end = _find_heredoc_close(command, body_cursor, delimiter, strip_tabs)
            if close_end is None:
                return
            terminator_start = command.rfind("\n", body_cursor, close_end - 1) + 1
            bodies.append(command[body_cursor:max(body_cursor, terminator_start)])
            body_cursor = close_end
        yield command[owner_start:command_end], "".join(bodies)
        command_start = body_cursor


def heredoc_body_spans(command: str) -> list[tuple[int, int]] | None:
    """``(start, end)`` of every heredoc body, quoted delimiter or not, without its terminator line.
    ``None`` when an opener cannot be parsed or a body is unterminated: the caller cannot tell the
    command's words from body text then."""
    spans: list[tuple[int, int]] = []
    command_start = 0 if "<<" in command else len(command)
    while command_start < len(command):
        command_end, specs, unknown_operator, _operators, _owner = _scan_heredoc_command_unit(command, command_start)
        if unknown_operator:
            return None
        body_cursor = command_end + 1
        for delimiter, strip_tabs, quoted, _opener in specs:
            close_end = _find_heredoc_close(command, body_cursor, delimiter, strip_tabs, joins_continuations=not quoted)
            if close_end is None:
                return None
            spans.append((body_cursor, max(body_cursor, command.rfind("\n", body_cursor, close_end - 1) + 1)))
            body_cursor = close_end
        command_start = body_cursor if specs else command_end + 1
    return spans


def _inert_heredoc_body_ranges(
        command: str, consumer_re: re.Pattern = _INERT_HEREDOC_CONSUMER_RE) -> list[tuple[int, int]]:
    """``(start, end)`` of every provably inert body incl. its terminator line (see module
    docstring); empty when any ``<<`` is unknown or unterminated, so nothing is masked."""
    # Runs on every terminal call: skip the state machine when no '<<' exists; stop past the last.
    if "<<" not in command:
        return []
    last_opener_index = command.rfind("<<")
    ranges: list[tuple[int, int]] = []
    command_start = 0
    while command_start <= last_opener_index:
        command_end, specs, unknown_operator, operators, _owner_start = _scan_heredoc_command_unit(
            command, command_start)
        if unknown_operator:
            return []
        if not specs:
            if command_end >= len(command):
                break
            command_start = command_end + 1
            continue
        if command_end >= len(command):
            return []  # opener with no body line: unterminated — leave visible
        body_cursor = command_end + 1
        body_ranges: list[tuple[int, int, int]] = []
        for delimiter, strip_tabs, _quoted, opener_index in specs:
            close_end = _find_heredoc_close(command, body_cursor, delimiter, strip_tabs)
            if close_end is None:
                return []  # unterminated
            body_ranges.append((body_cursor, close_end, opener_index))
            body_cursor = close_end
        masked_opener = _mask_simple_quotes(command[command_start:command_end])
        if all(quoted for _delimiter, _strip_tabs, quoted, _opener in specs) and not any(
            marker in masked_opener for marker in ("$(", "`", "<(", ">(", "(", ")", "{", "}")
        ):
            if _heredoc_feeds_only_inert_owner(command, command_start, command_end, specs[0][3], operators, consumer_re):
                ranges.extend((body_start, body_end) for body_start, body_end, _opener in body_ranges)
        command_start = body_cursor
    return ranges


def _replace_ranges(command: str, ranges: list[tuple[int, int]], keep_newlines: bool) -> str:
    # Single-pass rebuild (ranges are sorted and non-overlapping).
    parts: list[str] = []
    previous = 0
    for start, end in ranges:
        parts += [command[previous:start], "\n" * command.count("\n", start, end) if keep_newlines else ""]
        previous = end
    return "".join(parts) + command[previous:]


def strip_inert_heredoc_bodies(command: str, *, mask_code_consumers: bool = True) -> str:
    """Mask heredoc bodies that are provably inert data (see module docstring).

    ``mask_code_consumers=False`` also leaves bodies owned by code-bearing interpreters
    (``python``, ``osascript``) visible: their payload executes at runtime, so a scanner that
    looks for forbidden substrings must not have them blanked (#127698).
    """
    consumer_re = _INERT_HEREDOC_CONSUMER_RE if mask_code_consumers else _STRICT_INERT_HEREDOC_CONSUMER_RE
    return _replace_ranges(command, _inert_heredoc_body_ranges(command, consumer_re), keep_newlines=True)


def mask_heredoc_bodies_for_shell_scan(command: str, *, code_consumers: bool) -> str:
    """Drop provably inert heredoc bodies and their terminator lines for the approval scanners
    (same rule as ``strip_inert_heredoc_bodies``). ``code_consumers=False`` drops only bodies a
    data consumer (``cat``) writes out, which may replace the raw command; ``True`` also drops
    python/osascript bodies, which are code, so that copy may only be scanned IN ADDITION to the
    raw one. Removed, not blanked: long whitespace runs make ``\\s*`` command-position prefixes
    backtrack quadratically.
    """
    consumer_re = _INERT_HEREDOC_CONSUMER_RE if code_consumers else _DATA_HEREDOC_CONSUMER_RE
    # The terminator line stays: an opener left without it pairs with a later heredoc's terminator
    # and hides the commands in between from the command-start scan.
    bodies = [(start, max(start, command.rfind("\n", start, end - 1) + 1))
              for start, end in _inert_heredoc_body_ranges(command, consumer_re)]
    return _replace_ranges(command, bodies, keep_newlines=False)


# Programs that print, count or store a heredoc body and run nothing in it (hardening round 3 group (d), item 5):
# no option of theirs runs a command (`sort --compress-program` does, so sort is not here). The program and its
# wrappers are named bare or in /bin or /usr/bin, and no assignment comes first: `./cat` is whatever that file is,
# and `PATH=/tmp/x cat` runs /tmp/x/cat (fix round 2, FDMF4 (c)).
_SYSTEM_DIR = r"(?:(?:/usr)?/bin/)?"
_DATA_OWNER_RE = re.compile(
    rf"^\s*(?:env\s+)?(?:{_SYSTEM_DIR}(?:{_VALUE_ONLY_WRAPPER_NAMES})\s+)*{_SYSTEM_DIR}"
    r"(?:cat|tee|grep|egrep|fgrep|head|tail|wc|uniq|cut|tr|nl)(?=\s|$)")
# Every redirection of the owner (fix round 1 DMF3 (a)): an fd copy (`>&3`, `>&FILE`), `<>` and a here-string keep
# the body visible; a heredoc's own `<<` and an input file pass; a write needs a plain data file.
_REDIRECTION_RE = re.compile(r"(&|\d*)(<<<|<<-?|<>|<&|>&|>>|>\||>|<)\s*([^\s;&|<>()]*)")
_TEE_ARGS_RE = re.compile(r"(?<![\w./-])tee((?:\s+[^\s;&|<>]+)*)")
_PLAIN_PATH_RE = re.compile(r"[\w./~+,-]+")
# A written file that something runs later without this command naming it: a script, a shell's startup file, a
# dotfile, a program, hook or service directory (`cat >> ~/.bashrc <<'EOF'` stores code), and a path that is no
# file (`/dev/stdout`, `/dev/fd/3`, `/proc/self/fd/3`; `/dev/null` and bash's `/dev/tcp/…` pass). A `*.d/` directory
# and a completion directory hold files a shell sources (`~/.bashrc.d/*`, bash-completion's per-command files; fix
# round 2, FDMF4 (b)).
_CODE_FILE_RE = re.compile(
    r"\.(?:sh|bash|zsh|ksh|fish|py|pl|rb|js|mjs|ts|php|lua|r|ps1|service|timer)$|(?:rc|profile|login|logout|environment)$"
    r"|(?:^|/)\.[^/]*$|\$|cron|systemd|/bin/|/etc/|autostart"
    r"|(?:^|/)[^/]*\.d/|(?:^|/)(?:bash-completion|bash_completion|completions|site-functions|\.zfunc)/"
    r"|(?:^|/)(?:hooks|\.husky|\.githooks|s?bin|scripts)/|(?:^|/)(?:pre|post)-[\w-]+$"
    r"|(?:^|/)(?:commit-msg|prepare-commit-msg|applypatch-msg|update|fsmonitor-watchman|push-to-checkout"
    r"|reference-transaction|sendemail-validate)$|^/(?:proc|sys)/|^/dev/(?!null$|tcp/|udp/)", re.IGNORECASE)
# Text before the owner that may read the body or redirect its output (DMF3 (b)): a redirection (`exec > >(sh)`, a
# fifo's reader), a group, a subshell, a function, a substitution left open, a background job, and the builtins that
# change what runs later or where (`trap`, `cd`, a compound command around the owner).
_PREFIX_SYNTAX = ("<", ">", "(", ")", "{", "}", "`")
# The only commands that may come before a data owner (fix round 2, FDMF4 (a)): they print, make or remove files
# and start nothing later. Any other (`at`, `tmux new -d`, `systemd-run`, `setsid -f`, `hash -p /bin/sh cat`, an
# assignment such as `PATH=/tmp/x`, `printf -v`) may run a written file later or change what the owner runs.
_PLAIN_PREFIX_COMMANDS = frozenset({"mkdir", "echo", "touch", "rm", "ls", "true", ":"})
_SET_OPTION_RE = re.compile(r"[-+][euxo]+|pipefail|errexit|nounset|xtrace")
_COMMAND_PIECE_RE = re.compile(r"[^;&|\n]+")
_PREFIX_WORD_RE = re.compile(
    r"(?<![\w./-])(?:exec|eval|trap|source|mkfifo|mknod|coproc|function|alias|ln|cd|pushd|popd|if|then|else|elif|fi"
    r"|for|while|until|do|done|case|esac|select)(?![\w./-])|(?<![^;&|\n])\s*\.(?=\s)|(?<![&>])&(?![&>])")
# Later text that may reach a written file without naming it (DMF3 (d)): a glob, a variable, braces, and the
# programs that walk, copy or source files. Quotes and escapes are removed before the name check (`sh a"."txt`).
_LATER_SYNTAX = ("*", "?", "[", "$", "`", "{", "}")
_DEQUOTE = str.maketrans("", "", "'\"\\")
_LATER_WORD_RE = re.compile(
    r"(?<![\w./-])(?:xargs|find|parallel|run-parts|cp|mv|rsync|install|ln|tar|source|eval|exec)(?![\w./-])"
    r"|(?<![^;&|\n])\s*\.(?=\s)")


def _write_targets(owner: str) -> list[str] | None:
    """The files the owner's redirections and tee's arguments write, or None when one is no plain data file."""
    targets = []
    for match in _REDIRECTION_RE.finditer(_mask_simple_quotes(owner)):
        fd, operator, word = match.groups()
        if operator in ("<<", "<<-", "<"):
            continue
        if operator in ("<<<", "<>", "<&", ">&") or (fd == "&" and operator not in (">", ">>")):
            return None
        targets.append(word)
    targets += [word for match in _TEE_ARGS_RE.finditer(owner) for word in match.group(1).split()
                if not word.startswith("-")]
    if not all(_PLAIN_PATH_RE.fullmatch(target) and not _CODE_FILE_RE.search(target) for target in targets):
        return None
    return targets


def one_command_substitution(word: str) -> bool:
    """Whether *word* is one ``$(…)`` (or backtick) substitution whose body is a single simple command: no list, pipe,
    background job, line break or nested substitution (fix round 1 DMF4: ``$(curl … -o /tmp/a; sh /tmp/a)`` runs
    the file it fetched)."""
    body = substitution_body(word)
    if body is None:
        return False
    masked = _mask_simple_quotes(body.lstrip())  # a detection variant breaks the line after `$(`
    return not any(marker in masked for marker in (";", "&", "|", "\n", "`", "$(", "<(", ">(", "(", ")"))


def substitution_body(word: str) -> str | None:
    """The body of the ``$(…)`` or backtick substitution *word* (double quotes around it too), or None."""
    word = word[1:-1] if len(word) > 1 and word.startswith('"') and word.endswith('"') else word
    if word.startswith("$(") and word.endswith(")"):
        return word[2:-1]
    if len(word) > 1 and word.startswith("`") and word.endswith("`"):
        return word[1:-1]
    return None


def data_heredoc_bodies(command: str) -> list[tuple[int, int, bool]]:
    """``(start, end, quoted)`` of each heredoc body (terminator line included) that a program which runs no code
    reads (:data:`_DATA_OWNER_RE`, behind value-only wrappers), whose output goes only to text filters or a plain
    data file, when nothing before the owner can read the body or redirect it (:data:`_PREFIX_WORD_RE`) and no
    other text names or may reach a written file (``cat > job.sh <<'EOF' … EOF`` then ``bash job.sh`` stays code;
    fix round 1 DMF3). An unquoted body still expands its substitutions here; the caller decides what that means.
    Empty past an unparsable or unterminated heredoc."""
    # Pass 1: each heredoc line's (owner, end of its last body, bodies, write targets or None when it is no data unit).
    units: list[tuple[int, int, list[tuple[int, int, bool]], list[str] | None]] = []
    command_start = 0 if "<<" in command else len(command)
    while command_start < len(command):
        command_end, specs, unknown_operator, operators, owner = _scan_heredoc_command_unit(command, command_start)
        if unknown_operator:
            break
        if not specs:
            command_start = command_end + 1
            continue
        body_cursor, unit = command_end + 1, []
        for delimiter, strip_tabs, quoted, _opener in specs:
            close_end = _find_heredoc_close(command, body_cursor, delimiter, strip_tabs, joins_continuations=not quoted)
            if close_end is None:
                break
            unit.append((body_cursor, close_end, quoted))
            body_cursor = close_end
        if len(unit) < len(specs):
            break
        masked = _mask_simple_quotes(command[command_start:command_end])
        targets = _write_targets(command[owner:command_end]) if not any(
            marker in masked for marker in ("$(", "`", "<(", ">(", "(", ")", "{", "}")) and \
            _heredoc_feeds_only_inert_owner(command, command_start, command_end, specs[0][3], operators,
                                            _DATA_OWNER_RE) else None
        units.append((owner, body_cursor, unit, targets))
        command_start = body_cursor
    # Pass 2: the units whose checks hold when every other accepted unit with only quoted bodies reads as a line break
    # from its owner on (literal text a data program writes to a file nothing runs: several notes in one command).
    # Start from every candidate and drop the failing ones until none fails; a chain still dropping after a few
    # rounds keeps every body code.
    inert = [targets is not None and all(quoted for _s, _e, quoted in unit) for _o, _c, unit, targets in units]
    accepted = {k for k, (_o, _c, _u, targets) in enumerate(units) if targets is not None}
    for _round in range(4):
        kept = _data_units_holding(command, units, accepted, {k for k in accepted if inert[k]})
        if kept == accepted:
            return [body for k, (_o, _c, unit, _t) in enumerate(units) if k in accepted for body in unit]
        accepted = kept
    return []


def _data_units_holding(command: str, units: list, candidates: set[int], blank: set[int]) -> set[int]:
    """The *candidates* before whose owner nothing can read or redirect the body and after whose bodies nothing may
    reach a file they write, with the units in *blank* read as a line break from their owner to their last body
    (one text for every unit: a unit's own span lies between the text before it and the text after it)."""
    parts, cursor, length, spans = [], 0, 0, []  # spans: each unit's (owner, end of bodies) in the blanked text
    for k, (owner, body_cursor, _unit, _targets) in enumerate(units):
        gap, piece = command[cursor:owner], "\n" if k in blank else command[owner:body_cursor]
        parts += [gap, piece]
        spans.append((length + len(gap), length + len(gap) + len(piece)))
        length, cursor = spans[-1][1], body_cursor
    text = "".join(parts) + command[cursor:]
    hits = [index for index in (text.find(marker) for marker in _PREFIX_SYNTAX) if index >= 0]
    if match := _PREFIX_WORD_RE.search(text):
        hits.append(match.start())
    hits.append(_first_foreign_command(text))
    prefix_hit = min(hits, default=len(text))
    dequoted = text.translate(_DEQUOTE)  # `sh a"."txt` names a.txt
    quotes = [index for index, char in enumerate(text) if char in "'\"\\"]
    later_hit = max([dequoted.rfind(marker) for marker in _LATER_SYNTAX]
                    + [match.start() for match in _LATER_WORD_RE.finditer(dequoted)][-1:])
    kept = set()
    for k in candidates:
        owner, body_end = spans[k]
        targets = units[k][3]
        if prefix_hit < owner:
            continue
        if targets:
            before, after = owner - bisect.bisect_left(quotes, owner), body_end - bisect.bisect_left(quotes, body_end)
            if later_hit >= after or any(not name or dequoted.find(name, 0, before) >= 0
                                         or dequoted.find(name, after) >= 0
                                         for name in (target.rpartition("/")[2] for target in targets)):
                continue
        kept.add(k)
    return kept


def _first_foreign_command(text: str) -> int:
    """Where the first command of *text* starts whose name is not in :data:`_PLAIN_PREFIX_COMMANDS` (``printf``
    with no option word and ``set`` with error and trace options count too), or the end of *text*. Quoted text
    (``$'…'`` with its escapes too) and an escaped character split nothing, and a comment is no command: a ``#``
    after an unescaped blank or separator (fix round 3, FD2N1)."""
    blanked, uncommented, k, quote = list(text), list(text), 0, None
    while k < len(text):
        char = text[k]
        if quote is None and char == "#" and (k == 0 or blanked[k - 1].isspace() or blanked[k - 1] in ";&|"):
            while k < len(text) and text[k] != "\n":
                blanked[k] = uncommented[k] = " "
                k += 1
            continue
        if quote is not None:
            if char == quote[-1]:
                quote = None
            else:
                blanked[k] = "_"
                if quote in ('"', "$'") and char == "\\" and k + 1 < len(text):
                    k += 1
                    blanked[k] = "_"
        elif char in "'\"":
            quote = "$'" if char == "'" and k and text[k - 1] == "$" and blanked[k - 1] == "$" else char
        elif char == "\\" and k + 1 < len(text):
            blanked[k] = blanked[k + 1] = "_"
            k += 1
        k += 1
    for piece in _COMMAND_PIECE_RE.finditer("".join(blanked)):
        words = piece.group().split()
        if not words or words[0] in _PLAIN_PREFIX_COMMANDS:
            continue
        if words[0] in ("printf", "set") and _plain_options(words[0], "".join(uncommented[piece.start():piece.end()])):
            continue
        return piece.start() + len(piece.group()) - len(piece.group().lstrip())
    return len(text)


def _plain_options(name: str, piece: str) -> bool:
    """Whether the ``printf`` or ``set`` command *piece* sets nothing, read with its quotes removed (``printf '-v'
    'BASH_CMDS[cat]' /bin/sh`` assigns; fix round 3, FD2MF5): no expansion, ``printf`` no word that starts with a
    dash, ``set`` only error and trace options."""
    if "$" in piece or "`" in piece:
        return False
    try:
        words = shlex.split(piece)[1:]
    except ValueError:
        return False
    if name == "printf":
        return not any(word.startswith("-") for word in words)
    return all(_SET_OPTION_RE.fullmatch(word) for word in words)
