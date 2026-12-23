"""Shutdown or reboot sent to another machine over ``ssh`` (approval prompt, not the hardline floor).

The hardline floor protects the machine Hermes runs on, so the text ssh hands to a remote shell is
not floored. Powering off another machine is still a step the user should see first: the remote
command is read the way ssh builds it (arguments after the host, joined with spaces) and checked
against the local power rules, so their wrappers, paths and the ``sudo -l`` listing excuse apply.
"""

import functools
import re
import shlex

# Hardline descriptions that mean "power off / restart the machine".
POWER_DESCRIPTIONS = frozenset({
    "system shutdown/reboot", "init 0/6 (shutdown/reboot)", "systemctl poweroff/reboot", "telinit 0/6 (shutdown/reboot)",
})
# OpenSSH options that take a value (ssh(1) SYNOPSIS); every other letter is a flag.
_SSH_VALUE_OPTIONS = frozenset("BbcDEeFIiJLlmOoPpQRSWw")
_POWER_WORD_RE = re.compile(r"(?<![\w.-])(?:reboot|poweroff|shutdown|halt|kexec)(?![\w-])|init\s+[06]\b")
# Remote commands naming a power word, and their total length, that one command line may send before
# the scan stops reading and prompts anyway: each one is a read of the power rules over every variant.
_MAX_REMOTE_CHECKS = 64
_MAX_REMOTE_CHARS = 16384
# A shell redirect among ssh's own words (`ssh 2>/dev/null db ...`): its spellings (`2>e>o`, `<<< y`,
# a target word) are many, so the remote command is not parsed past it; a power word in that ssh
# command then prompts.
_REDIRECT_RE = re.compile(r"[0-9]*[<>]|&>")
UNREADABLE = "\0"
NESTED_TOO_DEEP = "remote command nested too deep to read"
_QUOTE_CHARS = str.maketrans("", "", "'\"\\")
# Words after which a line break leaves the command open (`then<LF>reboot` is `then reboot`).
_BODY_OPENERS = frozenset({"do", "then", "else", "elif", "if", "while", "until", "in", "!", "time"})


def _names_power_word(text: str) -> bool:
    """A cheap gate before any parsing; quote and backslash pieces (`re"b"oot`) are joined first."""
    return bool(_POWER_WORD_RE.search(text.translate(_QUOTE_CHARS)))
_WORD_RE = re.compile(r"""\s*+((?:"(?:[^"\\]|\\.)*+"|'[^']*+'|[^\s"']++)++)""")
_SYSTEM_BIN_DIRS = frozenset({"", "/bin", "/usr/bin", "/usr/local/bin", "/sbin", "/usr/sbin"})
# `-G` prints the resolved config, `-V` the version, `-N` runs no command, `-O` sends a control request.
_SSH_NO_COMMAND_OPTIONS = frozenset("GVNO")
# Commands that only read or print their arguments. A remote command whose every command word is one of
# these (`last reboot`, `echo rebooting`, `journalctl -b -1 | grep reboot`) is not given the full power
# read, so a long run of them neither costs a hardline scan each nor counts toward the cap.
_DATA_COMMANDS = frozenset({
    "echo", "printf", "last", "lastb", "grep", "egrep", "fgrep", "zgrep", "cat", "head", "tail",
    "wc", "journalctl", "uptime", "who", "w", "ls", "date", "hostname", "uname", "true", "false", "test", "[",
})


def _remote_command(rest: str) -> str | None:
    """The command ssh runs on the host, from the text after the ``ssh`` word, or None (no command)."""
    start = _remote_command_start(rest)
    if start is None or start < 0:
        return None if start is None else UNREADABLE
    remote = rest[start:].strip()
    try:
        return " ".join(shlex.split(remote))  # ssh joins its arguments with spaces
    except ValueError:
        return remote


def _remote_command_start(rest: str) -> int | None:
    """Where in *rest* (the text after the ``ssh`` word) the remote command starts; None for no command, -1 for a
    redirect among ssh's own words. Like OpenSSH, options are read again after the host unless ``--`` ended them
    (`ssh db -tt cmd`)."""
    pos, value_next, options, host_seen = 0, False, True, False
    while match := _WORD_RE.match(rest, pos):
        word, word_end = match.group(1), match.end()
        if _REDIRECT_RE.match(word):
            return -1
        if value_next:
            value_next = False
        elif options and word == "--":
            options = False
        elif options and word.startswith("-") and len(word) > 1:
            letters = word[1:]
            for i, letter in enumerate(letters):
                if letter in _SSH_NO_COMMAND_OPTIONS:
                    return None
                if letter in _SSH_VALUE_OPTIONS:
                    value_next = i == len(letters) - 1  # `-p22` carries its value, `-p 22` takes the next word
                    break
        elif not host_seen:
            host_seen = True  # OpenSSH reads options again after the host unless `--` came first
        else:  # the rest of the command line is the remote command
            return match.start(1)
        pos = word_end
    return None


@functools.lru_cache(maxsize=256)
def remote_line_breaks(command: str) -> frozenset[int]:
    """Offsets of the line breaks inside this side's quotes that end a command in an ssh remote command (final
    review S3). ssh joins its arguments with spaces and the remote shell reads a line break there as ``;``, so
    ``ssh host 'ls<LF>reboot'`` runs reboot; the quoted-newline mask (:mod:`quoted_newlines`) writes these as
    ``;`` and every other quoted line break as a space. A line break inside the remote text's own quotes, after
    ``|``, ``&``, ``;``, an opener or a reserved word (the command goes on), or after a remote heredoc operator
    stays a blank."""
    if "ssh" not in command.translate(_QUOTE_CHARS).lower():
        return frozenset()
    from approval.detection.patterns import (
        _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _shell_command_segment,
    )

    breaks: set[int] = set()
    for _, end, word in _iter_shell_command_word_spans(command):
        name = _deobfuscate_shell_word_for_detection(re.split(r"[\\/]", word)[-1]).strip("\"'").lower()
        if name.removesuffix(".exe") != "ssh":
            continue
        segment = _shell_command_segment(command, end)
        segment_start = command.find(segment, end)
        if "\n" not in segment or segment_start < 0:
            continue
        start = _remote_command_start(segment)
        if start is not None and start >= 0:
            breaks.update(_remote_breaks(command, segment_start + start, segment_start + len(segment)))
    return frozenset(breaks)


def _remote_breaks(command: str, start: int, end: int):
    """The raw offsets in ``command[start:end]`` (ssh's remote words) of line breaks that end a remote command."""
    from approval.detection.parser_budget import _scan_shell

    # The remote shell's text, built as ssh builds it (this side's quotes and escapes removed, words joined by
    # one space), with the raw offset of each char (-1: not from the raw text).
    chars, origin, space, in_word = [], [], False, False
    for kind, i, j, quote in _scan_shell(command, start, end, subst="uq", comments=True):
        if kind == "comment":
            break
        if kind == "char" and quote is None and command[i] in " \t\n":
            space, in_word = space or in_word, False
            continue
        if space:
            chars.append(" ")
            origin.append(-1)
            space = False
        in_word = True
        if kind == "esc":
            escaped = command[i + 1]
            if quote is None or escaped in '$`"\\\n':
                if escaped != "\n":  # a backslash-newline joins lines
                    chars.append(escaped)
                    origin.append(i + 1)
            else:
                chars.extend(("\\", escaped))
                origin.extend((i, i + 1))
        elif kind == "subst":
            chars.append("x")  # this side runs it; its output is unknown
            origin.append(-1)
        elif kind == "char":
            chars.append(command[i])
            origin.append(i)
    remote = "".join(chars)
    chosen: set[int] = set()
    for kind, k, _, quote in _scan_shell(remote, comments=True):
        if kind != "char" or quote is not None:
            continue
        if remote.startswith("<<", k):
            break  # a heredoc body follows: its lines are data
        if remote[k] != "\n" or origin[k] < 0:
            continue
        before = k - 1
        while before >= 0 and remote[before] in " \t\r\n" and before not in chosen:
            before -= 1
        if before < 0 or before in chosen or remote[before] in "|&;({":
            continue
        if remote[:before + 1].rsplit(None, 1)[-1] in _BODY_OPENERS:
            continue
        chosen.add(k)
        yield origin[k]


def _only_data_commands(remote: str, word_spans) -> bool:
    """Every command word is a bare data command or one under a system bin dir (`./echo` is a script)."""
    words = [word.strip("\"'") for _, _, word in word_spans(remote)]
    return bool(words) and all(
        word.rpartition("/")[2] in _DATA_COMMANDS and word.rpartition("/")[0] in _SYSTEM_BIN_DIRS for word in words)


def _power_verdict(remote: str):
    """The first local power rule the remote command matches, over the floor's own variants (wrappers
    peeled, carriers unwrapped), ignoring every other hardline rule so none can mask it. Code the variants
    could not finish (eval or groups nested past their depth) prompts, as the local floor fails closed there
    (decision 44, review SF3)."""
    from approval.detection.patterns import HARDLINE_PATTERNS_COMPILED
    from approval.detection.wrappers import hardline_detection_variants

    rules = [(rule, description) for rule, description, _ in HARDLINE_PATTERNS_COMPILED if description in POWER_DESCRIPTIONS]
    capped: list[str] = []
    for variant in hardline_detection_variants(remote, capped=capped):
        lowered = variant.lower()
        for rule, description in rules:
            if rule.search(lowered):
                return (True, description)
    return (True, NESTED_TOO_DEEP) if capped else None


class SshRemotePowerMatcher:
    """``ssh <host> <command>`` whose remote command powers off or restarts that host. The ``ssh``
    word may sit behind wrappers or a path; a remote command that is itself ``ssh`` is walked again,
    depth-capped."""

    _MAX_DEPTH = 3

    def search(self, text: str, depth: int = 0, checks: list[int] | None = None):
        from approval.detection.patterns import (
            _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _shell_command_segment,
        )

        if "ssh" not in text.translate(_QUOTE_CHARS) or not _names_power_word(text):
            return None
        checks = [0, 0] if checks is None else checks  # [reads, chars] for the whole command, nested ssh too
        for _, end, word in _iter_shell_command_word_spans(text):
            name = _deobfuscate_shell_word_for_detection(re.split(r"[\\/]", word)[-1]).strip("\"'").lower()
            if name.removesuffix(".exe") != "ssh":
                continue
            segment = _shell_command_segment(text, end)
            remote = _remote_command(segment)
            if remote == UNREADABLE:
                if _names_power_word(segment):
                    return (True, "ssh command with a redirect names a power word")
                continue
            if not remote or not _names_power_word(remote):
                continue
            checks[1] += len(segment)  # the whole ssh command is parsed, data-only payloads included
            if checks[1] > _MAX_REMOTE_CHARS:
                return (True, "too many remote commands to read")
            if _only_data_commands(remote, _iter_shell_command_word_spans):
                continue
            checks[0] += 1
            if checks[0] > _MAX_REMOTE_CHECKS:
                return (True, "too many remote commands to read")
            if verdict := _power_verdict(remote):
                return verdict
            if depth < self._MAX_DEPTH and (nested := self.search(remote, depth + 1, checks)):
                return nested
        return None