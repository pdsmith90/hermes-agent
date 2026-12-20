"""Remote-exec floor splices for programs that run their stdin or another program (fork, 2026-12-20).

:func:`approval.detection.patterns._carried_command_text` puts the command a carrier runs in the carrier's
place and reads the result again. These carriers run the pipe's text, or a program the splice table there
does not reach:

* the launchers the hardline floor peels (``wrappers._LAUNCHER_STR_OPERAND``: ``systemd-run``, ``chroot``,
  ``pkexec`` ...) and find's ``-exec`` actions: the program they run is read in their place;
* ``source /dev/stdin`` / ``. /dev/fd/0``: the shell runs its stdin, as ``sh`` does;

Each splice reads as the plain form, so the floor gives the verdict that form already gets. Heuristic
hardening of the in-process approval floor, not a security boundary.
"""

import re

# A script argument that names the program's own stdin: `bash /dev/stdin`, `python3 - < <(curl …)`.
STDIN_SCRIPT_PATH = r"(?:/dev/stdin|/dev/fd/0|/proc/self/fd/0)"
_STDIN_PATHS = frozenset({"/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"})
# The body of a process substitution that fetches: first, or after a separator or opener inside it
# (`<(curl …)`, `<(cat <(curl …))`, `<(printf x; wget …)`).
PROCSUB_FETCH = r"\((?:[^()]*?[|;&(]\s*)?\s*(?:curl|wget)\b"
# A process substitution opened on fd N (`3< <(…)`), and a shell reading fd N as its stdin or script.
_FD_PROCSUB_RE = re.compile(r"(?<![\w&>])([1-9])<\s*<\(")

_SOURCE_WORDS = frozenset({"source", "."})
_FIND_WORDS = frozenset({"find"})


def is_spliced_program(name: str) -> bool:
    """Whether a command word named *name* may need a splice from :func:`program_splice`."""
    from approval.detection.patterns import _SHELL_NAMES
    from approval.detection.wrappers import _LAUNCHER_STR_OPERAND, _STRING_LAUNCHERS

    return (name in _LAUNCHER_STR_OPERAND or name in _SOURCE_WORDS or name in _FIND_WORDS
            or name in _STRING_LAUNCHERS or name in _SHELL_NAMES)


def carrier_splice(text: str, start: int, name: str):
    """:func:`program_splice` for the carriers it reads, else the remote-exec floor's own
    :func:`approval.detection.patterns._carried_splice` (xargs and the shells fall back to it)."""
    from approval.detection.patterns import (
        _ARGV_CARRIERS, _STRING_CARRIERS, _carried_splice, _carrier_words, _shell_command_segment)

    if is_spliced_program(name):
        words = _carrier_words(text, start, start + len(_shell_command_segment(text, start)))
        spliced = program_splice(text, start, name, words)
        if spliced is not None or (name not in _ARGV_CARRIERS and name not in _STRING_CARRIERS):
            return spliced
    return _carried_splice(text, start, name)


def program_splice(text: str, start: int, name: str, words: list[tuple[int, int, str]]):
    """``(start, end, replacement, alone)`` for the command word *name* at *start* (see the module
    docstring), or None. *words* are the command's ``(start, end, dequoted)`` words, the first one *name*."""
    from approval.detection.patterns import _SHELL_NAMES
    from approval.detection.wrappers import (
        _LAUNCHER_STR_OPERAND, _STRING_LAUNCHERS, _wrapper_prefix_end, find_exec_commands, launcher_command)

    values = [value for _, _, value in words[1:]]
    if name in _LAUNCHER_STR_OPERAND:
        program = _wrapper_prefix_end(text, start)
        return (start, program, " \n", None) if program > start else None
    if name in _FIND_WORDS:
        commands = find_exec_commands(values)
        return (start, start, "", "\n".join(commands)) if commands else None
    if name in _STRING_LAUNCHERS:
        command = launcher_command(name, values)
        # Read on its own, the launcher's words left as written: they may hold text other readings need.
        return (start, start, "", command) if command and name != "runuser" else None
    if name in _SOURCE_WORDS or name in _SHELL_NAMES:
        if (fd_fed := _fd_procsub_splice(text, start)) is not None:
            return fd_fed
        stdin = name in _SOURCE_WORDS and bool(values) and values[0] in _STDIN_PATHS
        return (start, words[1][1], " \nsh", None) if stdin else None
    return None


def _fd_procsub_splice(text: str, start: int):
    """`bash <&3 3< <(curl …)`, `bash /dev/fd/3 3< …`, `source /dev/fd/3 3< …`: the shell reads the process
    substitution on fd N as its program, so the command reads as `sh < <(curl …)`."""
    from approval.detection.patterns import _shell_command_segment

    segment = _shell_command_segment(text, start)
    for match in _FD_PROCSUB_RE.finditer(segment):
        fd = match.group(1)
        if re.search(rf"(?:<&\s*{fd}|/dev/fd/{fd}|/proc/self/fd/{fd})(?![\w/])", segment):
            return start, start + len(segment), " \nsh < " + segment[match.end() - 2:], None
    return None
