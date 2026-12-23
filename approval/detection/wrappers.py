"""Command-position normalization for the hardline floor (detection-only rewrites).

The ``_CMDPOS``-anchored hardline rules see a verb only where the shell would run it. Two bounded
projections put a verb that IS run back on that anchor:

* ``strip_wrapper_prefixes`` blanks a leading chain of exec wrappers from a fixed set (``nice``,
  ``timeout 5``, ``command``, ``doas -u x``, a ``busybox`` / ``toybox`` applet selector ...), parsing each wrapper's own option grammar so an
  option operand is never mistaken for the program (``timeout -s KILL 5 reboot``).
* ``carried_command_variants`` re-scans the LITERAL command string a carrier would run: GNU
  ``env -S`` / ``--split-string`` and the ``-c`` / ``--command`` argument of ``su`` / ``runuser``,
  plus wrapper-peeled spellings of ``sh -c`` payloads and the argv of ``find -exec``. Computed strings
  (``sh -c "$(...)"``, ``echo cmd | sh``) are out of reach for a static scan.

This is heuristic hardening of the in-process approval floor, not a security boundary.
"""

import itertools
import os
import re
import shlex

from approval.detection.literal_stdin import literal_stdin_programs
from approval.detection.sudo_listing import executed_sudo_listings

# Adapted from Adolanium's wrapper-operand parser in #58643.
_WRAPPER_WORDS = frozenset({
    "sudo", "doas", "env", "exec", "nohup", "setsid", "time",
    "command", "builtin", "nice", "ionice", "stdbuf", "timeout", "xargs",
    # From Yuan Li's wrapper list in #131590.
    "prlimit", "flock", "unbuffer", "screen",
})

# Fork (2026-12-20): launchers that run their trailing argv as a program, in another namespace, unit, root,
# user or tracer (`nsenter -t 1 -m reboot`, `systemd-run reboot`, `chroot / reboot`). Each runs the program
# as the plain command would, so the floor peels them like the wrappers above. Options that take a separate
# value word, from each tool's --help; an optional value (`nsenter -m[=file]`) only ever attaches.
_LAUNCHER_STR_OPERAND = {
    "nsenter": {"-t", "-S", "-G", "-N", "-W", "--target", "--setuid", "--setgid", "--net-socket", "--wdns"},
    "unshare": {"-l", "-R", "-w", "-S", "-G", "--load-interp", "--propagation", "--root", "--wd", "--setuid",
                "--setgid", "--map-user", "--map-group", "--map-users", "--map-groups", "--owner", "--setgroups",
                "--monotonic", "--boottime"},
    "systemd-run": {"-H", "-M", "-C", "-u", "-p", "-E", "--host", "--machine", "--capsule", "--unit", "--property",
                    "--description", "--slice", "--expand-environment", "--service-type", "--uid", "--gid", "--nice",
                    "--working-directory", "--root-directory", "--setenv", "--output", "--json", "--job-mode",
                    "--background", "--path-property", "--socket-property", "--on-active", "--on-boot",
                    "--on-startup", "--on-unit-active", "--on-unit-inactive", "--on-calendar", "--timer-property"},
    "run0": {"-u", "-g", "-D", "--machine", "--unit", "--property", "--description", "--slice", "--user", "--group",
             "--nice", "--chdir", "--setenv", "--background", "--shell-prompt-prefix", "--lightweight", "--area"},
    "pkexec": {"--user"},
    "setpriv": {"--ambient-caps", "--inh-caps", "--bounding-set", "--ruid", "--euid", "--rgid", "--egid", "--reuid",
                "--regid", "--groups", "--securebits", "--pdeathsig", "--ptracer", "--selinux-label",
                "--apparmor-profile", "--landlock-access", "--landlock-rule", "--seccomp-filter"},
    "chroot": {"--groups", "--userspec"},
    "chrt": {"-T", "-P", "-D", "--sched-runtime", "--sched-period", "--sched-deadline"},
    "fakeroot": {"-l", "-s", "-i", "-b", "--lib", "--faked"},
    "systemd-inhibit": {"--json", "--what", "--who", "--why", "--mode"},
    "dbus-run-session": {"--config-file", "--dbus-daemon"},
    "xvfb-run": {"-e", "-f", "-n", "-p", "-s", "-w", "--error-file", "--auth-file", "--server-num",
                 "--xauth-protocol", "--server-args", "--wait"},
    "strace": {"-a", "-b", "-e", "-I", "-o", "-O", "-p", "-P", "-s", "-S", "-u", "-U", "-X", "-E"},
    # moreutils' chronic, firejail (its options attach with `=`) and the personality launchers take none.
    "chronic": set(), "firejail": set(), "linux32": set(), "linux64": set(), "setarch": set(), "taskset": set(),
}
# bubblewrap's options take one, two (`--bind SRC DEST`, `--setenv VAR VALUE`) or three (`--overlay`) value words,
# from `bwrap --help`; it parses them in order and runs the first word that is no option.
_BWRAP_VALUE_COUNT = {
    1: ("--args", "--argv0", "--userns", "--userns2", "--pidns", "--uid", "--gid", "--hostname", "--chdir",
        "--unsetenv", "--lock-file", "--sync-fd", "--remount-ro", "--exec-label", "--file-label", "--proc", "--dev",
        "--tmpfs", "--mqueue", "--dir", "--seccomp", "--add-seccomp-fd", "--block-fd", "--userns-block-fd",
        "--info-fd", "--json-status-fd", "--cap-add", "--cap-drop", "--perms", "--size", "--overlay-src",
        "--tmp-overlay", "--ro-overlay"),
    2: ("--setenv", "--bind", "--bind-try", "--dev-bind", "--dev-bind-try", "--ro-bind", "--ro-bind-try",
        "--bind-fd", "--ro-bind-fd", "--file", "--bind-data", "--ro-bind-data", "--symlink", "--chmod"),
    3: ("--overlay",),
}
# Value words an option takes after its first one, per launcher (the first is read like any valued option).
_LAUNCHER_EXTRA_VALUES = {"bwrap": {option: count - 1 for count, options in _BWRAP_VALUE_COUNT.items()
                                    for option in options if count > 1}}
_LAUNCHER_STR_OPERAND["bwrap"] = {option for options in _BWRAP_VALUE_COUNT.values() for option in options}
_LAUNCHER_QUERY_OPTIONS = {
    "taskset": {"-p", "--pid"}, "chrt": {"-p", "--pid", "-m", "--max"}, "setarch": {"--list", "--show"},
    "setpriv": {"-d", "--dump", "--list-caps"}, "systemd-inhibit": {"--list"},
    "run0": {"-K", "--remove-timestamp", "-v", "--validate"}, "bwrap": {"-h", "--help", "--version"},
}

# Positional words a wrapper reads before the program: `flock /tmp/x.lock reboot` locks the file first,
# `chroot /mnt reboot` changes root, `taskset 0x1 reboot` / `chrt 10 reboot` / `setarch x86_64 reboot` set it up.
_WRAPPER_LEADING_POSITIONALS = {"flock": 1, "chroot": 1, "taskset": 1, "chrt": 1, "setarch": 1}

_MULTI_CALL_WORDS = frozenset({"busybox", "toybox"})

_WRAPPER_STR_OPERAND = {
    "sudo": {"-u", "-g", "-h", "-p", "-U", "-D", "-R", "-T", "-a", "-c", "-r", "-t",
             "--user", "--group", "--host", "--prompt", "--chdir", "--auth-type", "--login-class",
             "--role", "--type", "--chroot", "--command-timeout", "--other-user"},
    "doas": {"-u", "-C"},
    # -S / --split-string carry the command itself: carried_command_variants scans that payload.
    "env": {"-u", "-C", "-a", "-S",
            "--unset", "--chdir", "--argv0", "--split-string"},
    "exec": {"-a"},
    "flock": {"-w", "-E", "--wait", "--timeout", "--conflict-exit-code"},
    "prlimit": {"-p", "--pid", "-o", "--output"},
    "screen": {"-S", "-c", "-e", "-h", "-p", "-s", "-t", "-T"},
    "ionice": {"-c", "-p", "--class", "--pid"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "time": {"-f", "-o", "--format", "--output"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "xargs": {"-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s",
              "--arg-file", "--delimiter", "--max-args", "--max-procs", "--max-chars",
              "--process-slot-var"},
}

_WRAPPER_NUM_OPERAND = {
    "sudo": {"-C", "--close-from"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-n", "--classdata"},
}

# Lookup / query modes name a program without running it (`command -v reboot`, `ionice -p 1`).
_WRAPPER_QUERY_OPTIONS = {
    "command": {"-v", "-V"}, "ionice": {"-p", "--pid", "--pgid", "--uid"},
    # `screen -r name` / `-x name` reattach to a session called name; they start no program (list modes:
    # _SCREEN_LIST_RE).
    "screen": {"-r", "-x"},
    # `sudo -k cmd` / `--reset-timestamp cmd` still run cmd; only these modes take no command.
    "sudo": {"-l", "--list", "-v", "--validate", "-K", "--remove-timestamp"},
}
_WRAPPER_WORDS = _WRAPPER_WORDS | _LAUNCHER_STR_OPERAND.keys()
_WRAPPER_STR_OPERAND.update(_LAUNCHER_STR_OPERAND)
_WRAPPER_QUERY_OPTIONS.update(_LAUNCHER_QUERY_OPTIONS)

# screen's list modes, `-ls` / `-list` / `-wipe` (also after no-value flags, `-dls`): screen walks the word
# itself, not getopt, and reads the next word as a session-name filter (`screen -list reboot`), never a program.
_SCREEN_LIST_RE = re.compile(r"-(?:(?![ScehpstT])[A-Za-z])*?l[si][A-Za-z]*|-wipe")

# sudo's no-operand long options. getopt_long takes any unambiguous prefix of the full set (`--us` is --user).
_SUDO_LONG_FLAGS = frozenset({
    "--askpass", "--background", "--bell", "--preserve-env", "--edit", "--set-home", "--help", "--login",
    "--reset-timestamp", "--non-interactive", "--preserve-groups", "--stdin", "--shell", "--version",
})

# A redirection before (or between) the words of a simple command (`2>/dev/null reboot`); not a heredoc or a
# process substitution. Its target word follows.
_LEADING_REDIRECT_RE = re.compile(r"[^\S\n]*+(?:\d+|&)?(?:>>|>&|>\||<>|<&|<<<|>|<)(?![<(])")

# GNU timeout durations: optional `+`, decimal/exponent, hex integer, inf/infinity, one s/m/h/d
# suffix (`-` is rejected); the numeric options (nice -n, ionice -n, sudo -C) take a plain integer.
_WRAPPER_DURATION_RE = re.compile(
    r"\+?(?:(?i:inf(?:inity)?)|0[xX][0-9a-fA-F]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[smhd]?")
_WRAPPER_NUMBER_RE = re.compile(r"[+-]?\d+")

# su / runuser: options that take a separate value (util-linux su-common.c), and the command option.
_SU_VALUE_SHORT = frozenset("sgGwu")
_SU_VALUE_LONG = frozenset({"--shell", "--group", "--supp-group", "--whitelist-environment", "--user"})
_SU_COMMAND_LONG = frozenset({"--command", "--session-command"})

_MAX_CARRIER_DEPTH = 3


def _short_bundle(base: str, word: str) -> tuple[str, str | None, str]:
    """getopt walk of a short-option bundle: (leading flags, first option owning a value, the rest of
    the word). The rest is that option's attached value (`xargs -IfooI` sets -I to `fooI`)."""
    valued = _WRAPPER_STR_OPERAND.get(base, set()) | _WRAPPER_NUM_OPERAND.get(base, set())
    for index, char in enumerate(word[1:], start=2):
        if "-" + char in valued:
            return word[1:index - 1], "-" + char, word[index:]
    return word[1:], None, ""


def _long_option(base: str, word: str) -> str:
    """The full name of an abbreviated sudo long option (`--chd=x` -> `--chdir=x`); other words unchanged."""
    name, equals, value = word.partition("=")
    if base != "sudo" or not name.startswith("--"):
        return word
    known = {o for o in itertools.chain(_WRAPPER_STR_OPERAND["sudo"], _WRAPPER_NUM_OPERAND["sudo"],
                                        _WRAPPER_QUERY_OPTIONS["sudo"], _SUDO_LONG_FLAGS) if o.startswith("--")}
    hits = [o for o in known if o.startswith(name)]
    return hits[0] + equals + value if name not in known and len(hits) == 1 else word


def _skip_redirects(command: str, pos: int) -> int:
    """Offset after any redirections (operator and target word) at *pos*."""
    from approval.detection.patterns import _read_shell_word

    while (match := _LEADING_REDIRECT_RE.match(command, pos)):
        ws, we, _ = _read_shell_word(command, match.end())
        if ws == we:
            return pos
        pos = we
    return pos


def _option_kind(base: str, word: str) -> str | None:
    """'str' / 'num' when *word* is an option of *base* owning the NEXT word, else None."""
    option = word
    if not word.startswith("--"):
        _, option, attached = _short_bundle(base, word)
        if option is None or attached:
            return None
    if option in _WRAPPER_STR_OPERAND.get(base, ()):
        return "str"
    return "num" if option in _WRAPPER_NUM_OPERAND.get(base, ()) else None


def _is_query_option(base: str, word: str) -> bool:
    if base == "screen" and _SCREEN_LIST_RE.fullmatch(word):
        return True
    queries = _WRAPPER_QUERY_OPTIONS.get(base, set())
    if word.startswith("--"):
        return word.split("=", 1)[0] in queries
    # Short bundles: `command -pv reboot` still only looks reboot up, but in `sudo -ul reboot` the
    # `l` is -u's value and reboot runs.
    flags, option, _ = _short_bundle(base, word)
    return option in queries or any("-" + char in queries for char in flags)


def _is_env_split_option(base: str, word: str) -> bool:
    if base != "env":
        return False
    if word.startswith("--"):
        from approval.detection.env_split import env_long_option
        return env_long_option(word.split("=", 1)[0]) == "--split-string"
    return _short_bundle(base, word)[1] == "-S"


def _program_after_double_dash(command: str, base: str, pos: int, positionals: int, read_word) -> int:
    """Where the program starts after a wrapper's `--` (*read_word* is the detector's shell-word reader): it
    ends the options, not the positionals still unread (`timeout -- 5 cmd`'s duration, `flock -- lockfile
    cmd`'s lock file)."""
    if base == "timeout":
        _, end, word = read_word(command, pos)
        return end if _WRAPPER_DURATION_RE.fullmatch(word) else pos
    for _ in range(positionals):
        pos = read_word(command, _skip_redirects(command, pos))[1]
    return pos


def _is_leading_positional(base: str, word: str, remaining: int) -> bool:
    """Whether *word* is a positional the wrapper reads before its program: timeout's duration,
    flock's lock file (*remaining* counts those still unread)."""
    return remaining > 0 or (base == "timeout" and bool(_WRAPPER_DURATION_RE.fullmatch(word)))


def _skip_extra_values(command: str, pos: int, base: str, option: str, read_word) -> int:
    """Step past the value words a launcher option takes after its first (`bwrap --bind SRC DEST`);
    *read_word* is the detector's shell-word reader."""
    for _ in range(_LAUNCHER_EXTRA_VALUES.get(base, {}).get(option, 0)):
        pos = read_word(command, _skip_redirects(command, pos))[1]
    return pos


def _wrapper_prefix_end(command: str, start: int, wrappers: list[int] | None = None) -> int:
    """Offset where the real program after any leading wrappers begins (*start* when none). *wrappers*
    collects the offset of each wrapper word in the chain (not its option values)."""
    from approval.detection.patterns import (
        _ENV_ASSIGNMENT_RE, _deobfuscate_shell_word_for_detection, _read_shell_word,
    )

    pos, seen_prefix = start, False
    while True:
        # `2>/dev/null reboot`: the shell applies a redirection and runs the next word.
        if (after := _skip_redirects(command, pos)) != pos:
            pos, seen_prefix = after, True
        ws, we, word = _read_shell_word(command, pos)
        if ws == we:
            return start  # prefix with no program: nothing executes
        if _ENV_ASSIGNMENT_RE.fullmatch(word):
            pos, seen_prefix = we, True  # `X=1 nice reboot`
            continue
        # Quote/escape-spelled wrappers (`n\\ice`, `'nice'`) are still the wrapper.
        base = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower()
        if base in _MULTI_CALL_WORDS:
            # `busybox "reboot"`: the applet is argv[1]; peel so it gets command-word dequoting.
            # An option first (`busybox --help reboot`, `--install`) runs no applet.
            nws, nwe, nword = _read_shell_word(command, we)
            if nws == nwe or nword.startswith("-"):
                return ws if seen_prefix else start
            seen_prefix, pos = True, we
            continue
        if base not in _WRAPPER_WORDS:
            return ws if seen_prefix else start
        wrapper_start = ws if seen_prefix else start
        seen_prefix, pos = True, we
        if wrappers is not None:
            wrappers.append(ws)
        positionals = _WRAPPER_LEADING_POSITIONALS.get(base, 0)
        while True:  # this wrapper's options / assignments / leading positional
            pos = _skip_redirects(command, pos)
            ows, owe, oword = _read_shell_word(command, pos)
            oword = _long_option(base, oword)
            if ows == owe or oword == "--":
                pos = _program_after_double_dash(command, base, owe, positionals, _read_shell_word) if ows != owe else owe
                break
            if oword.startswith("-") and oword != "-":
                if _is_query_option(base, oword):
                    return start
                if _is_env_split_option(base, oword):
                    # The split string is the program AND its leading args (`env -S 'echo' reboot`
                    # prints): keep env as the program; carried_command_variants scans the payload.
                    return wrapper_start
                if "=" in oword:
                    pos = owe  # --opt=value carries its own operand
                    continue
                kind = _option_kind(base, oword)  # case-sensitive: `sudo -H` vs `sudo -h host`
                if kind is None:
                    pos = owe  # no-operand flag
                    continue
                vws, vwe, value = _read_shell_word(command, owe)
                if vws == vwe:
                    pos = owe
                    continue
                if kind == "num" and not _WRAPPER_NUMBER_RE.fullmatch(value):
                    return start  # invalid operand: the wrapper errors here
                pos = _skip_extra_values(command, vwe, base, oword, _read_shell_word)
                continue
            if base == "env" and _ENV_ASSIGNMENT_RE.fullmatch(oword):
                pos = owe
                continue
            if _is_leading_positional(base, oword, positionals):
                positionals, pos = max(positionals - 1, 0), owe
                continue
            break


def strip_wrapper_prefixes(command: str) -> str:
    """Blank every leading wrapper chain so the real verb sits at the ``_CMDPOS`` anchor."""
    from approval.detection.patterns import _iter_shell_command_starts, _splice

    # Starts are not discovered in offset order (`if` bodies come after later commands), so sort
    # and drop overlaps before splicing against the original offsets.
    cuts = sorted(
        (start, end) for start in _iter_shell_command_starts(command)
        if (end := _wrapper_prefix_end(command, start)) > start
    )
    edits, last_end = [], -1
    for start, end in cuts:
        if start >= last_end:
            edits.append((start, end, " "))
            last_end = end
    return _splice(command, edits)


def _su_command_payload(args: list[str]) -> str | None:
    """The ``-c`` / ``--command`` string of a ``su`` / ``runuser`` argv (getopt permutes, so it may
    follow the user name), or None."""
    index = 0
    while index < len(args):
        token = args[index]
        index += 1
        if token == "--":
            return None
        option, equals, value = token.partition("=")
        if option in _SU_COMMAND_LONG:
            return value if equals else (args[index] if index < len(args) else None)
        if option in _SU_VALUE_LONG:
            index += 0 if equals else 1
            continue
        if not re.fullmatch(r"-[a-zA-Z].*", token):
            continue
        for offset, char in enumerate(token[1:], start=2):
            if char == "c":
                return token[offset:] or (args[index] if index < len(args) else None)
            if char in _SU_VALUE_SHORT:
                index += 0 if token[offset:] else 1
                break
    return None


def _carried_payloads(command: str, capped: list[str] | None = None):
    """Literal command strings that env -S, su -c, runuser -c or a shell -c would run; *capped* as for
    ``executed_sudo_listings``."""
    from approval.detection.patterns import _execution_flag_findings  # health: allow PLC0415 -- patterns reads this module's tables lazily, as every helper here reads patterns

    for _, payload in _execution_flag_findings(command):
        if payload:
            yield payload
    yield from launcher_payloads(command)
    yield from literal_stdin_programs(command)  # fork (2026-12-20): `echo reboot | sh`, `sh <<< reboot`
    yield from executed_sudo_listings(command, capped)  # fork (2026-12-20): `$(sudo -l reboot)`, `sudo -l reboot | sh`


def launcher_payloads(command: str):
    """The command strings that env -S, su -c, runuser -c, find -exec and the string launchers in *command* run."""
    from approval.detection.patterns import (  # health: allow PLC0415 -- patterns reads this module's tables lazily, as every helper here reads patterns
        _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _iter_top_level_shell_segments,
        _shell_command_segment, _shell_segment_tokens,
    )

    for segment in _iter_top_level_shell_segments(command):
        for start, _, word in _iter_shell_command_word_spans(segment):
            name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower()
            if name not in LAUNCHER_NAMES:
                continue
            # Bound the carrier at its own command's end: in `echo "$(su -c 'x')"` the `)"` closing
            # the substitution is not su's argv and would leave the tokenizer an unmatched quote.
            tokens = _shell_segment_tokens(_shell_command_segment(segment, start), 0)
            if not tokens:
                continue
            if name == "find":
                yield from find_exec_commands(tokens[1:])
            elif payload := launcher_payload(name, tokens):
                yield payload


def launcher_payload(name: str, tokens: list[str]) -> str | None:
    """The command string the launcher *name* (argv *tokens*, the launcher first) runs: env -S's split string,
    su / runuser's -c string, or :func:`launcher_command`'s; None for any other program."""
    from approval.detection.patterns import _env_split_payload  # health: allow PLC0415 -- patterns reads this module's tables lazily, as every helper here reads patterns

    payload = (_env_split_payload(tokens) if name == "env"
               else _su_command_payload(tokens[1:]) if name in ("su", "runuser") else None)
    return payload or launcher_command(name, tokens[1:])


_FIND_EXEC_ACTIONS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
# Fork (2026-12-20): launchers that run a command string, or an argv the peel cannot reach (launcher_command).
_STRING_LAUNCHERS = frozenset({"watch", "script", "sg", "tmux", "runuser"})
# The command names launcher_payloads reads a command string from (the list exemption reads them too).
LAUNCHER_NAMES = frozenset({"env", "su", "runuser", "find"}) | _STRING_LAUNCHERS
_WATCH_VALUED = frozenset({"-n", "-q", "--interval", "--equexit"})
_TMUX_NEW_COMMANDS = frozenset({"new-session", "new", "new-window", "neww", "split-window", "splitw", "run-shell",
                                "run", "respawn-pane", "respawnp", "respawn-window", "respawnw"})
_TMUX_VALUED = frozenset("cefFlnpstxyLS")
_TMUX_GLOBAL_VALUED = frozenset("cfLST")


def launcher_command(name: str, args: list[str]) -> str | None:
    """The shell text a string launcher runs (fork, 2026-12-20): `watch CMD…` and tmux's `new-session CMD…`
    join their words into a `sh -c` string, `script -c CMD` and `sg GROUP -c CMD` (or `sg GROUP CMD…`) run
    one, and `runuser -u USER CMD…` runs an argv. None for any other word or shape."""
    from approval.detection.patterns import _su_carried  # health: allow PLC0415 -- patterns reads this module's tables lazily, as every helper here reads patterns

    if name == "runuser":
        command, program = _su_carried(args, True)
        return shlex.join(args[program:]) if command is None and program is not None else None
    if name == "watch":
        index = 0
        while index < len(args) and args[index].startswith("-") and args[index] != "--":
            index += 2 if args[index] in _WATCH_VALUED else 1
        index += index < len(args) and args[index] == "--"
        return " ".join(args[index:]) or None
    if name == "script":
        for index, arg in enumerate(args):
            if arg.startswith("--command="):
                return arg.partition("=")[2] or None
            if arg == "--command" or (re.fullmatch(r"-[a-zA-Z]*c.*", arg) and not arg.startswith("--")):
                attached = arg[arg.index("c") + 1:] if arg != "--command" else ""
                return attached or (args[index + 1] if index + 1 < len(args) else None)
        return None
    if name == "sg":
        rest = args[1:] if args and args[0] == "-" else args
        if len(rest) > 2 and rest[1] == "-c":
            return rest[2]
        return " ".join(rest[1:]) or None
    if name == "tmux":
        shell_command = _tmux_shell_command(args)
        index = next((k for k, arg in enumerate(args) if arg in _TMUX_NEW_COMMANDS), None)
        if index is None:
            return shell_command
        index += 1
        while index < len(args) and args[index].startswith("-") and args[index] != "--":
            index += 2 if args[index][-1] in _TMUX_VALUED else 1
        index += index < len(args) and args[index] == "--"
        return "\n".join(filter(None, (shell_command, " ".join(args[index:])))) or None
    return None


def _tmux_shell_command(args: list[str]) -> str | None:
    """The string tmux's own `-c SHELL-COMMAND` runs with the default shell (`tmux -c 'reboot'`, `tmux -vc x`,
    `-cx`): its options come before the tmux command, and -c, -f, -L, -S and -T each take a value."""
    command, index = None, 0
    while index < len(args) and args[index].startswith("-") and len(args[index]) > 1 and args[index] != "--":
        word, index = args[index], index + 1
        for position, char in enumerate(word[1:], start=1):
            if char in _TMUX_GLOBAL_VALUED:
                value = word[position + 1:]
                if not value and index < len(args):
                    value, index = args[index], index + 1
                command = value if char == "c" else command
                break
    return command or None


def find_exec_commands(args: list[str]) -> list[str]:
    """The command lines find's -exec / -execdir / -ok / -okdir actions run, re-quoted as shell text (fork,
    2026-12-20): `find . -exec sh -c 'reboot' \\;` runs `sh -c reboot` once per file. An action ends at its
    `;` or at a `+` after `{}`; an unterminated one runs nothing (find refuses it) but is read anyway."""
    commands, index = [], 0
    while index < len(args):
        if args[index] not in _FIND_EXEC_ACTIONS:
            index += 1
            continue
        argv, index = [], index + 1
        while index < len(args) and args[index] != ";" and not (args[index] == "+" and argv and argv[-1] == "{}"):
            argv.append(args[index])
            index += 1
        if argv:
            commands.append(shlex.join(argv))
        index += 1
    return commands


def carried_command_variants(command: str, capped: list[str] | None = None):
    """Detection variants for literal carried command strings, recursing a bounded depth; each is
    wrapper-peeled and command-start marked like the top-level command."""
    from approval.detection.patterns import _command_detection_variants

    seen, frontier = {command}, [command]
    for _ in range(_MAX_CARRIER_DEPTH):
        nested = []
        for source in frontier:
            for payload in _carried_payloads(source, capped):
                if payload in seen:
                    continue
                seen.add(payload)
                yield from _command_detection_variants(payload, capped=capped, floors=True)
                # A literal heredoc body inside the payload is text here too, as at the top level.
                payload = _blank_literal_heredoc_bodies(payload)
                nested.append(payload)
                peeled = strip_wrapper_prefixes(payload)
                yield from _command_detection_variants(peeled, capped=capped, floors=True)
                # The peeled form can expose a carrier the raw walk stops before (`xargs su -c ...`).
                if peeled not in seen:
                    seen.add(peeled)
                    nested.append(peeled)
        frontier = nested


def hardline_detection_variants(command: str, capped: list[str] | None = None):
    """The shared detection variants plus the hardline-only command-position projections:
    exec wrappers (nice, timeout, command, doas ...) peeled using the original quote state so the
    verb lands on the _CMDPOS anchor, and literal command strings carried by env -S / su -c /
    runuser -c / sh -c scanned as commands of their own. Kept out of the dangerous layer, whose
    unanchored rules (pipe-to-shell sinks) would read a peeled `|| sudo bash` as `| bash`."""
    from approval.detection.patterns import _command_detection_variants
    from approval.detection.quoted_newlines import _mask_quoted_newlines

    seen = set()
    # The peel and carrier scans read a literal heredoc body (`cat <<'EOF'`) as the text it is.
    masked = _blank_literal_heredoc_bodies(_mask_quoted_newlines(command))
    stripped = strip_wrapper_prefixes(masked)
    # The peeled command gets the full variant set, not just normalization: a quoted verb behind a
    # wrapper (`nice "reboot"`) needs the same dequoting the bare `"reboot"` gets.
    # Its carried payloads too: `xargs sh -c 'nice reboot'` only exposes `sh -c` once peeled.
    peeled = itertools.chain(
        _command_detection_variants(stripped, capped=capped, floors=True),
        carried_command_variants(stripped, capped)) if stripped != masked else ()
    unmasked = _blank_literal_heredoc_bodies(command)
    carried = carried_command_variants(unmasked, capped)
    # The masked peel flattens the line breaks of a string the peeled shell runs (`xargs sh -c 'a<LF>reboot'`):
    # when a wrapper was peeled and a quoted line break was masked, peel the unmasked text too (fork, 2026-12-20).
    raw_carried = carried_command_variants(strip_wrapper_prefixes(unmasked), capped) if (
        stripped != masked and unmasked != masked) else ()
    for variant in itertools.chain(_command_detection_variants(command, capped=capped, floors=True), peeled, carried,
                                   raw_carried):
        for candidate in (variant, dequote_rm_operands(variant) if "rm" in variant.lower() else variant):
            if candidate not in seen:
                seen.add(candidate)
                yield candidate


def _blank_literal_heredoc_bodies(command: str) -> str:
    """*command* with literal heredoc bodies blanked (newlines kept, so offsets and lines survive)."""
    spans = literal_heredoc_bodies(command)
    for start, end in reversed(spans):
        command = command[:start] + re.sub(r"[^\n]", " ", command[start:end]) + command[end:]
    return command


_MAX_RM_OPERANDS = 64
# Quote-removing a word with one of these would turn quoted text into syntax (`"/etc;backup"`).
_RM_OPERAND_SYNTAX = frozenset(";|&()<>`")


def dequote_rm_operands(variant: str) -> str:
    """*variant* with each quoted operand word of an ``rm`` command quote-removed, as the shell
    passes it (``"/"./*`` -> ``/./*``), so the rm rules judge the whole word, not its quoted prefix.
    A word that would contain whitespace or a shell operator is left alone: it is one operand, not
    several, and its quoted `;` is not a separator."""
    from approval.detection.patterns import (
        _RE_FLAGS, _RM_FLAG_PREFIX, _read_shell_word, _scan_shell, _splice, _strip_shell_word_syntax,
    )

    edits, cursor = [], 0
    for match in re.finditer(_RM_FLAG_PREFIX, variant, _RE_FLAGS):
        pos = match.end()
        if pos < cursor:
            continue
        for _ in range(_MAX_RM_OPERANDS):
            word_start, word_end, word = _read_shell_word(variant, pos)
            if word_start == word_end:
                break
            # A quoted glob char is a literal name (`"$HOME"/"*"`): removing its quotes would make it a glob.
            if ("'" in word or '"' in word) and not any(
                    kind == "char" and quote and word[i] in "*?[" for kind, i, _, quote in _scan_shell(word)):
                plain = _strip_shell_word_syntax(word)
                if plain and not any(char.isspace() or char in _RM_OPERAND_SYNTAX for char in plain):
                    edits.append((word_start, word_end, plain))
            pos = word_end
        cursor = pos
    return _splice(variant, edits) if edits else variant


# `cat <<'EOF'` / `tee f <<"EOF"`: a quoted delimiter makes the body literal, and these programs
# only copy it. Any other consumer may run it (`bash`, `ssh host`, `cat <<'EOF' | sh`).
_QUOTED_HEREDOC_RE = re.compile(r"""<<-?[ \t]*(['"])([A-Za-z0-9_.-]+)\1([^\n]*)\n""")
_LITERAL_HEREDOC_READERS = frozenset({"cat", "tee"})
_MAX_HEADER_CONTINUATIONS = 8


def _continues(line: str) -> bool:
    """True when *line* ends in an unescaped ``\\`` (a line continuation)."""
    return (len(line) - len(line.rstrip("\\"))) % 2 == 1


def literal_heredoc_bodies(command: str) -> list[tuple[int, int]]:
    """Spans of quoted-delimiter heredoc bodies that a literal reader only copies."""
    spans, cursor = [], 0
    for match in _QUOTED_HEREDOC_RE.finditer(command):
        if match.start() < cursor:
            continue  # inside an earlier body: text, not a redirection
        line_start = command.rfind("\n", 0, match.start()) + 1
        words = re.split(r"[;&|(]", command[line_start:match.start()])[-1].split()
        if not words or os.path.basename(words[0]).lower() not in _LITERAL_HEREDOC_READERS:
            continue
        # A `\`-newline continues the header (`cat <<'EOF' \` then `| sh`): the body starts after it.
        # Past a few continued lines the body is treated as runnable (never blanked), keeping this linear.
        header, body_start = match.group(3), match.end()
        for _ in range(_MAX_HEADER_CONTINUATIONS + 1):
            if not _continues(header) or re.search(r"[|;&]", header):
                break
            line_end = command.find("\n", body_start)
            line_end = len(command) if line_end < 0 else line_end
            header, body_start = header[:-1] + command[body_start:line_end], line_end + 1
        if re.search(r"[|;&]", header) or _continues(header) or body_start > len(command):
            continue
        # Only `<<-` strips leading tabs, so only there does a tab-indented delimiter line close the body.
        indent = r"\t*" if match.group(0).startswith("<<-") else ""
        close = re.compile("^" + indent + re.escape(match.group(2)) + "$", re.MULTILINE).search(command, body_start)
        cursor = close.end() if close else len(command)
        spans.append((body_start, close.start() if close else cursor))
    return spans
