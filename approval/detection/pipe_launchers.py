"""Launcher option table for the pipe-to-shell sink in :mod:`approval.detection.patterns` (moved from there)."""


# Launchers that run their trailing words as a command, with the short/long options that take a
# SEPARATE value word. One shared table made a bare flag (`time -p`, `exec -a x`) swallow the shell
# name as its value; per-launcher rows let `-p` be bare for time/command and valued for sudo.
_PIPE_LAUNCHER_VALUE_FLAGS = {
    "sudo": ("ugUCDhpRrtT", ("user", "group", "other-user", "close-from", "chdir", "host", "prompt",
                             "role", "type", "command-timeout", "chroot")),
    "doas": ("uC", ()),
    # `-S STRING` is the command itself (split into words), never a swallowed value.
    "env": ("uCa", ("unset", "chdir", "argv0")),
    "exec": ("a", ()),
    "command": ("", ()),
    "nohup": ("", ()),
    "nice": ("n", ("adjustment",)),
    "time": ("fo", ("format", "output")),
    "timeout": ("sk", ("signal", "kill-after")),
    "stdbuf": ("ioe", ("input", "output", "error")),
    "busybox": ("", ()),
    "toybox": ("", ()),
    "setsid": ("", ()),
    "ionice": ("cnpPu", ("class", "classdata", "pid", "pgid", "uid")),
    # Fork: moreutils' chronic and expect's unbuffer run their trailing words too (`unbuffer -p` passes its
    # stdin on). The fork's own pipe rule knew both before this sink replaced it.
    "chronic": ("", ()),
    "unbuffer": ("", ()),
}


def _pipe_launcher_re(name: str, short: str, long_opts: tuple, ws: str = r"\s") -> str:
    valued = [rf"(?-i:-[^\W{short}\d-]*+[{short}]){ws}++[^\s|;&<>]++"] if short else []
    valued += [rf"--(?:{'|'.join(long_opts)}){ws}++[^\s|;&<>]++"] if long_opts else []
    duration = r"(?:infinity|\d++(?:\.\d++)?(?:e\d++)?|\.\d++)[smhd]?(?=\s)"
    args = "|".join([*valued, r"-[^\s|;&<>]++", r"\w++=[^\s|;&<>]*+", duration])
    return rf"{name}(?:{ws}++(?>{args}))*+"


_PIPE_PATH_PREFIX_RE = r"(?>(?:[a-zA-Z]:)?(?:[.\w~-]*+[/\\])*+)"
# Fork (2026-12-21): an assignment before the shell (`| BASH_ENV=/dev/stdin bash x.sh`, `| X=1 sh`) runs it too.
_PIPE_ASSIGNMENT_RE = r"[A-Za-z_]\w*+=[^\s|;&<>]*+"
_PIPE_WRAPPERS_RE = (
    rf"(?>{_PIPE_PATH_PREFIX_RE}(?:"
    + "|".join(_pipe_launcher_re(n, *f) for n, f in _PIPE_LAUNCHER_VALUE_FLAGS.items())
    + rf"|{_PIPE_ASSIGNMENT_RE})\s++)*+"
)
