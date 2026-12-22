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


# One shell word (fork, 2026-12-22, review MF1): a quoted run may hold spaces and operators (`-f "%e %M"`, the
# quote-masked `"     "`), and quoted and plain parts may mix (`X="a b"`, `-p "pw: "x`). An unclosed quote is a
# plain character, as the unquoted run `[^\s|;&<>]` read it before.
_PIPE_WORD_RE = r"""(?:"[^"\\]*+(?:\\.[^"\\]*+)*+"|'[^']*+'|[^\s|;&<>])++"""
# A quoted word holding only blanks: what quote masking leaves of a quoted option or assignment (`env "X=a b"`).
_PIPE_BLANK_WORD_RE = r"""(?:"[^\S"]*+"|'[^\S']*+')(?!\S)"""


def _pipe_launcher_re(name: str, short: str, long_opts: tuple, ws: str = r"\s") -> str:
    valued = [rf"(?-i:-[^\W{short}\d-]*+[{short}]){ws}++{_PIPE_WORD_RE}"] if short else []
    valued += [rf"--(?:{'|'.join(long_opts)}){ws}++{_PIPE_WORD_RE}"] if long_opts else []
    duration = r"(?:infinity|\d++(?:\.\d++)?(?:e\d++)?|\.\d++)[smhd]?(?=\s)"
    option = rf"(?=['\"]?-){_PIPE_WORD_RE}"
    args = "|".join([*valued, option, rf"(?=['\"]?\w++=){_PIPE_WORD_RE}", _PIPE_BLANK_WORD_RE, duration])
    return rf"{name}(?:{ws}++(?>{args}))*+"


def _r_cmd_launcher_re() -> str:
    """``R … CMD``: R.sh.in takes CMD at any position before ``--args`` and runs ``bin/Rcmd``, which runs the next
    word, any program on the path, with the rest ("An Introduction to R", B.1). ``R … CMD BATCH [options]`` runs
    the file after it (fork, 2026-12-22, review SF4). Before CMD only R's own option shapes count: an option word,
    or -g / -d / -f / -e (--gui, --debugger) with its value. A newline ends the command (a backslash-newline
    continues it), and the collapsed-whitespace detection variant turns it into a space, so taking any word let a
    later line's CMD make R a launcher (fix review FSF3). R.sh.in consumes the value of -g and -d only: after -f
    or -e a CMD is still CMD. A plain word, which R ignores (`R x CMD sh` runs Rcmd), counts before the first
    -f, -e or --file= only (fix-2 review item 32): with no program option R runs its stdin, so a later line's
    CMD changes nothing there, and with one the collapsed variant cannot tell such a word from the next line."""
    ws = r"(?:[^\S\n]|\\\n)++"
    end = r"(?![^\s|;&<>])"
    gd = rf"(?:(?-i:-[gd])|--gui|--debugger){ws}{_PIPE_WORD_RE}"
    program = rf"(?:(?-i:-[fe])(?:{ws}(?!['\"]?CMD{end}){_PIPE_WORD_RE})?|--file=[^\s|;&<>]*+)"
    option = rf"(?!['\"]?--args{end})(?=['\"]?-){_PIPE_WORD_RE}"
    plain = rf"(?!['\"]?(?:CMD|RHOME){end})(?=['\"]?[^\s'\"-]){_PIPE_WORD_RE}"
    before = rf"(?:{ws}(?>{gd}|(?!{program}{end}){option}|{_PIPE_BLANK_WORD_RE}|{plain}))*+"
    after = rf"(?:{ws}{program}(?:{ws}(?>{gd}|{program}|{option}|{_PIPE_BLANK_WORD_RE}))*+)?"
    return rf"R{before}{after}{ws}CMD(?:{ws}BATCH(?:{ws}-{_PIPE_WORD_RE})*+)?"


_PIPE_PATH_PREFIX_RE = r"(?>(?:[a-zA-Z]:)?(?:[.\w~-]*+[/\\])*+)"
# Fork (2026-12-21): an assignment before the shell (`| BASH_ENV=/dev/stdin bash x.sh`, `| X=1 sh`) runs it too;
# its value is one shell word (`| X="a b" python3`, 2026-12-22).
_PIPE_ASSIGNMENT_RE = rf"(?=['\"]?[A-Za-z_]\w*+=){_PIPE_WORD_RE}"
_PIPE_WRAPPERS_RE = (
    rf"(?>{_PIPE_PATH_PREFIX_RE}(?:"
    + "|".join(_pipe_launcher_re(n, *f) for n, f in _PIPE_LAUNCHER_VALUE_FLAGS.items())
    + rf"|{_r_cmd_launcher_re()}|{_PIPE_ASSIGNMENT_RE})\s++)*+"
)
