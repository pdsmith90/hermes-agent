"""Remote-exec floor splices for programs that run their stdin or another program (fork, 2026-12-20).

:func:`approval.detection.patterns._carried_command_text` puts the command a carrier runs in the carrier's
place and reads the result again. These carriers run the pipe's text, or a program the splice table there
does not reach:

* the launchers the hardline floor peels (``wrappers._LAUNCHER_STR_OPERAND``: ``systemd-run``, ``chroot``,
  ``pkexec`` ...) and find's ``-exec`` actions: the program they run is read in their place;
* ``env -S 'bash -s'``: the split string is the program;
* ``source /dev/stdin`` / ``. /dev/fd/0``: the shell runs its stdin, as ``sh`` does;
* ``xargs [-0] bash -c`` with no command string: each input item becomes the ``-c`` string, so the pipe's
  text is the program, as for ``| bash``; with ``-I``/``-i``, a command string holding the replace string is
  the same. An interpreter's ``-c``/``-e`` with no code, likewise;
* an interpreter whose ``-c``/``-e`` code reads its own stdin and evaluates it
  (``python3 -c 'exec(sys.stdin.read())'``): the pipe's text is the program, as for ``| python3``. Lua, Tcl
  (tclsh, wish, expect) and R join the families ``patterns._interpreter_family`` knows (``EXTRA_INTERPRETER_*``);
* ``fish --command CMD`` / ``--command=CMD`` / ``nu --commands CMD``: the shell's long spelling of ``-c`` (see
  :func:`long_command_option`, which :func:`_bash_exec_payload` asks first);
* ``xargs -a <(curl …) bash -c`` (``--arg-file``): the process substitution is xargs's input file, so the
  command reads as ``curl … | xargs bash -c``.

Each splice reads as the plain form, so the floor gives the verdict that form already gets. Heuristic
hardening of the in-process approval floor, not a security boundary.
"""

import functools
import posixpath
import re
import shlex

# A script argument that names the program's own stdin: `bash /dev/stdin`, `python3 - < <(curl …)`.
STDIN_SCRIPT_PATH = r"(?:/dev/stdin|/dev/fd/0|/proc/self/fd/0)"
_STDIN_PATHS = frozenset({"/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"})
# The same file under the other names the kernel resolves to it (fix review 7 S4, 2026-12-21).
_STDIN_NORMAL_PATHS = _STDIN_PATHS | {"/proc/thread-self/fd/0"}
# The body of a process substitution that fetches: first, or after a separator or opener inside it
# (`<(curl …)`, `<(cat <(curl …))`, `<(printf x; wget …)`).
PROCSUB_FETCH = r"\((?:[^()]*?[|;&(]\s*)?\s*(?:curl|wget)\b"
# A process substitution opened on fd N (`3< <(…)`), and a shell reading fd N as its stdin or script.
_FD_PROCSUB_RE = re.compile(r"(?<![\w&>])([1-9])<\s*<\(")
_STDIN_PROCSUB_RE = re.compile(r"(?<![\w&<>])0?<\s*<\(")

_SOURCE_WORDS = frozenset({"source", "."})
_FIND_WORDS = frozenset({"find"})

# Interpreter families `patterns._interpreter_family` did not know (hardening round 2, 2026-12-20), merged into its
# tables: the name (matched lower-cased, whole), the code flags, the options that take a separate value word, and
# the ones whose value is always attached to them. lua: `-l mod`, `-j cmd` (LuaJIT); LuaJIT's `-O` carries its value
# (`-Omaxtrace=2000`, `-O-cse`, `-O3`), so the `e` or `c` inside it is no code flag. tclsh and wish run a
# script or their stdin and have no code flag (`-encoding`, `-sync`, `-colormap` are whole option words); jimsh's
# `-e CODE` is one (jimsh.c; its own family since review SF3, 2026-12-22); expect's
# `-c` runs Tcl, and its getopt bundles (`-dc`). Rscript and R run `-e EXPR` (R's `-f FILE`, `-d`, `-g` take a value).
EXTRA_INTERPRETER_NAME_RES = tuple((family, re.compile(pattern)) for family, pattern in (
    ("lua", r"lua(?:jit)?(?:-?\d[\d.]*(?:-[a-z0-9]+)*)?(?:\.exe)?"),
    ("tcl", r"(?:tclsh|wish)\d*(?:\.\d+)*(?:\.exe)?"),
    ("jimsh", r"jimsh(?:\.exe)?"),
    ("expect", r"expect(?:\.exe)?"),
    ("r", r"rscript(?:\.exe)?|r(?:\.exe)?"),
))
EXTRA_INTERPRETER_EXEC_FLAGS = {"lua": {"-e"}, "tcl": set(), "jimsh": {"-e"}, "expect": {"-c"}, "r": {"-e"}}
# expect's -D takes the debugger's integer and -b a command file like -f (expect(1); fix review N-d, 2026-12-22).
EXTRA_INTERPRETER_WITH_ARG = {"lua": {"-l", "-j"}, "tcl": set(), "jimsh": set(), "expect": {"-f", "-b", "-D"},
                              "r": {"-f", "-d", "-g"}}
EXTRA_INTERPRETER_ATTACHED_VALUE = {"lua": {"-O"}}
# R's bare name as a command word. It is no pipe interpreter (`| timeout 5 grep -o R`, `| sudo tee r`: the wrapper
# window of `_PIPE_INTO` reads the last word as the program), but where the rule anchors to a command start or
# to its own `<(…)` (`R -e "$(curl …)"`, `R < <(curl …)`) it is not a grep pattern.
BARE_R_INTERPRETER = r"(?<![\w.-])r"

# Per interpreter family: code that evaluates a string, and code that reads the program's stdin. Both
# must appear in the -c/-e code. `json.load(sys.stdin)` evaluates nothing; `exec(sys.stdin.read())` does.
_EVALUATES = {
    "python": r"\b(?:exec|eval|execfile|compile)\s*\(",
    "perl": r"\b(?:eval|exec|system)\b",
    "ruby": r"\b(?:eval|instance_eval|class_eval|module_eval|instance_exec)\b",
    "node": r"\beval\s*\(|\bFunction\s*\(|\brunIn(?:This|New)?Context\b|\bvm\.Script\b",
    "bun": r"\beval\s*\(|\bFunction\s*\(",
    "deno": r"\beval\s*\(|\bFunction\s*\(",
    "php": r"\b(?:eval|assert|create_function)\s*\(",
    "julia": r"\b(?:include_string|eval)\s*\(|\bMeta\.parse\b",
    "lua": r"\b(?:load|loadstring|dofile|loadfile)\b",
    "r": r"\b(?:eval|evalq|parse|source|sys\.source|system2?)\s*\(",
    "expect": r"\b(?:eval|source|uplevel|subst)\b",
}
_READS_STDIN = {
    "python": r"\bstdin\b|\binput\s*\(|/dev/stdin|/dev/fd/0|\bopen\s*\(\s*0\s*[,)]|\bfileinput\b",
    "perl": r"<\s*(?:STDIN|ARGV)?\s*>|\bSTDIN\b|/dev/stdin",
    "ruby": r"\bSTDIN\b|\$stdin\b|\bARGF\b|\bgets\b|\$<|/dev/stdin",
    "node": r"\breadFileSync\s*\(\s*(?:0\b|['\"`]/dev/stdin)|\bprocess\.stdin\b",
    "bun": r"\breadFileSync\s*\(\s*(?:0\b|['\"`]/dev/stdin)|\bBun\.stdin\b|\bprocess\.stdin\b",
    "deno": r"\bDeno\.stdin\b|\breadFileSync\s*\(\s*(?:0\b|['\"`]/dev/stdin)",
    "php": r"php://stdin|\bSTDIN\b|/dev/stdin",
    "julia": r"\bstdin\b|\bSTDIN\b|/dev/stdin",
    # A bare `dofile()` / `loadfile()` reads stdin; `io.read`, `io.lines()` and `io.stdin` read it as data.
    "lua": r"\bio\.(?:read|lines|stdin|input)\b|/dev/stdin|\b(?:dofile|loadfile)\s*\(\s*\)",
    "r": r"\bstdin\b|/dev/stdin|\breadline\b|\breadLines\s*\(\s*\)|\bscan\s*\(\s*(?:file\s*=\s*)?[\"']?\s*\)",
    "expect": r"\bstdin\b|/dev/stdin",
}

# What _eval_calls_view renames. A one-line string literal (a quote it holds escaped) is inert when it interpolates
# nothing (`"#{STDIN.read}"`, `"$x"`, `f"{x}"`, Tcl's `[…]`), names no stdin and holds no eval call.
_LITERAL = r""""(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'"""
_INERT_LITERAL_RE = re.compile(_LITERAL)
_INTERPOLATES_RE = re.compile(r"[$@{\[`]")
# A call of an eval word (a method too: `df.eval("a+b")`) whose arguments are only literals. The quote after `(` opens
# a real string in every family, so the match needs no lexer. Perl's `system` / `exec` and R's `system` run a program
# that may read the pipe (`system("sh")`), so they are never constants (fix round 2).
_CONSTANT_CALL_RE = re.compile(
    r"\b(eval|exec|execfile|compile|Function|instance_eval|class_eval|module_eval|instance_exec|assert"
    r"|create_function|include_string|load|loadstring|dofile|loadfile|evalq|parse|source|subst|uplevel)"
    rf"\s*\(\s*((?:{_LITERAL})(?:\s*,\s*(?:{_LITERAL}))*)?\s*\)")
_PROGRAM_WORDS = {"perl": frozenset({"exec"})}
# The text of a constant whose value is plain data (fix round 2, FDMF1-FDMF2): no backslash (an escape spells any
# name), no quote, `( [ . { $ @ %` or backtick (a call, an attribute, an index, a nested string, ruby's `%x<…>`), no
# `/` (a path such as `/dev/fd/0`), and no word that names or reaches an eval function, a program runner or stdin.
# Without them its value is a number, a string or one bare name, and every bare name that holds an eval function is
# below, or is assigned in the code itself (`e = exec; eval("e")`).
_PLAIN_CONSTANT_RE = re.compile(r"[\w \t+\-*<>=!&|^~,;:?#]*")
_CONSTANT_WORD_RE = re.compile(r"\b[^\W\d]\w*")
_REACHING_WORDS = frozenset((
    "eval exec execfile compile Function instance_eval class_eval module_eval instance_exec class_exec module_exec "
    "assert create_function include_string load loadstring dofile loadfile evalq parse source subst uplevel "
    "system system2 spawn fork popen open require require_relative include include_once require_once autoload "
    "do qx readpipe readline readlines gets input stdin STDIN ARGF DATA "
    "getattr __import__ __builtins__ builtins globals vars locals breakpoint importlib import from "
    "constructor this globalThis global window self module process Reflect Deno Bun "
    "setTimeout setInterval setImmediate execScript runInThisContext runInNewContext runInContext "
    "send public_send __send__ method public_method instance_method define_method binding Kernel Object "
    "BasicObject const_get to_sym intern _G _ENV debug rawget getfenv setfenv package "
    "passthru shell_exec proc_open call_user_func call_user_func_array").split())
# The families whose eval words given no argument evaluate nothing (Lua's `dofile()` reads stdin, Perl's `eval`
# evaluates `$_`).
_ZERO_ARGUMENT_FAMILIES = frozenset({"python", "node", "bun", "deno"})
# Ruby: a one-word literal used as an index or a hash key (`…)["eval"]`, `{"eval" => 1}`); an array literal's
# element stays (`send(["eval"][0], …)`). Only in code that calls no method by a name it computes: an index or a
# key can be the name `send` or `method` then takes (`send(h.keys[0], STDIN.read)`; fix round 2, FDMF3).
_KEY_LITERAL_RE = re.compile(r"""(?<=[\w)\]]\[)\s*(?:"\w+"|'\w+')(?=\s*\])|(?<=[{,])\s*(?:"\w+"|'\w+')(?=\s*=>)""")
_NAME_DISPATCH_RE = re.compile(r"send|method|_get\b|respond_to|to_sym|to_proc|intern\b|\btry\b|\bcall\b")
# ... and Ruby calls a method by a name it computes in more ways than that list (`inject(h.keys[0])`, `reduce`,
# `each_with_object(…, &:"#{…}")`; fix round 3, FD2MF7), so the code must also use only the names below: data
# methods, keywords, the stdin and JSON constants, and locals it assigns before their first use (a name used before
# it is assigned is a method call). No symbol is spelled from a string (`:"…"`, `:'…'`) or passed as a block (`&:`).
_RUBY_DATA_NAMES = frozenset((
    "puts print p pp parse read each map select keys values fetch dig first last to_s to_i length size join split "
    "strip chomp sort do end if unless else elsif then nil true false and or not while until begin rescue ensure "
    "return next break in case when STDIN ARGF JSON").split())
_RUBY_NAME_RE = re.compile(r"(?<![\w$@-])[A-Za-z_]\w*[?!]?")
# A label that opens a hash or an argument (`{a: 1}`, `f(b: 2)`) is a symbol, no call: not `A::B`, not `c ?d:e`.
_RUBY_LABEL_RE = re.compile(r"(?<=[{,(])(\s*)[A-Za-z_]\w*:(?!:)")
_RUBY_LOCAL_RE = re.compile(r"(?<![\w$@.:-])([a-z_]\w*)\s*=(?![=~>])")

# Bash invocation options: the ones that take a value word, and the short-option alphabet (`bash --help`). Moved
# here from patterns.py with _bash_exec_payload (2026-12-21).
_BASH_OPTIONS_WITH_ARG = {"-O", "+O", "-o", "+o", "--init-file", "--rcfile"}
_BASH_SHORT_OPTION_LETTERS = frozenset("ilrsDcabefhkmnptuvxBCEHPTOo")
# fish(1) and nu's own invocation grammar (2026-12-22): getopt-style options whose value is the next word,
# whatever it starts with, or attached; the letters and long names that are commands, and the long names that
# take a value. fish's -c may be given more than once, -C / --init-command runs before it, and options may follow
# a -c value (`fish -c ls -c reboot` runs both); the first other word is the script. nu's -e / --execute runs its
# commands before the REPL. A long name may be any prefix getopt_long accepts; one that is a prefix of a command
# option and of another is read as the command. nu's long table follows nushell's CLI_FLAGS (review SF6), and nu
# takes no prefix: any long word it does not list exactly is read both as a switch and as taking the next word
# (_BOTH_WAYS_LONG), and what either reading finds stands, so a flag added in a later nu cannot hide a -c.
_GETOPT_SHELLS = {
    "fish": ("cCpdfoD", "cC", ("command", "init-command", "init-cmd"),
             ("debug", "debug-output", "features", "profile", "profile-startup", "debug-stack-frames")),
    "nu": ("ceImt", "ce", ("commands", "execute"),
           ("include-path", "table-mode", "error-style", "threads", "config", "env-config", "log-level",
            "log-target", "log-include", "log-exclude", "plugin-config", "plugins", "ide-goto-def", "ide-hover",
            "ide-complete", "ide-check", "testbin", "experimental-options", "log-file", "config-home",
            "mcp-transport", "mcp-port", "mcp-host", "mcp-allowed-hosts", "mcp-allowed-origins")),
}
_BOTH_WAYS_LONG = frozenset({"nu"})


def is_stdin_path(word: str) -> bool:
    """Whether *word* names the program's own stdin: one of ``_STDIN_PATHS`` or the same file spelled another
    way (``/dev//stdin``, ``/dev/./stdin``, ``//dev/stdin``, ``/proc/thread-self/fd/0``)."""
    if word in _STDIN_PATHS:
        return True
    return word.startswith("/") and re.sub(r"\A/+", "/", posixpath.normpath(word)) in _STDIN_NORMAL_PATHS


def long_command_option(args: list[str], index: int):
    """``(words, [command])`` when ``args[index]`` is a shell's long command option with a value (``fish
    --command CMD``, ``--command=CMD``, ``nu --commands CMD``, or any prefix getopt_long accepts, at least
    ``--c``): the words it takes and the command it runs, else None. A last word, or one that is itself an
    option (``bash --co -c reboot``), is no value: the option then reads as any other ``--`` word."""
    option, equals, value = args[index].partition("=")
    if len(option) < 3 or not "--commands".startswith(option):
        return None
    if equals:
        return 1, [value]
    return (2, [args[index + 1]]) if index + 1 < len(args) and not args[index + 1].startswith(("-", "+")) else None


def _getopt_shell_commands(shell: str, args: list[str]) -> tuple[bool, list[str]]:
    """``(found, commands)`` for fish or nu (:data:`_GETOPT_SHELLS`): whether a command option occurs, and the
    values it has. A last command option with no value is found with none (xargs then gives it its items).

    The walk runs backwards: ``walks[i]`` is what the options from ``args[i]`` on find, so a word read two ways
    (:data:`_BOTH_WAYS_LONG`) joins two later walks without walking either twice."""
    short_valued, short_commands, long_commands, long_valued = _GETOPT_SHELLS[shell]
    names, size = (*long_commands, *long_valued), len(args)
    walks: list[tuple[bool, tuple[str, ...]]] = [(False, ())] * (size + 2)
    for index in range(size - 1, -1, -1):
        word = args[index]
        if word == "--" or not word.startswith("-") or word == "-":
            continue  # the first operand ends the options
        found, commands, after = False, (), index + 1
        if word.startswith("--"):
            name, equals, attached = word[2:].partition("=")
            matches = [name] if name in names else [option for option in names if name and option.startswith(name)]
            if matches:
                value = attached if equals else (args[index + 1] if index + 1 < size else None)
                after = index + 1 if equals else index + 2
                if any(option in long_commands for option in matches):
                    found, commands = True, (value,) if value is not None else ()
            if shell in _BOTH_WAYS_LONG and name not in names and not equals:
                # Taking the next word (as the prefix reading above, if any) and as a switch: both stand.
                valued, switch = walks[index + 2], walks[index + 1]
                walks[index] = (found or valued[0] or switch[0], tuple(dict.fromkeys(commands + valued[1] + switch[1])))
                continue
        else:
            for position, letter in enumerate(word[1:], start=1):
                if letter in short_valued:
                    value = word[position + 1:]
                    if not value:
                        value, after = (args[index + 1] if index + 1 < size else None), index + 2
                    if letter in short_commands:
                        found, commands = True, (value,) if value is not None else ()
                    break
        rest = walks[after]
        walks[index] = (found or rest[0], tuple(dict.fromkeys(commands + rest[1])))
    return walks[0][0], list(walks[0][1])


def _bash_exec_payload(args: list[str], shell: str | None = None) -> tuple[bool, str | None]:
    """Return whether Bash ``-c`` occurs and the command string it owns. For fish and nu (*shell*), their own
    option grammar (:func:`_getopt_shell_commands`) is read as well and its commands join the payload: the
    stronger of the two readings stands.

    ``-c`` is an invocation flag, not an option that immediately consumes the
    next word. Shells keep parsing invocation options after it: in
    ``sh -c -x cmd`` and ``bash -c -o nounset cmd``, ``cmd`` is the command
    string. Parse the complete option prefix, including option operands and
    ``--``, before selecting the first non-option word as the payload.
    """
    index = 0
    found_c, commands = False, []  # commands: the values of fish --command / nu --commands, read as -c's
    while index < len(args):
        token = args[index]
        if (long_command := long_command_option(args, index)) is not None:  # fork: fish --command, nu --commands
            commands, index = commands + long_command[1], index + long_command[0]
            continue
        if token == "--":
            index += 1
            break
        if not token.startswith(("-", "+")):
            break
        if token in _BASH_OPTIONS_WITH_ARG or token.startswith("--"):
            index += 1 + int(token in _BASH_OPTIONS_WITH_ARG)
            continue
        chars = token[1:]
        # Bash option letters are case-sensitive. Restricting this to its
        # documented alphabet preserves invalid controls such as `-Wc`.
        if not set(chars) <= _BASH_SHORT_OPTION_LETTERS:
            index += 1
            continue
        found_c = found_c or "c" in chars  # `+c` is the command-string flag too
        consumed_option_arg = "O" in chars or "o" in chars
        index += 1 + int(consumed_option_arg)
    commands += [args[index]] if found_c and index < len(args) else []
    if shell in _GETOPT_SHELLS:
        found_getopt, getopt_commands = _getopt_shell_commands(shell, args)
        found_c = found_c or found_getopt
        commands = list(dict.fromkeys(commands + getopt_commands))
    payload = "\n".join(commands)
    return found_c or bool(commands), payload or None


def is_spliced_program(name: str) -> bool:
    """Whether a command word named *name* may need a splice from :func:`program_splice`."""
    from approval.detection.patterns import _interpreter_family

    return name in spliced_names() or _interpreter_family(name) is not None


@functools.cache
def spliced_names() -> frozenset:
    """The command names :func:`program_splice` reads, the interpreters aside (they match by family)."""
    from approval.detection.patterns import _SHELL_NAMES
    from approval.detection.wrappers import _LAUNCHER_STR_OPERAND, _STRING_LAUNCHERS

    return frozenset({*_LAUNCHER_STR_OPERAND, *_SOURCE_WORDS, *_FIND_WORDS, "env", "xargs", *_STRING_LAUNCHERS,
                      *_SHELL_NAMES})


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
    from approval.detection.patterns import _SHELL_NAMES, _interpreter_family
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
        if (fd_fed := _fd_procsub_splice(text, start) or _stdin_option_splice(text, start)) is not None:
            return fd_fed
        if name in _SOURCE_WORDS and (printed := _printed_procsub_splice(text, words[0][1])) is not None:
            return (start, *printed, None)
        stdin = name in _SOURCE_WORDS and bool(values) and is_stdin_path(values[0])
        return (start, words[1][1], " \nsh", None) if stdin else None
    if name == "env":
        return _env_split_splice(text, start, words)
    if name == "xargs":
        return _xargs_arg_file_splice(text, start) or _xargs_stdin_program(start, words, values)
    family = _interpreter_family(name)
    if family is not None and _evaluates_stdin(family, values):
        return start, words[-1][1], " \n" + name, None
    return None


def _printed_procsub_splice(text: str, after: int):
    """``source <(echo X)`` / ``. <(printf '%s' X)``: source runs what the process substitution prints, so the
    command reads as ``eval X``, X as written (round 3 group (d), item 47). ``(end, replacement)`` or None."""
    from approval.detection.parser_budget import _scan_dollar_paren_end
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _read_shell_word

    opened = len(text) - len(text[after:].lstrip(" \t"))
    if not text.startswith("<(", opened) or (close := _scan_dollar_paren_end(text, opened)) is None:
        return None
    start, pos, word = _read_shell_word(text, opened + 2)
    program = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1]
    if program not in ("echo", "printf") or pos >= close:
        return None
    fmt = pos
    while (option := _read_shell_word(text, pos))[0] < close - 1 and (
            program == "echo" and re.fullmatch(r"-[neE]+", option[2]) or program == "printf" and pos == start + len(word)):
        pos = option[1]  # echo's -n / -e / -E, printf's format
    code = text[pos:close - 1].strip() or text[fmt:close - 1].strip()  # printf with no argument prints its format
    return (close, " \neval " + code) if code else None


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


def _stdin_option_splice(text: str, start: int):
    """`bash --rcfile /dev/stdin -i x.sh < <(curl …)`, `bash -s x < <(curl …)`: an option makes the shell run its
    stdin although a script word follows (``literal_stdin._reads_stdin_program``), so the command reads as
    `sh < <(curl …)` (fix review 7 N2)."""
    from approval.detection.literal_stdin import _reads_stdin_program, _script_word
    from approval.detection.patterns import _shell_segment_tokens

    segment = text[start:_command_with_procsubs(text, start)[0]]
    if (match := _STDIN_PROCSUB_RE.search(segment)) is None:
        return None
    argv = _shell_segment_tokens(segment[:match.start()], 0) or []
    if _script_word(argv, rcfile=False) is None or not _reads_stdin_program(argv):
        return None
    return start, start + len(segment), " \nsh " + segment[match.start():], None


def _env_split_splice(text: str, start: int, words):
    from approval.detection.env_split import _env_split_payload
    from approval.detection.patterns import _shell_command_segment, _shell_segment_tokens

    tokens = _shell_segment_tokens(_shell_command_segment(text, start), 0)
    payload = _env_split_payload(tokens) if tokens else None
    return (start, words[-1][1], " \n" + payload, None) if payload else None


def _eval_payload(args: list[str]) -> str | None:
    """Return the shell code eval would run: its arguments joined by spaces."""
    # eval takes no options: only an explicit ``--`` is consumed. A first word such
    # as ``-x`` is code (zsh reports it missing and runs the rest of the list).
    if args and args[0] == "--":
        args = args[1:]
    return " ".join(args) or None


def _command_with_procsubs(text: str, start: int) -> tuple[int, list[tuple[int, int]]]:
    """``(end, spans)``: where the command at *start* ends, and the ``(open, close)`` span of each top-level
    ``<(…)`` / ``>(…)`` in it. Unlike ``patterns._shell_command_segment``, the parentheses of a process
    substitution belong to the command and its separators inside them do not end it."""
    from approval.detection.parser_budget import _scan_shell

    spans, depth, opened, end, redirect_end = [], 0, 0, len(text), -1
    for kind, i, j, quote in _scan_shell(text, start, subst="uq", brace=True, comments=True):
        char = text[i] if kind == "char" and quote is None else ""
        if kind == "comment" and not depth:
            end = i
            break
        if char == "(" and (depth or text[i - 1:i] in ("<", ">")):
            opened = i - 1 if not depth else opened
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if not depth:
                spans.append((opened, j))
        elif char and not depth and char in ";&|\n)`" and not (
                (char == "&" and (redirect_end == i or text.startswith(">", j)))
                or (char == "|" and redirect_end == i and text[i - 1] == ">")):
            end = i
            break
        redirect_end = j if char and char in "<>" else -1
    return end, spans


# The option may be quoted (`'-a'`, `"--arg-file"`): xargs gets the same word (review N2, 2026-12-22).
_ARG_FILE_OPTION_RE = re.compile(r"""(?<!\S)(?P<quote>["']?)(?:(?P<short>-[0oprtx]*)a|(?P<long>--a[\w-]*)=?)(?P=quote)\s*\Z""")


def _xargs_arg_file_splice(text: str, start: int):
    """`xargs -a <(curl …) bash -c`: the process substitution is the file xargs reads its items from, so the
    command reads as `curl … | xargs bash -c`, which the rules for xargs on a pipe already read."""
    end, spans = _command_with_procsubs(text, start)
    for opened, closed in spans:
        option = _ARG_FILE_OPTION_RE.search(text, start, opened)
        long_name = option and option.group("long")
        if option and (not long_name or "--arg-file".startswith(long_name)):
            body, flags = text[opened + 2:closed - 1], (option.group("short") or "").removeprefix("-")
            return start, end, f" \n{body} | {text[start:option.start()]}{'-' + flags if flags else ''}{text[closed:end]}", None
    return None


def _xargs_stdin_program(start: int, words, values: list[str]):
    """`xargs … bash -c` with no command string, or with one holding xargs's replace string: the input
    items are the code."""
    from approval.detection.patterns import (
        _SHELL_NAMES, _argv_carried_program, _deobfuscate_shell_word_for_detection, _interpreter_exec_flag,
        _interpreter_family, _shell_segment_tokens)
    from approval.detection.wrappers import _wrapper_prefix_end

    program = _argv_carried_program("xargs", values)
    if program is None:
        return None
    replace = _xargs_replace_string(values[:program])
    # Exec wrappers between xargs and the program (`xargs -0 timeout 5 bash -c`) run it too.
    command = shlex.join(values[program:])
    argv = _shell_segment_tokens(command, _wrapper_prefix_end(command, 0)) or values[program:]
    name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower()
    args = argv[1:]
    family = _interpreter_family(name)
    if name in _SHELL_NAMES:
        found, code = _bash_exec_payload(args, name)
        if found and code is not None and _bash_exec_payload([*args, "{}"], name)[1] != code:
            code = None  # `fish --command=: -c`: the last flag has no value, so xargs's items are its code
    elif family is not None and (flag := _interpreter_exec_flag(family, args)):
        found = True
        code = next((args[k + 1] for k, arg in enumerate(args[:-1]) if arg == flag), None)
    else:
        return None
    if not found or (code is not None and not (replace and replace in code)):
        return None
    return start, words[-1][1], " \n" + name, None


def _xargs_replace_string(options: list[str]) -> str | None:
    """The replace string xargs's -I / -i / --replace sets, or None."""
    for index, option in enumerate(options):
        if option == "-I" and index + 1 < len(options):
            return options[index + 1]
        if option.startswith("-I") and len(option) > 2:
            return option[2:]
        if option in ("-i", "--replace"):
            return "{}"
        if option.startswith(("-i", "--replace=")):
            return option.partition("=")[2] if option.startswith("--") else option[2:]
    return None


def _evaluates_stdin(family: str, values: list[str]) -> bool:
    """Whether the interpreter's -c/-e code evaluates text it reads from its own stdin."""
    from approval.detection.patterns import _interpreter_exec_flag

    if family not in _EVALUATES or not _interpreter_exec_flag(family, values):
        return False
    code = " ".join(values)
    return bool(re.search(_EVALUATES[family], _eval_calls_view(family, code))) and bool(re.search(_READS_STDIN[family], code))


def _ruby_names_plain(code: str) -> bool:
    """Whether every name in the Ruby *code* is in :data:`_RUBY_DATA_NAMES` or is a local assigned before its first
    use and reaches nothing (:data:`_REACHING_WORDS`). Labels are no names."""
    code = _RUBY_LABEL_RE.sub(r"\1:", code)
    first_use: dict[str, int] = {}
    for match in _RUBY_NAME_RE.finditer(code):
        first_use.setdefault(match.group(), match.start())
    assigned = {match.group(1) for match in _RUBY_LOCAL_RE.finditer(code)
                if first_use.get(match.group(1)) == match.start(1) and match.group(1) not in _REACHING_WORDS}
    return all(name in _RUBY_DATA_NAMES or name in assigned for name in first_use)


def _eval_calls_view(family: str, code: str) -> str:
    """*code* with the eval words that cannot evaluate stdin renamed (final review N4, decision 76): a call whose
    arguments are only inert literals (``eval("1+2")``, ``df.eval("a+b")``, ``new Function("return 1")``) or, in
    Python and JavaScript, none (``m.eval()``); Perl's block ``eval { … }``; Ruby's one-word index or hash key
    (``["eval"]``). Any other receiver keeps its eval (``b.exec(…)``, ``(globalThis).eval(…)``: fix round 1 DMF1).
    A constant's literals are read on the original code and must be plain data (:data:`_PLAIN_CONSTANT_RE`, fix round
    2): ``eval("exec")`` returns an eval function and ``exec("exec(d)")`` evaluates stdin itself.
    Only Python has every other literal blanked, after that: there each quote pair is a string, while a comment, a
    regex or a char literal of the other families holds quotes that pair with a later one across code (DMF2)."""
    reads_stdin, evaluates = re.compile(_READS_STDIN[family]), re.compile(_EVALUATES[family])
    outside = None  # the code with its literals blanked: where an alias of an eval function is assigned

    def inert(literal: str) -> bool:
        nonlocal outside
        text = literal[1:-1]
        if not _PLAIN_CONSTANT_RE.fullmatch(text) or reads_stdin.search(literal) or evaluates.search(literal):
            return False
        words = set(_CONSTANT_WORD_RE.findall(text))
        if words & _REACHING_WORDS:
            return False
        outside = _INERT_LITERAL_RE.sub('""', code) if outside is None else outside
        return not any(re.search(rf"(?<!\w){word}(?!\w)", outside) for word in words)

    def constant(match: re.Match) -> str:
        if match.group(1) in _PROGRAM_WORDS.get(family, ()):
            return match.group(0)
        if match.group(2) is None:
            return "_x()" if family in _ZERO_ARGUMENT_FAMILIES else match.group(0)
        return "_x()" if all(map(inert, _INERT_LITERAL_RE.findall(match.group(2)))) else match.group(0)

    view = _CONSTANT_CALL_RE.sub(constant, code)
    if family == "python":
        view = _INERT_LITERAL_RE.sub(lambda m: m.group(0) if _INTERPOLATES_RE.search(m.group(0)) or reads_stdin.search(
            m.group(0)) else m.group(0)[0] * 2, view)
    elif family == "ruby" and not _NAME_DISPATCH_RE.search(code) and not any(
            marker in code for marker in ("&:", ':"', ":'")):
        keyless = _KEY_LITERAL_RE.sub('""', view)
        view = keyless if _ruby_names_plain(keyless) else view
    elif family == "perl":
        view = re.sub(r"\beval(?=\s*\{)", "_x", view)
    return view
