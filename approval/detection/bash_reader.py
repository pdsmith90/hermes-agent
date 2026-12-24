"""One reading of a bash command, as bash reads it (hardening round 3 group (d), decisions 82-84 and 86, 2026-12-23).

The numeric fetch reading (:func:`approval.detection.arith_code.arithmetic_fetch`) and the prefix grammar before a
data heredoc (:func:`first_foreign_command`) share the word reader here: quotes and escapes removed, expansions kept
apart, comments skipped where bash skips them, heredoc bodies stepped over. Both read closed lists of what may appear;
text this reader does not take raises :class:`Refused`, and both callers fail closed.

:func:`read_command` reads the commands that may run before a numeric fetch (decision 82): the top-level items (split
at ``;``, ``&&``, ``||`` and a line break) from the start through the fetch's own, all of the text when that item is
backgrounded (a ``&`` at any depth in it too) or piped or a function body holds the fetch, and each item whole (a loop
or ``if`` around the fetch too). What runs there must be on :data:`_BUILTINS`, the item-84 program forms, ``set`` with error and trace options,
``[`` / ``test`` with :data:`_UNARY` and :data:`_BINARY`, ``[[ … ]]``, ``(( … ))``, ``let``, ``declare -i``, a loop,
a group, or a function defined before (its body read too), with literal words and the read-only expansions of
:meth:`_Checker.expansion`. Names are read as arithmetic only where bash evaluates it (:meth:`_Checker.arith_raw`),
and so is every value the text gives a name it reads there; a name may be assigned when it is not one of bash's own
(:data:`_BASH_VARIABLES`) and no loader or fetch program reads it (:data:`_PROGRAM_PREFIXES`; decision 83).
"""

import bisect
import functools
import re


class Refused(Exception):
    """Text this reading does not take (a syntax it does not read, an unclosed quote or substitution)."""


# Bash 5.3's own variables (`man bash`, Shell Variables, with the special `_`): assigning one changes what bash runs
# or how it reads words (PATH, BASH_CMDS, BASH_ENV, IFS, PS4). A fixed list (decision 83).
_BASH_VARIABLES = frozenset((
    "_ auto_resume BASH BASH_ALIASES BASH_ARGC BASH_ARGV BASH_ARGV0 BASH_CMDS BASH_COMMAND BASH_COMPAT BASH_ENV "
    "BASH_EXECUTION_STRING BASH_LINENO BASH_LOADABLES_PATH BASH_MONOSECONDS BASHOPTS BASHPID BASH_REMATCH BASH_SOURCE "
    "BASH_SUBSHELL BASH_TRAPSIG BASH_VERSINFO BASH_VERSION BASH_XTRACEFD CDPATH CHILD_MAX COLUMNS COMP_CWORD COMP_KEY "
    "COMP_LINE COMP_POINT COMPREPLY COMP_TYPE COMP_WORDBREAKS COMP_WORDS COPROC DIRSTACK EMACS ENV EPOCHREALTIME "
    "EPOCHSECONDS EUID EXECIGNORE FCEDIT FIGNORE FUNCNAME FUNCNEST GLOBIGNORE GLOBSORT GROUPS histchars HISTCMD "
    "HISTCONTROL HISTFILE HISTFILESIZE HISTIGNORE HISTSIZE HISTTIMEFORMAT HOME HOSTFILE HOSTNAME HOSTTYPE IFS IGNOREEOF "
    "INPUTRC INSIDE_EMACS LANG LC_ALL LC_COLLATE LC_CTYPE LC_MESSAGES LC_NUMERIC LC_TIME LINENO LINES MACHTYPE MAIL "
    "MAILCHECK MAILPATH MAPFILE OLDPWD OPTARG OPTERR OPTIND OSTYPE PATH PIPESTATUS POSIXLY_CORRECT PPID PROMPT_COMMAND "
    "PROMPT_DIRTRIM PS0 PS1 PS2 PS3 PS4 PWD RANDOM READLINE_ARGUMENT READLINE_LINE READLINE_MARK READLINE_POINT REPLY "
    "SECONDS SHELL SHELLOPTS SHLVL SRANDOM TIMEFORMAT TMOUT TMPDIR UID").split())
# Names an inherited, exported variable of the same name hands to the loader or a fetch-stage program (a narrowing
# of decision 83: `LD_PRELOAD`, `CURL_HOME`, `WGETRC`, `XDG_CONFIG_HOME`, `SSLKEYLOGFILE`, `GREP_OPTIONS`).
_PROGRAM_PREFIXES = ("LD_", "CURL", "WGET", "SYSTEM_WGETRC", "XDG_", "SSL", "GCONV_PATH", "LOCPATH", "GREP_", "JQ_",
                     "GLIBC_TUNABLES", "MALLOC_")
# Bash's variables arithmetic may read but not assign.
_READ_ONLY = frozenset({"SECONDS", "RANDOM", "SRANDOM", "EPOCHSECONDS", "LINENO"})
# The commands that may run before a numeric fetch (fix round 3's list, `:`): they set nothing and start nothing.
_BUILTINS = frozenset({"echo", "printf", "sleep", "true", "false", "exit", "return", "break", "continue", "cd", ":"})
# Programs a function may not be named after: the fetch stage's and `seq`.
_TRUSTED = frozenset({"curl", "wget", "wc", "grep", "egrep", "fgrep", "jq", "head", "tail", "uniq", "cut", "tr",
                      "column", "cat", "seq"})
_UNARY = frozenset("-a -b -c -d -e -f -g -h -k -p -r -s -t -u -w -x -G -L -N -O -S -z -n -o -v -R".split())
_ARITH_OPERATORS = frozenset({"-eq", "-ne", "-lt", "-le", "-gt", "-ge"})
_BINARY = frozenset({"=", "==", "!=", "<", ">", "-nt", "-ot", "-ef"}) | _ARITH_OPERATORS
_SET_OPTION_RE = re.compile(r"[-+][euxo]+|pipefail|errexit|nounset|xtrace")
_CARRIER_OPTION_RE = re.compile(r"-[ceuxo]+|pipefail|errexit|nounset|xtrace")
_RESERVED = frozenset({"if", "then", "elif", "else", "fi", "while", "until", "do", "done", "for", "in", "{", "}", "!",
                       "[[", "]]", "function", "case", "esac", "select", "coproc", "time"})
_NAME_RE = re.compile(r"[A-Za-z_]\w*")
_LOWER_NAME_RE = re.compile(r"[a-z_][a-z0-9_]*")
_FUNCTION_NAME_RE = re.compile(r"[a-z_][a-z0-9_-]*")
_FUNCTION_PARENS_RE = re.compile(r"[ \t]*\([ \t]*\)")
_DEFAULT_RE = re.compile(r"([A-Za-z_]\w*):?-([\w./,:=+%@~ -]*)")
_SEQ_RE = re.compile(r"[ \t]*seq[ \t]+\d+(?:[ \t]+\d+)?[ \t]*")
# A printf directive that only prints (RDMF4): no `%n` (it assigns the count so far to a name), no `*` (an argument
# read as a number), no `%(…)T`; flags, a width and a precision in digits.
_PRINTF_DIRECTIVE_RE = re.compile(r"%[-+ #0]*[0-9]*(?:\.[0-9]*)?[sdiuxXocbqfeEgG%]")
# Where bash keeps the text it runs, for a command that would run it again (RDMF6), and what runs a text again.
_OWN_TEXT_RE = re.compile(r"BASH_(?:EXECUTION_STRING|COMMAND|SOURCE|ARGV)|/proc/|/dev/fd/")
_RERUNS = frozenset({"trap", "source", "fc", "history", "exec"})
_SHELLS = frozenset({"bash", "sh", "dash", "zsh", "ksh", "mksh", "ash", "busybox"})
_COMMAND_START = frozenset({"command", "builtin", "if", "then", "elif", "else", "while", "until", "do", "{", "!",
                            "time"})
# Programs that run a later word of their command as a program (not a closed list: the code a shell would run must
# still come from somewhere, and where bash keeps the command's own text is read everywhere).
_WRAPPERS = frozenset({"env", "nohup", "nice", "timeout", "setsid", "stdbuf", "ionice", "chrt", "taskset", "sudo",
                       "doas", "xargs", "-exec", "-execdir", "-ok", "-okdir", "parallel", "watch", "flock", "unshare",
                       "nsenter", "chroot", "su", "runuser", "script"})
_ASSIGNMENT_WORD_RE = re.compile(r"[A-Za-z_]\w*(?:\[[^]]*\])?\+?=")
_FD_RE = re.compile(r"\d+(?=[<>])")
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*)(\[)?")
_ARITH_TOKEN_RE = re.compile(r"[ \t\n]+|0[xX][0-9A-Fa-f]+|\d+#[0-9A-Za-z@_]+|\d+|([A-Za-z_]\w*)|[-+*/%<>=!&|^~?:,()\[\]]")
_ARITH_ASSIGNS_RE = re.compile(r"[ \t]*(?:(?:[-+*/%&^|]|<<|>>)?=(?!=)|\+\+|--)")
# Unquoted characters that hold no glob, brace, expansion or quote: an unquoted fetch-stage `$name` value (decision
# 82) and the unquoted part of each prefix-grammar word (decision 86).
_PLAIN_CHARS_RE = re.compile(r"[\w./,:=+%@~-]*")
_PREFIX_COMMANDS = frozenset({"mkdir", "echo", "printf", "set", "touch", "rm", "ls", "true", ":"})
_PREFIX_SEPARATORS = frozenset({";", "&&", "||", "|", "|&", "\n"})
_OPERATORS = (";;&", "&>>", "<<<", "<<-", "&&", "||", ";;", ";&", "|&", "&>", "<<", ">>", "<&", ">&", "<>", ">|",
              ";", "&", "|", "(", ")", "<", ">")
_REDIRECTIONS = frozenset({"&>>", "<<<", "<<-", "&>", "<<", ">>", "<&", ">&", "<>", ">|", "<", ">"})
_META = frozenset(" \t\n;&|()<>")
_MAX_DEPTH = 64


class Expansion:
    """A ``$…`` or backtick expansion: *kind* var, special, default, arith, cmd, tick or other."""

    __slots__ = ("end", "inner", "kind", "name", "nested", "start")

    def __init__(self, kind, start, end, name=None, inner=None, nested=()):
        self.kind, self.start, self.end, self.name, self.inner, self.nested = kind, start, end, name, inner, nested


class Word:
    """A word: its quote-removed *value* (expansions keep their text), whether any of it was quoted, its unquoted
    characters, and its expansions."""

    __slots__ = ("end", "expansions", "quoted", "start", "unquoted", "value")

    def __init__(self, start, end, value, quoted, unquoted, expansions):
        self.start, self.end, self.value, self.quoted, self.unquoted = start, end, value, quoted, unquoted
        self.expansions = expansions

    @property
    def literal(self) -> bool:
        """A literal after quote removal: no expansion, no unquoted glob or brace."""
        return not self.expansions and not any(char in self.unquoted for char in "*?[{}")

    @property
    def plain(self) -> bool:
        """Unquoted, with no expansion: a command name or a reserved word (``[[``, ``{``, ``[``)."""
        return not self.quoted and not self.expansions


def _close(text: str, k: int, opener: str = "(", closer: str = ")") -> int:
    """The offset of the *closer* that balances an *opener* just before *k*, quotes, escapes and substitutions
    stepped over."""
    depth, n = 1, len(text)
    while k < n:
        char = text[k]
        if char == "\\":
            k += 2
            continue
        if char == "'":
            close = text.find("'", k + 1)
            if close < 0:
                raise Refused
            k = close + 1
            continue
        if char == '"':
            k = _double_end(text, k + 1)
            continue
        if char == "`":
            k = _tick_end(text, k)
            continue
        if char == "$" and text.startswith(("$(", "${", "$["), k):
            pair = {"(": ")", "{": "}", "[": "]"}[text[k + 1]]
            k = _close(text, k + 2, text[k + 1], pair) + 1
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return k
        k += 1
    raise Refused


def _double_end(text: str, k: int) -> int:
    """The offset after the double quote that closes a string opened just before *k*."""
    while k < len(text):
        char = text[k]
        if char == '"':
            return k + 1
        if char == "\\":
            k += 2
        elif char == "`":
            k = _tick_end(text, k)
        elif char == "$" and text.startswith(("$(", "${"), k):
            k = _close(text, k + 2, text[k + 1], ")" if text[k + 1] == "(" else "}") + 1
        else:
            k += 1
    raise Refused


def _tick_end(text: str, k: int) -> int:
    j = k + 1
    while j < len(text) and text[j] != "`":
        j += 2 if text[j] == "\\" else 1
    if j >= len(text):
        raise Refused
    return j + 1


def _expansion(text: str, k: int, quoted: bool) -> Expansion | None:
    """The expansion at the ``$`` or backtick at *k*, or None for a ``$`` that expands nothing."""
    if text[k] == "`":
        end = _tick_end(text, k)
        return Expansion("tick", k, end, inner=text[k + 1:end - 1])
    if text.startswith("$((", k):
        inner_close = _close(text, k + 3)
        if text.startswith(")", inner_close + 1):
            return Expansion("arith", k, inner_close + 2, inner=(k + 3, inner_close),
                             nested=tuple(_expansions_in(text, k + 3, inner_close)))
    if text.startswith("$(", k):
        return Expansion("cmd", k, _close(text, k + 2) + 1, inner=(k + 2, _close(text, k + 2)))
    if text.startswith("$[", k):
        return Expansion("other", k, _close(text, k + 2, "[", "]") + 1)
    if text.startswith("${", k):
        end = _close(text, k + 2, "{", "}") + 1
        inner = text[k + 2:end - 1]
        if match := re.fullmatch(r"#?([A-Za-z_]\w*)", inner):
            return Expansion("var", k, end, name=match.group(1))
        if match := _DEFAULT_RE.fullmatch(inner):
            return Expansion("default", k, end, name=match.group(1), inner=match.group(2))
        if re.fullmatch(r"[0-9]|[@*#?$!-]", inner):
            return Expansion("special", k, end, name=inner)
        return Expansion("other", k, end)
    following = text[k + 1:k + 2]
    if following and (following.isalpha() or following == "_") and following.isascii():
        match = _NAME_RE.match(text, k + 1)
        return Expansion("var", k, match.end(), name=match.group())
    if following and following in "0123456789@*#?$!-":
        return Expansion("special", k, k + 2, name=following)
    if following in ("'", '"') and following and not quoted:
        end = _double_end(text, k + 2) if following == '"' else _single_c_end(text, k + 2)
        return Expansion("other", k, end)
    return None


def _single_c_end(text: str, k: int) -> int:
    while k < len(text):
        if text[k] == "\\":
            k += 2
        elif text[k] == "'":
            return k + 1
        else:
            k += 1
    raise Refused


def _expansions_in(text: str, start: int, end: int) -> list[Expansion]:
    """The expansions of arithmetic text ``text[start:end]`` (its quotes are refused where it is read)."""
    found, k = [], start
    while k < end:
        if text[k] in "$`" and (expansion := _expansion(text, k, True)) is not None:
            found.append(expansion)
            k = expansion.end
        else:
            k += 1
    return found


class _Lexer:
    """Bash's tokens: words, operators and redirections (``(fd, operator, target word)``), heredoc bodies stepped
    over at the line break that ends their command, comments skipped where a word could start."""

    def __init__(self, text: str):
        self.text, self.pos, self.heredocs, self._peeked = text, 0, [], None
        self.bodies: list[tuple[int, int, bool]] = []  # each heredoc body stepped over: (start, end, delimiter quoted)

    def peek(self):
        if self._peeked is None:
            self._peeked = self._read()
        return self._peeked

    def take(self):
        token = self.peek()
        self._peeked = None
        return token

    def seek(self, pos: int) -> None:
        self.pos, self._peeked = pos, None

    def _read(self):
        text, k = self.text, self.pos
        while True:
            while k < len(text) and text[k] in " \t":
                k += 1
            if text.startswith("\\\n", k):
                k += 2
                continue
            if k < len(text) and text[k] == "#":
                k = text.find("\n", k) if "\n" in text[k:] else len(text)
            break
        if k >= len(text):
            self.pos = len(text)
            return ("end", k, k, None)
        if text[k] == "\n":
            self.pos = k + 1
            if self.heredocs:
                self._skip_bodies()
            return ("op", k, k + 1, "\n")
        fd = _FD_RE.match(text, k)
        at = fd.end() if fd else k
        operator = next((op for op in _OPERATORS if text.startswith(op, at)), None)
        if operator is not None and (fd is None or operator in _REDIRECTIONS):
            self.pos = at + len(operator)
            if operator not in _REDIRECTIONS:
                return ("op", k, self.pos, operator)
            if operator in ("<", ">") and text.startswith("(", self.pos):
                raise Refused  # a process substitution
            target = self._word_after()
            if operator in ("<<", "<<-"):
                self.heredocs.append((target, operator == "<<-"))
            return ("redir", k, self.pos, (text[k:at], operator, target))
        word = self.word(k)
        self.pos = word.end
        return ("word", k, word.end, word)

    def _word_after(self) -> Word:
        text, k = self.text, self.pos
        while k < len(text) and text[k] in " \t":
            k += 1
        if k >= len(text) or text[k] in _META:
            raise Refused
        word = self.word(k)
        self.pos = word.end
        return word

    def _skip_bodies(self) -> None:
        text, pos = self.text, self.pos
        for target, strip in self.heredocs:
            if target.expansions:
                raise Refused
            body = pos
            while True:
                line_end = text.find("\n", pos)
                line = text[pos:] if line_end < 0 else text[pos:line_end]
                if (line.lstrip("\t") if strip else line) == target.value:
                    self.bodies.append((body, pos, target.quoted))
                    pos = len(text) if line_end < 0 else line_end + 1
                    break
                if line_end < 0:
                    raise Refused
                pos = line_end + 1
        self.heredocs, self.pos = [], pos

    def word(self, k: int) -> Word:
        """The word at *k* (empty at a blank or operator)."""
        text, start = self.text, k
        value, unquoted, expansions, quoted = [], [], [], False
        while k < len(text):
            char = text[k]
            if char in _META:
                break
            if char == "\\":
                if text.startswith("\\\n", k):
                    k += 2
                    continue
                value.append(text[k + 1:k + 2])
                quoted, k = True, k + 2
            elif char == "'":
                close = text.find("'", k + 1)
                if close < 0:
                    raise Refused
                value.append(text[k + 1:close])
                quoted, k = True, close + 1
            elif char == '"':
                k, quoted = self._double(k + 1, value, expansions), True
            elif char in "$`" and (expansion := _expansion(text, k, False)) is not None:
                expansions.append(expansion)
                value.append(text[expansion.start:expansion.end])
                k = expansion.end
            else:
                value.append(char)
                unquoted.append(char)
                k += 1
        return Word(start, k, "".join(value), quoted, "".join(unquoted), expansions)

    def _double(self, k: int, value: list, expansions: list) -> int:
        text = self.text
        while k < len(text):
            char = text[k]
            if char == '"':
                return k + 1
            if char == "\\" and text[k + 1:k + 2] in ('$', '`', '"', '\\', '\n'):
                value.append("" if text[k + 1] == "\n" else text[k + 1])
                k += 2
            elif char in "$`" and (expansion := _expansion(text, k, True)) is not None:
                expansions.append(expansion)
                value.append(text[expansion.start:expansion.end])
                k = expansion.end
            else:
                value.append(char)
                k += 1
        raise Refused


# Parsed commands: ("simple", start, end, words, redirections); ("compound", start, end, kind, parts, redirections)
# with kind group, subshell, if, loop, for, forarith, test, arith or function.


class _Parser:
    def __init__(self, text: str):
        self.text, self.lex, self.depth, self.functions, self.last = text, _Lexer(text), 0, 0, 0
        self.complete = True
        self.substitutions: dict[int, tuple[int, bool]] = {}  # each `$(…)` read: start -> (end, in a function body)
        self.ampersands: list[int] = []  # where each `&` that ends a list stands, at any depth (RDMF3)
        self.ticks: dict[int, int] = {}  # each backtick substitution read: start -> end

    def take(self):
        token = self.lex.take()
        self.last = token[2]
        if token[0] == "word":
            self._note(token[3].expansions)
        elif token[0] == "redir":
            self._note(token[3][2].expansions)
        return token

    def _note(self, expansions) -> None:
        for expansion in expansions:
            if expansion.kind == "cmd":
                self.substitutions[expansion.start] = (expansion.end, self.functions > 0)
            elif expansion.kind == "tick":
                self.ticks[expansion.start] = expansion.end
            self._note(expansion.nested)

    def is_word(self, token, *values) -> bool:
        return token[0] == "word" and token[3].plain and token[3].value in values

    def expect_word(self, value: str) -> None:
        if not self.is_word(self.lex.peek(), value):
            raise Refused
        self.take()

    def program(self) -> list:
        """The top-level items: ``(pipeline, backgrounded, first in its and-or list)``, up to the first and-or list
        this reader does not take (bash runs the commands before it; :attr:`complete` is then False)."""
        items = []
        try:
            while (token := self.lex.peek())[0] != "end":
                if token[0] == "op" and token[3] == "\n":
                    self.take()
                    continue
                pipelines, terminator = self.and_or()
                items += [(pipeline, terminator == "&", n == 0) for n, pipeline in enumerate(pipelines)]
        except (Refused, RecursionError):
            self.complete = False
        return items

    def and_or(self):
        pipelines = [self.pipeline()]
        while (token := self.lex.peek())[0] == "op" and token[3] in ("&&", "||"):
            self.take()
            self.newlines()
            pipelines.append(self.pipeline())
        terminator = None
        if (token := self.lex.peek())[0] == "op" and token[3] in (";", "&", "\n"):
            terminator = self.take()[3]
            if terminator == "&":
                self.ampersands.append(token[1])
        return pipelines, terminator

    def newlines(self) -> None:
        while (token := self.lex.peek())[0] == "op" and token[3] == "\n":
            self.take()

    def pipeline(self):
        start = self.lex.peek()[1]
        if self.is_word(self.lex.peek(), "!"):
            self.take()
        commands = [self.command()]
        while (token := self.lex.peek())[0] == "op" and token[3] in ("|", "|&"):
            self.take()
            self.newlines()
            commands.append(self.command())
        return (start, self.last, commands)

    def body(self, *ends: str, close: str | None = None) -> list:
        lists = []
        while True:
            token = self.lex.peek()
            if token[0] == "end":
                raise Refused
            if token[0] == "op" and token[3] == "\n":
                self.take()
            elif (close and token[0] == "op" and token[3] == close) or self.is_word(token, *ends):
                break
            else:
                lists.append(self.and_or()[0])
        if not lists:
            raise Refused
        return lists

    def command(self):
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise Refused
        token, text = self.lex.peek(), self.text
        start = token[1]
        if token[0] == "op" and token[3] == "(" and text.startswith("((", start):
            close = _close(text, start + 2)
            if not text.startswith("))", close):
                raise Refused
            node = ["compound", start, close + 2, "arith", self._arith(start + 2, close), []]
            self.lex.seek(close + 2)
            self.last = close + 2
        elif token[0] == "op" and token[3] == "(":
            self.take()
            parts = self.body(close=")")
            self.take()
            node = ["compound", start, self.last, "subshell", parts, []]
        elif token[0] == "word" and token[3].plain and token[3].value in _RESERVED:
            node = self.reserved(token[3].value, start)
        elif token[0] == "word" and token[3].plain and _FUNCTION_PARENS_RE.match(text, token[2]):
            self.take()
            self.lex.seek(_FUNCTION_PARENS_RE.match(text, token[2]).end())
            node = self.function(token[3].value, start)
        else:
            node = self.simple()
        if node[0] == "compound":
            while self.lex.peek()[0] == "redir":
                node[5].append(self.take()[3])
            node[2] = self.last
        self.depth -= 1
        return node

    def _arith(self, start: int, end: int):
        expansions = _expansions_in(self.text, start, end)
        self._note(expansions)
        return (start, end)

    def reserved(self, word: str, start: int):
        self.take()
        if word == "{":
            parts = self.body("}")
            self.take()
            return ["compound", start, self.last, "group", parts, []]
        if word == "if":
            parts = []
            while True:
                parts.append(self.body("then"))
                self.take()
                parts.append(self.body("elif", "else", "fi"))
                end = self.take()[3].value
                if end == "else":
                    parts.append(self.body("fi"))
                    self.take()
                if end != "elif":
                    return ["compound", start, self.last, "if", parts, []]
        if word in ("while", "until"):
            condition = self.body("do")
            self.take()
            loop = self.body("done")
            self.take()
            return ["compound", start, self.last, "loop", [condition, loop], []]
        if word == "for":
            return self.for_loop(start)
        if word == "[[":
            tokens = []
            while not self.is_word(token := self.lex.peek(), "]]"):
                if token[0] == "end":
                    raise Refused
                tokens.append(self.take())
            self.take()
            return ["compound", start, self.last, "test", tokens, []]
        if word == "function":
            name = self.take()
            if name[0] != "word" or not name[3].plain:
                raise Refused
            if parens := _FUNCTION_PARENS_RE.match(self.text, name[2]):
                self.lex.seek(parens.end())
            return self.function(name[3].value, start)
        raise Refused  # case, select, coproc, time, a stray then/fi/done/}/]]/in

    def function(self, name: str, start: int):
        self.newlines()
        token = self.lex.peek()
        if not (self.is_word(token, "{") or (token[0] == "op" and token[3] == "(")):
            raise Refused
        self.functions += 1
        body = self.command()
        self.functions -= 1
        return ["compound", start, self.last, "function", (name, body), []]

    def for_loop(self, start: int):
        text = self.text
        opened = self.lex.pos
        while opened < len(text) and text[opened] in " \t":
            opened += 1
        if self.lex._peeked is None and text.startswith("((", opened):
            close = _close(text, opened + 2)
            if not text.startswith("))", close):
                raise Refused
            head = self._arith(opened + 2, close)
            self.lex.seek(close + 2)
            kind = "forarith"
        else:
            name = self.take()
            if name[0] != "word" or not name[3].plain or not _NAME_RE.fullmatch(name[3].value):
                raise Refused
            self.newlines()
            self.expect_word("in")  # no `in`: the positional parameters
            words = []
            while (token := self.lex.peek())[0] == "word":
                words.append(self.take()[3])
            head, kind = (name[3].value, words), "for"
        if (token := self.lex.peek())[0] == "op" and token[3] in (";", "\n"):
            self.take()
        self.newlines()
        self.expect_word("do")
        loop = self.body("done")
        self.take()
        return ["compound", start, self.last, kind, (head, loop), []]

    def simple(self):
        start, words, redirections = self.lex.peek()[1], [], []
        while (token := self.lex.peek())[0] in ("word", "redir"):
            token = self.take()
            (words if token[0] == "word" else redirections).append(token[3])
        if not words and not redirections:
            raise Refused
        if self.lex.peek()[0] == "op" and self.lex.peek()[3] in ("(", ")", ";;", ";&", ";;&"):
            if self.lex.peek()[3] != ")" or not self.depth > 1:
                raise Refused
        return ("simple", start, self.last, words, redirections)


class Reading:
    """The top-level items of a command, the substitutions it reads, and its standalone literal assignments."""

    def __init__(self, text: str):
        parser = _Parser(text)
        self.text, self.items, self.substitutions = text, parser.program(), parser.substitutions
        self.complete, self._checker, self.ampersands = parser.complete, None, parser.ampersands
        self.ticks, self.bodies = parser.ticks, parser.lex.bodies

    def item_of(self, position: int) -> int | None:
        for k, (pipeline, _background, _first) in enumerate(self.items):
            if pipeline[0] <= position < pipeline[1]:
                return k
        return None

    def plain_before(self, start: int, numeric) -> bool:
        """Whether nothing that may run before the substitution at *start* can change what it runs: every command
        there is on the closed table, and every name read as arithmetic is given only arithmetic-safe values.
        *numeric* says whether a ``$(…)`` :class:`Expansion` prints only numbers."""
        placed, k = self.substitutions.get(start), self.item_of(start)
        if placed is None or k is None:
            return False
        pipeline, background, _first = self.items[k]
        # A job backgrounded anywhere in the fetch's item runs on beside what follows (RDMF3: `{ { …; } & }; ln …`).
        background = background or any(pipeline[0] <= at < pipeline[1] for at in self.ampersands)
        everything = placed[1] or background or len(pipeline[2]) > 1 or _reruns(self.text, pipeline[1])
        if everything and not self.complete:
            return False
        last = len(self.items) - 1 if everything else k
        try:
            if self._checker is None:
                self._checker = _Checker(self, numeric)
            return self._checker.plain_through(last)
        except (Refused, RecursionError):
            self._checker = _REFUSED
            return False

    def runs_only_its_payload(self) -> bool:
        """Whether the command is one carrier and nothing else: ``eval 'CODE'``, or ``bash`` / ``sh`` with error,
        trace and ``-c`` options before the code, ``timeout N`` before either; literal words, no assignment, no
        redirection, nothing before or after it."""
        if len(self.items) != 1 or len(self.items[0][0][2]) != 1 or self.items[0][0][2][0][0] != "simple":
            return False
        _kind, _start, _end, words, redirections = self.items[0][0][2][0]
        if redirections or not words or not all(word.literal for word in words[:-1]) or words[-1].expansions:
            return False
        values = [word.value for word in words]
        if values[0] == "timeout" and len(values) > 2 and re.fullmatch(r"\d+[smh]?", values[1]):
            values = values[2:]
        if values[0] == "eval":
            return len(values) == 2
        return values[0] in ("bash", "sh") and len(values) > 2 and "c" in values[-2] and all(
            _CARRIER_OPTION_RE.fullmatch(value) for value in values[1:-1])

    def resolved_body(self, start: int, end: int) -> str | None:
        """The body of the substitution ``text[start:end]`` with each ``$name`` the text sets replaced by its
        :meth:`literal_value` (escaped in double quotes; unquoted only a plain value), or None when one has none or a
        function body holds the substitution. A name the text does not set stays (it comes from the environment)."""
        placed, k = self.substitutions.get(start), self.item_of(start)
        text, out, cursor = self.text, [], start + 2
        for ref_start, ref_end, name, quoted in _body_refs(text, start + 2, end - 1):
            if not self.sets(name):
                continue
            try:
                value = None if placed is None or placed[1] or k is None else self.literal_value(name, k)
            except (Refused, RecursionError):
                value = None
            if value is None or not (quoted or (value and _PLAIN_CHARS_RE.fullmatch(value))):
                return None
            out += [text[cursor:ref_start], re.sub(r'([\\"$`])', r"\\\1", value) if quoted else value]
            cursor = ref_end
        out.append(text[cursor:end - 1])
        return "".join(out)

    def literal_value(self, name: str, before: int) -> str | None:
        """The literal value the text gives *name*, when it is set by one standalone top-level assignment before item
        *before* (first in its and-or list, not backgrounded or piped), to a literal that does not start with a dash,
        and nothing else names it (decision 82, h-pipe-var); None when the text sets it some other way too."""
        bare = [match.start() for match in re.finditer(rf"(?<![\w$]){re.escape(name)}(?!\w)", self.text)
                if not re.search(r"\$\{[#!]?$", self.text[max(0, match.start() - 3):match.start()])]
        for k, (pipeline, background, first) in enumerate(self.items[:before]):
            command = pipeline[2][0]
            if command[0] != "simple" or len(pipeline[2]) > 1 or background or not first or command[4] or \
                    len(command[3]) != 1 or bare != [command[3][0].start]:
                continue
            value = _assignment_value(self.text, command[3][0], plus=False)
            if value is not None and value[0] == name and value[1] is None and value[2].literal and \
                    not value[2].value.startswith("-"):
                return value[2].value
        return None

    def sets(self, name: str) -> bool:
        """Whether the text names *name* other than in a read (``$name``, ``${name}``, ``${#name}``)."""
        return any(not re.search(r"\$\{[#!]?$", self.text[max(0, match.start() - 3):match.start()])
                   for match in re.finditer(rf"(?<![\w$]){re.escape(name)}(?!\w)", self.text))


def _assignment_value(text: str, word: Word, plus: bool = True):
    """``(name, subscript (start, end) or None, value Word)`` when *word* is an assignment, else None."""
    match = _ASSIGNMENT_RE.match(text, word.start, word.end)
    if not match:
        return None
    subscript, pos = None, match.end()
    if match.group(2):
        close = _close(text, pos, "[", "]")
        subscript, pos = (pos, close), close + 1
    if plus and text.startswith("+=", pos, word.end):
        pos += 1
    if not text.startswith("=", pos, word.end):
        return None
    value = _Lexer(text).word(pos + 1)
    if value.end != word.end:
        raise Refused
    return match.group(1), subscript, value


def _body_refs(text: str, start: int, end: int) -> list[tuple[int, int, str, bool]]:
    """``(start, end, name, in double quotes)`` of each ``$name`` and ``${name}`` in ``text[start:end]`` outside
    single quotes."""
    refs, k, double = [], start, False
    while k < end:
        char = text[k]
        if char == "'" and not double:
            close = text.find("'", k + 1, end)
            k = end if close < 0 else close + 1
        elif char == "\\":
            k += 2
        elif char == '"':
            double, k = not double, k + 1
        elif match := _REF_RE.match(text, k, end):
            refs.append((k, match.end(), match.group(1) or match.group(2), double))
            k = match.end()
        else:
            k += 1
    return refs


class _Refusal:
    """The checker of a text whose table reading raised :class:`Refused`: nothing is plain."""

    @staticmethod
    def plain_through(_last: int) -> bool:
        return False


_REFUSED = _Refusal()
_REF_RE = re.compile(r"\$(?:([A-Za-z_]\w*)|\{([A-Za-z_]\w*)\})")


def _reruns(text: str, after: int) -> bool:
    """Whether something may run the command's text again after offset *after*, once what it renamed is in place
    (RDMF6): the text names where bash keeps that text (:data:`_OWN_TEXT_RE`) or expands ``$0`` or an indirection
    (``${!name}``) anywhere; or after *after* ``trap``, ``source``, ``fc``, ``history`` or ``exec`` run as a command
    (by name or after :data:`_WRAPPERS`), ``.`` or an expansion as a command name, a shell (:data:`_SHELLS`) run so
    other than ``-c`` with literal code, ``eval`` with an expansion, or input from a descriptor above 2. Text the
    lexer does not take counts. The text is lexed once (:func:`_rerun_segments`): the reading asks once per fetch."""
    if (found := _rerun_segments(text)) is None:
        return True
    starts, segments, later = found
    k = bisect.bisect_left(starts, after)  # the first segment that starts at *after* or later
    if k < len(starts) and later[k]:
        return True
    return k > 0 and _tokens_rerun(segments[k - 1], after)


@functools.lru_cache(maxsize=16)
def _rerun_segments(text: str) -> tuple | None:
    """For :func:`_reruns`: the words and redirections between two operators, each segment as its tokens (start,
    whether a word, the word or redirection), with where each starts and whether it or a later segment runs the text
    again; None when the text may run itself again wherever its fetch is."""
    if _OWN_TEXT_RE.search(text):
        return None
    lexer, segments, tokens = _Lexer(text), [], []
    try:
        while (token := lexer.take())[0] in ("word", "redir", "op"):
            if token[0] == "op":
                if tokens:
                    segments.append(tuple(tokens))
                tokens = []
                continue
            word = token[3] if token[0] == "word" else token[3][2]
            if any((e.kind == "special" and e.name == "0") or (e.kind == "other" and text.startswith("${!", e.start))
                   for e in word.expansions):
                return None
            tokens.append((token[1], token[0] == "word", token[3]))
    except (Refused, RecursionError):
        return None
    if tokens:
        segments.append(tuple(tokens))
    later, flags = False, []
    for segment in reversed(segments):
        later = later or _tokens_rerun(segment, 0)
        flags.append(later)
    return tuple(segment[0][0] for segment in segments), tuple(segments), tuple(reversed(flags))


def _tokens_rerun(segment: tuple, after: int) -> bool:
    """:func:`_segment_reruns` on the tokens of *segment* that start at *after* or later."""
    kept = [(is_word, item) for start, is_word, item in segment if start >= after]
    return _segment_reruns([item for is_word, item in kept if is_word], [item for is_word, item in kept if not is_word])


def _segment_reruns(words: list[Word], redirections: list) -> bool:
    """:func:`_reruns` on the words and redirections between two operators."""
    if any(operator == "<&" and not (target.literal and target.value in ("0", "1", "2", "-"))
           for _fd, operator, target in redirections):
        return True
    position, wrapped, shell, carrier = True, False, False, False
    for word in words:
        if position and _ASSIGNMENT_WORD_RE.match(word.value):
            continue
        name, runs = word.value.rsplit("/", 1)[-1], position or wrapped
        if (runs and name in _RERUNS) or (position and (word.expansions or word.value == ".")):
            return True
        shell, carrier = shell or (runs and name in _SHELLS), carrier or (runs and name == "eval")
        wrapped = wrapped or (runs and name in _WRAPPERS)
        position = word.plain and word.value in _COMMAND_START
    literal = all(word.literal for word in words) and all(target.literal for _fd, _op, target in redirections)
    if carrier and not literal:
        return True
    return shell and not (literal and any(re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", word.value) for word in words))


def _printf_format(value: str) -> bool:
    """A format word (after quote removal) that is no option (``-v``, ``--``) and whose every ``%`` opens a directive
    of :data:`_PRINTF_DIRECTIVE_RE`; an escape (``\\x25``) forms no directive in bash 5.3."""
    k = value.find("%")
    while k >= 0:
        if (directive := _PRINTF_DIRECTIVE_RE.match(value, k)) is None:
            return False
        k = value.find("%", directive.end())
    return not value.startswith("-")


def _assignable(name: str) -> bool:
    return bool(_NAME_RE.fullmatch(name)) and name not in _BASH_VARIABLES and not name.startswith(_PROGRAM_PREFIXES)


def _program_form(values: list[str]) -> bool:
    """The program forms that may start before the fetch (decision 84), with literal words."""
    name, args = values[0], values[1:]
    if name == "mkdir":
        return len(args) > 1 and args[0] == "-p" and not any(arg.startswith("-") for arg in args[1:])
    if name == "npm":
        return args in (["start"], ["test"]) or (len(args) == 2 and args[0] == "run" and not args[1].startswith("-"))
    if name == "docker":
        return args in (["compose", "up"], ["compose", "up", "-d"], ["compose", "start"])
    if name in ("python3", "node"):
        return len(args) == 1 and args[0].endswith(".py" if name == "python3" else ".js") and \
            not args[0].startswith("-")
    return False


_DATE_OPTION_RE = re.compile(r"\+.*|-[uR]|--utc|--universal|--rfc-email|-I(?:date|hours|minutes|seconds|ns)?|"
                             r"--iso-8601(?:=(?:date|hours|minutes|seconds|ns))?|--rfc-3339=(?:date|seconds|ns)",
                             re.DOTALL)


def listed_substitution(text: str, start: int, end: int) -> bool:
    """Whether the substitution ``text[start:end]`` runs one simple command on a closed list (RDMF2), or is an
    arithmetic expansion ``$((…))`` (its own substitutions are read apart): ``seq`` with one or two numbers, ``date``
    with a ``+FORMAT`` and :data:`_DATE_OPTION_RE`'s options, ``pwd`` with ``-L`` or ``-P``, ``echo``, and ``printf``
    with a format that only prints (:func:`_printf_format`). Every word is a literal, the name is unquoted and no
    function of the text, and there is no assignment, redirection, ``!``, pipe, list, group or background job; a
    backtick's text holds no backslash."""
    try:
        if text.startswith("$((", start) and _expansion(text, start, True).kind == "arith":
            return True  # :func:`_scan_shell` ends it at its first `)`; what follows is read on
    except (Refused, RecursionError):
        return False
    tick = text[start] == "`"
    inner = text[start + 1 if tick else start + 2:end - 1]
    if tick and "\\" in inner:
        return False
    parser = _Parser(inner)
    items = parser.program()
    if not parser.complete or len(items) != 1 or items[0][1] or len(items[0][0][2]) != 1:
        return False
    pipeline, command = items[0][0], items[0][0][2][0]
    if command[0] != "simple" or command[4] or not command[3] or pipeline[0] != command[1]:
        return False
    words = command[3]
    if not words[0].plain or not all(word.literal for word in words):
        return False
    name, args = words[0].value, [word.value for word in words[1:]]
    if re.search(rf"(?<![\w-]){re.escape(name)}[ \t]*\(|(?<![\w-])function[ \t]+{re.escape(name)}(?![\w-])", text):
        return False
    if name == "seq":
        return 0 < len(args) < 3 and all(re.fullmatch(r"[0-9]+", arg) for arg in args)
    if name == "date":
        return all(_DATE_OPTION_RE.fullmatch(arg) for arg in args)
    if name == "pwd":
        return all(arg in ("-L", "-P") for arg in args)
    if name == "printf":
        return bool(args) and _printf_format(args[0])
    return name == "echo"


class _Checker:
    """The closed table, item by item from the start: whether each is plain, and what it assigns and reads as
    arithmetic (for the values check, over the read items only)."""

    def __init__(self, reading: Reading, numeric):
        self.text, self.numeric, self.defined = reading.text, numeric, set()
        self.plain, self.notes = [], []
        for pipeline, _background, _first in reading.items:
            self.values, self.reads, self.integers = {}, set(), set()
            self.plain.append(all(self.command(command) for command in pipeline[2]))
            self.notes.append((self.values, self.reads, self.integers))

    def plain_through(self, last: int) -> bool:
        if not all(self.plain[:last + 1]):
            return False
        values: dict[str, list] = {}
        pending = set()
        for item_values, reads, integers in self.notes[:last + 1]:
            for name, given in item_values.items():
                values.setdefault(name, []).extend(given)
            pending |= reads | integers
        seen = set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            for value in values.get(name, ()):
                names = self.arith_word(value)
                if names is None:
                    return False
                pending |= names
        return True

    def command(self, node) -> bool:
        if node[0] == "simple":
            return self.redirections(node[4]) and self.simple(node[3])
        _kind, _s, _e, kind, parts, redirections = node
        if not self.redirections(redirections):
            return False
        if kind in ("group", "subshell", "if", "loop"):
            return all(self.lists(part) for part in (parts if kind in ("if", "loop") else [parts]))
        if kind == "arith":
            return (names := self.arith_raw(*parts)) is not None and self._read(names)
        if kind == "forarith":
            (start, end), loop = parts
            names = self.arith_raw(start, end, loop_head=True)
            return names is not None and self._read(names) and self.lists(loop)
        if kind == "for":
            (name, words), loop = parts
            if not _assignable(name) or not all(self.word(word) for word in words):
                return False
            self.values.setdefault(name, []).extend(words)
            return self.lists(loop)
        if kind == "test":
            return self.test(parts)
        name, body = parts  # a function
        if not _FUNCTION_NAME_RE.fullmatch(name) or name in _TRUSTED:
            return False
        self.defined.add(name)
        return self.command(body)

    def lists(self, lists) -> bool:
        return all(self.command(command) for pipelines in lists for pipeline in pipelines for command in pipeline[2])

    def _read(self, names: set) -> bool:
        self.reads |= names
        return True

    def redirections(self, redirections) -> bool:
        for _fd, operator, target in redirections:
            if operator in ("<<", "<<-", "<<<", "<>") or not target.literal:
                return False
            if not (re.fullmatch(r"\d+|-", target.value) if operator in (">&", "<&") else target.value == "/dev/null"):
                return False
        return True

    def simple(self, words: list[Word]) -> bool:
        if not words:
            return True
        assignments = []
        for word in words:
            if (assignment := _assignment_value(self.text, word)) is None:
                break
            assignments.append(assignment)
        if assignments:
            return len(assignments) == len(words) and all(self.assign(*a) for a in assignments)
        name, args = words[0], words[1:]
        if not name.plain:
            return False
        command = name.value
        if command in self.defined:
            return all(arg.literal and not arg.value.startswith("-") for arg in args)
        if command in ("[", "test"):
            if command == "[":
                if not args or not args[-1].plain or args[-1].value != "]":
                    return False
                args = args[:-1]
            return self.bracket(args)
        if command == "set":
            return all(arg.literal and _SET_OPTION_RE.fullmatch(arg.value) for arg in args)
        if command == "let":
            names = [self.arith_word(arg) for arg in args]
            return bool(args) and None not in names and self._read(set().union(*names))
        if command in ("declare", "local", "typeset"):
            return self.declaration(args)
        if command in _BUILTINS:
            if command == "printf" and args and not (args[0].literal and _printf_format(args[0].value)):
                return False
            return all(self.word(arg) for arg in args)
        return all(word.literal for word in words) and _program_form([word.value for word in words])

    def declaration(self, args: list[Word]) -> bool:
        integer = any(arg.plain and arg.value == "-i" for arg in args)
        for arg in args:
            if arg.plain and arg.value == "-i":
                continue
            if arg.plain and _NAME_RE.fullmatch(arg.value):
                name = arg.value
                if not _assignable(name):
                    return False
            elif (assignment := _assignment_value(self.text, arg)) is None or not self.assign(*assignment):
                return False
            else:
                name = assignment[0]
            if integer:
                self.integers.add(name)
        return True

    def assign(self, name: str, subscript, value: Word) -> bool:
        if not _assignable(name) or not self.word(value):
            return False
        if subscript is not None and ((names := self.arith_raw(*subscript)) is None or not self._read(names)):
            return False
        self.values.setdefault(name, []).append(value)
        return True

    def word(self, word: Word, test: bool = False) -> bool:
        """A word the table takes: no unquoted glob or brace (in ``[[`` neither is expanded), read-only
        expansions."""
        if not test and any(char in word.unquoted for char in "*?[{}"):
            return False
        return all(self.expansion(expansion) for expansion in word.expansions)

    def expansion(self, expansion: Expansion) -> bool:
        """``$name``, ``$?`` and the like, ``${name:-literal}``, a ``$((…))`` the arithmetic rule takes, ``$(seq N
        [M])`` with digits only, a fetch that prints only numbers, and outside arithmetic a substitution of
        :func:`listed_substitution` (``"$(date)"``): it runs in a subshell and sets nothing."""
        if expansion.kind in ("var", "special", "default"):
            return True
        if expansion.kind == "arith":
            return (names := self.arith_raw(*expansion.inner)) is not None and self._read(names)
        if expansion.kind == "cmd":
            start, end = expansion.inner
            return bool(_SEQ_RE.fullmatch(self.text, start, end)) or self.numeric(expansion) or \
                listed_substitution(self.text, expansion.start, expansion.end)
        return expansion.kind == "tick" and listed_substitution(self.text, expansion.start, expansion.end)

    def bracket(self, args: list[Word]) -> bool:
        """``[`` and ``test``: one primary with an optional ``!``, from the closed operator table."""
        while args and args[0].plain and args[0].value == "!":
            args = args[1:]
        if len(args) == 1:
            return self.word(args[0])
        if len(args) == 2 and args[0].plain and args[0].value in _UNARY:
            return self._unary(args[0].value, args[1], test=False)
        if len(args) == 3 and args[1].literal and args[1].value in _BINARY:
            return self._binary(args[0], args[1].value, args[2], test=False)
        return False

    def _unary(self, operator: str, operand: Word, test: bool) -> bool:
        if operator in ("-v", "-R"):
            return operand.literal and bool(_LOWER_NAME_RE.fullmatch(operand.value))
        return self.word(operand, test)

    def _binary(self, left: Word, operator: str, right: Word, test: bool) -> bool:
        if operator in _ARITH_OPERATORS:
            names = [self.arith_word(left), self.arith_word(right)]
            return None not in names and self._read(names[0] | names[1])
        return self.word(left, test) and self.word(right, test)

    def test(self, tokens) -> bool:
        """``[[ … ]]``: primaries joined by ``&&`` and ``||``, each with optional ``!``; no ``=~``, no parentheses."""
        primary, primaries = [], []
        for kind, _start, _end, value in tokens:
            if kind == "op" and value in ("&&", "||"):
                primaries.append(primary)
                primary = []
            elif kind == "op" and value == "\n":
                continue
            elif kind == "redir":
                fd, operator, target = value
                if fd or operator not in ("<", ">"):
                    return False
                primary += [operator, target]
            elif kind == "word":
                primary.append(value)
            else:
                return False
        primaries.append(primary)
        for primary in primaries:
            while primary and isinstance(primary[0], Word) and primary[0].plain and primary[0].value == "!":
                primary = primary[1:]
            operators = [item if isinstance(item, str) else item.value if item.plain else None for item in primary]
            if len(primary) == 1 and isinstance(primary[0], Word):
                ok = self.word(primary[0], test=True)
            elif len(primary) == 2 and operators[0] in _UNARY and isinstance(primary[1], Word):
                ok = self._unary(operators[0], primary[1], test=True)
            elif len(primary) == 3 and operators[1] in _BINARY and isinstance(primary[0], Word) and \
                    isinstance(primary[2], Word):
                ok = self._binary(primary[0], operators[1], primary[2], test=True)
            else:
                ok = False
            if not ok:
                return False
        return True

    def arith_word(self, word: Word) -> set | None:
        """The names a word read as arithmetic reads (``let`` words, ``-eq`` operands, a value of a name read there),
        or None when it may assign a name the table keeps or run a command: a literal, or exactly one expansion."""
        if not word.expansions:
            return self.arith_text(word.value) if "$" not in word.value and "`" not in word.value else None
        if not word.quoted:
            return self.arith_raw(word.start, word.end)
        if len(word.expansions) != 1 or word.value != self.text[word.expansions[0].start:word.expansions[0].end]:
            return None
        return self._arith_expansion(word.expansions[0])

    def _arith_expansion(self, expansion: Expansion) -> set | None:
        if expansion.kind == "var":
            return self._names(expansion.name, False)
        if expansion.kind == "special":
            return set() if expansion.name in "?#$!" else None
        if expansion.kind == "default":
            names, literal = self._names(expansion.name, False), self.arith_text(expansion.inner)
            return None if names is None or literal is None else names | literal
        if expansion.kind == "arith":
            return self.arith_raw(*expansion.inner)
        if expansion.kind == "cmd":
            start, end = expansion.inner
            return set() if _SEQ_RE.fullmatch(self.text, start, end) or self.numeric(expansion) else None
        return None

    def _names(self, name: str, assigned: bool) -> set | None:
        if name in _READ_ONLY:
            return None if assigned else set()
        return {name} if _assignable(name) and name != "_" else None

    def arith_text(self, text: str, loop_head: bool = False) -> set | None:
        """The names arithmetic *text* reads: every name one bash may assign (decision 83), or one it may read
        (:data:`_READ_ONLY`, not assigned); no quote, ``$``, backtick, comment or other character."""
        names, k = set(), 0
        while k < len(text):
            match = _ARITH_TOKEN_RE.match(text, k)
            if match is None:
                if not (loop_head and text[k] == ";"):
                    return None
                k += 1
                continue
            if match.group(1):
                assigned = bool(_ARITH_ASSIGNS_RE.match(text, match.end())) or \
                    text[:match.start()].rstrip(" \t").endswith(("++", "--"))
                found = self._names(match.group(1), assigned)
                if found is None:
                    return None
                names |= found
            elif text[match.start()].isdigit() and re.match(r"\w", text[match.end():match.end() + 1]):
                return None  # `10abc`
            k = match.end()
        return names

    def arith_raw(self, start: int, end: int, loop_head: bool = False) -> set | None:
        """:meth:`arith_text` on ``self.text[start:end]`` (``(( … ))``, ``$(( … ))``, a subscript), whose expansions
        are read as :meth:`arith_word` reads one: each stands alone between operators."""
        text, names, k, piece = self.text, set(), start, start
        while k < end:
            char = text[k]
            if char in "'\"\\":
                return None
            if char in "$`":
                expansion = _expansion(text, k, True)
                if expansion is None or re.match(r"[\w.]", text[expansion.end:expansion.end + 1]) or \
                        re.search(r"[\w.]$", text[piece:k]):
                    return None
                found = self.arith_text(text[piece:k], loop_head=loop_head)
                inner = self._arith_expansion(expansion)
                if found is None or inner is None:
                    return None
                names |= found | inner
                k = piece = expansion.end
                continue
            k += 1
        found = self.arith_text(text[piece:end], loop_head=loop_head)
        return None if found is None else names | found


@functools.lru_cache(maxsize=64)
def read_command(text: str) -> Reading | None:
    """The reading of *text* (ANSI-C quotes already expanded), or None when this reader does not take it."""
    try:
        return Reading(text)
    except (Refused, RecursionError):
        return None


def first_foreign_command(text: str) -> int:
    """Where the first command of *text* starts that is not in the closed prefix grammar before a data heredoc
    (decision 86), or the end of *text*: ``mkdir`` (``-p`` its only option), ``echo``, ``printf`` (its first word a
    format that only prints: :func:`_printf_format`), ``set`` with error and trace options, ``touch``, ``rm``, ``ls``,
    ``true`` and ``:``, joined by ``;``, ``&&``, ``||``, ``|`` or a line break, with every word a literal after quote
    removal whose unquoted characters are plain (:data:`_PLAIN_CHARS_RE`: no ``$``, backtick, glob or brace) and no
    redirection, group or background job."""
    lexer, start = _Lexer(text), 0
    try:
        while (token := lexer.peek())[0] != "end":
            if token[0] == "op" and token[3] in _PREFIX_SEPARATORS:
                lexer.take()
                continue
            start, words = token[1], []
            while (token := lexer.peek())[0] == "word":
                words.append(lexer.take()[3])
            if token[0] == "redir" or (token[0] == "op" and token[3] not in _PREFIX_SEPARATORS) or \
                    not _prefix_plain(words):
                return start
    except (Refused, RecursionError):
        return start
    return len(text)


def _prefix_plain(words: list[Word]) -> bool:
    if not words or not words[0].plain or words[0].value not in _PREFIX_COMMANDS:
        return False
    if not all(not word.expansions and _PLAIN_CHARS_RE.fullmatch(word.unquoted) for word in words):
        return False
    name, args = words[0].value, [word.value for word in words[1:]]
    if name == "printf":
        return not args or _printf_format(args[0])
    if name == "set":
        return all(_SET_OPTION_RE.fullmatch(arg) for arg in args)
    if name == "mkdir":
        return all(arg == "-p" or not arg.startswith("-") for arg in args)
    return True
