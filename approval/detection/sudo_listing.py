"""A sudo listing whose output is run, for the hardline floor (fork, 2026-12-20).

``sudo -l CMD`` runs nothing: it prints CMD's full path when sudoers permits it, so the power rules leave a
listing alone (``patterns._POWER_CMDPOS``). The shell runs that path, though, when the listing's output is the
command: ``$(sudo -l reboot)``, `` `sudo -l reboot` ``, ``eval "$(sudo -l reboot)"``, ``sudo -l reboot | sh``,
``bash < <(sudo -l reboot)``. :func:`executed_sudo_listings` yields each such listing with its list flags
dropped (``sudo reboot``), so the floor reads it as the command it runs. A listing whose output is data
(``echo $(sudo -l reboot)``, ``sudo -l reboot | tee log``, ``x=$(sudo -l reboot)``) yields nothing.

Hardening round 3 (2026-12-21) follows the output further, on the shell's own structure (:func:`_flows`): a
stage *emits* a listing when it is one (behind wrappers, eval or a group), or prints one it got as an argument
or a process substitution (``echo $(…)``, ``cat <(…)``); the output passes along a pipeline; a stage *runs* it
when it is a program that runs its stdin, a group or eval code holding one (``| (sh)``, ``| eval 'cat | sh'``),
a launcher's command (``| su -c sh``) or ``xargs`` running its items as the program (``| xargs sudo``). Output
saved to a variable or a file and run later (``x=$(…); $x``, ``> f; sh f``) is put back where it is read
(:func:`_readings`). Heuristic hardening, not a security boundary.
"""

import bisect
import itertools
import os
import re
import shlex

# Cheap prefilter: a sudo word (quotes or escapes may split it) and a list flag.
_MAY_LIST_RE = re.compile(r"s[\\'\"]*u[\\'\"]*d[\\'\"]*o", re.IGNORECASE)
# The list flags _SUDO_LIST exempts, one token each: `-n` / `--non-interactive` before `-l` / `-ln` / `--list`.
_NON_INTERACTIVE_RE = re.compile(r"-n+|--non-interactive")
_LIST_FLAG_RE = re.compile(r"-n*l[ln]*|--list")
_DQ_ESCAPE_RE = re.compile(r"\\([$`])")
# `${S:-sudo}`, `${S=sudo}`: the word a parameter expansion stands for when the variable is unset.
_PARAM_DEFAULT_RE = re.compile(r"\$\{[A-Za-z_]\w*:?[-=](.*)\}")
# `x=$(…)` / `x="$(…)"` / ``x=`…` ``: an assignment whose value is one command substitution.
_ASSIGNED_RE = re.compile(r"([A-Za-z_]\w*)=(?=\"?(?:\$\(|`))")
_DECLARING_RE = re.compile(r"(?:^|\s)(?:export|local|declare|typeset|readonly)(?:\s+[-+]\w+)*\s+\Z")
# A redirection and its word: `> f`, `N> f`, `N>> f`, `N>| f`, `&> f`, `&>> f`, `N< f`, `N<> f`, a duplicate, move
# or close (`N>&M`, `N>&M-`, `N>&-`, `N<&M`), and a here-document or here-string (`<<`, `<<<`). A process
# substitution is not a word here.
_REDIRECT_RE = re.compile(r"(?:(?<![\w$])(?P<fd>\d+)|(?<![<>&]))(?P<op>&>>?|>>|>\||>&|<<<|<<-?|<>|<&|[<>])\s*(?![>(])"
                          r"(?P<word>[^\s;&|<>()]+)")
# A path that opens a descriptor of the stage itself; any other /proc or /dev/fd path is one the reading cannot place.
_DESCRIPTOR_PATH_RE = re.compile(r"/dev/(?P<std>stdin|stdout|stderr)|/(?:dev|proc/(?:self|thread-self))/fd/(?P<fd>\d+)")
_STANDARD_FDS = {"stdin": "0", "stdout": "1", "stderr": "2"}
# A file name the flow reading finds as one run of these characters; any other name is matched as written.
_PLAIN_WORD_RE = re.compile(r"[\w./~-]+")
# A shell option that may be -n (noexec): only then does the flow reading look for a shell that runs nothing.
_NOEXEC_RE = re.compile(r"(?<!\S)-[A-Za-z]*n|noexec")
# The shells whose -n reads the commands and runs none, checked against each one's manual or source (fix review
# MF1): bash and sh, the ash, ksh and csh families, posh, yash, zsh, busybox hush, osh / ysh and fish. Not nu (its
# -n is --no-config-file), elvish (no -n) or xonsh (-n is --no-execute only in recent releases).
_NOEXEC_SHELLS = frozenset({"bash", "rbash", "sh", "dash", "ash", "ksh", "mksh", "lksh", "pdksh", "oksh", "loksh",
                            "posh", "yash", "zsh", "hush", "osh", "ysh", "fish", "csh", "tcsh"})
# Reserved words a stage may start with before its command (`if sudo -l reboot | sh; then`, `do … | sh`).
_RESERVED_LEAD_RE = re.compile(r"\s*(?:(?:if|then|elif|else|do|while|until|!)\s+)+")
# Over-deep code is recorded only when it may hold a listing (a sudo word and a list flag).
_MAY_LIST_FLAG_RE = re.compile(r"(?<!\S)(?:-n*l[ln]*|--list)(?!\S)")
# A list flag however quotes or escapes split it (`-"l"`, `-\l`), with a word after it, and the separators that end
# a command: the extra readings (:func:`_extended`) find no listing where no command holds a sudo word and these.
_MAY_LIST_FLAG_SPELLED_RE = re.compile(r"-[\\'\"n]*l\S*\s+\S")
_SEPARATOR_RE = re.compile(r"[;|\n]|(?<![<>])&(?!>)")
# A word that may run its stdin (a shell, at / batch / source, a launcher, sudo, su, xargs, eval, or an expansion
# standing for the program), for code too deep to read whose stdin holds a listing.
_MAY_RUN_RE = re.compile(r"(?<![\w.-])(?:[a-z]*sh|nu|xonsh|elvish|at|batch|source|\.|xargs|eval|sudo|doas|su|runuser|env"
                         r"|watch|script|sg|tmux|find)(?![\w-])|[$`]", re.IGNORECASE)


def executed_sudo_listings(command: str, capped: list[str] | None = None, depth: int = 0):
    """``sudo CMD`` for each sudo listing in *command* whose printed path the shell runs. eval code nested past
    the floor's ``_MAX_EVAL_NESTING`` is recorded in *capped*, as the floor's own walk does, so the caller
    fails closed.

    Two passes (review M1, 2026-12-21). The first makes the checks the code made before hardening round 3, on
    the scan's own budget. The second adds round 3's readings and flows (:func:`_extended`) on an allowance of
    its own (``parser_budget.side_scan``), so however much it spends, the first pass and the rest of the hardline
    scan still run in full; when it runs out, the scan counts as incomplete."""
    from approval.detection.parser_budget import side_scan

    if not _may_list(command):
        return
    seen, extra = set(), [] if capped is not None else None
    for listed in itertools.chain(_executed(command, capped, depth, None),
                                  side_scan(_extended(command, extra, depth, True, {}, 0))):
        if listed not in seen:
            seen.add(listed)
            yield listed
    if extra and capped is not None:  # code the second pass found past a limit, each once
        capped.extend(code for code in dict.fromkeys(extra) if code not in capped)


def _may_list(command: str) -> bool:
    return "-" in command and _MAY_LIST_RE.search(command) is not None


def _may_hold(command: str) -> bool:
    """Whether a piece of *command* between separators (quoted or not, line continuations joined) holds both a
    sudo word and a list flag with a word after it, so ``sudo systemctl restart x; ls -l x`` and ``sudo -l |
    grep NOPASSWD`` cost no extra readings."""
    if not _may_list(command):
        return False
    joined = command.replace("\\\n", "").replace("\\\r\n", "")
    return any(_MAY_LIST_RE.search(piece) and _MAY_LIST_FLAG_SPELLED_RE.search(piece)
               for piece in _SEPARATOR_RE.split(joined))


def _extended(command: str, capped: list[str] | None, depth: int, follow: bool, visited: dict, hops: int):
    """Round 3's pass over *command*: each of its readings (:func:`_readings`), read for flows too, and its eval
    code and the launchers in it read the same way. Flows are followed only where *follow* holds: along the
    eval code of the text as written, not in eval code that a flow reading rewrote, so the work grows with the
    eval depth, not as (readings per level) to the power of it (review M1). *visited* maps each
    ``(text, depth)`` read to whether its flows were followed; *hops* counts the launchers inside eval code."""
    key = (command, depth)
    if not _may_hold(command) or (key in visited and (visited[key] or not follow)):
        return
    visited[key] = follow
    for reading, follows in _readings(command, depth, follow):
        yield from _executed(reading, capped, depth, (visited, follows, hops))


def _readings(command: str, depth: int, follow: bool):
    """``(text, follow)`` for *command* and the other texts the shell reads it as: its ``\\<newline>``
    continuations joined (fix review 6 S2); at the top level, a ``\\$`` / ``\\``` that a ``-c`` string kept read
    bare, as the shell that runs the string reads it (S3; eval code gets this from :func:`_executed`); and, with
    *follow*, every listing saved to a variable or a file put back where it is read (decision 30,
    :func:`_flowed`). Flows are not followed again in the eval code of that last reading."""
    from approval.detection.patterns import _LINE_CONTINUATION_RE, _MAX_EVAL_NESTING

    yield command, follow
    joined = _LINE_CONTINUATION_RE.sub(r"\1", command) if "\\\n" in command or "\\\r\n" in command else command
    if joined != command:
        yield joined, follow
    if not depth and (bare := _DQ_ESCAPE_RE.sub(r"\1", joined)) != joined:
        yield bare, follow
    if follow and (flowed := _flowed(joined, _MAX_EVAL_NESTING - depth)) != joined:
        yield flowed, False


def _executed(command: str, capped: list[str] | None, depth: int, walk: tuple | None):
    """The listings *command* runs. With *walk* None, the checks made before hardening round 3 (eval code read
    the same way); with *walk* ``(visited, follow, hops)``, :func:`_extended`'s pass, which adds launchers in
    eval code and :func:`_flows`."""
    from approval.detection.literal_stdin import _PROCSUB_RE, _pipeline_stages, _reads_stdin_program
    from approval.detection.patterns import (
        _MAX_EVAL_NESTING, _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _nested_payloads,
        _shell_segment_tokens,
    )
    from approval.detection.wrappers import _MAX_CARRIER_DEPTH, _wrapper_prefix_end, launcher_payloads

    evals = _MAX_EVAL_NESTING - depth  # the evals a stage, a substitution or a listing may still unwrap
    # The output is the command: a command word that is one whole `$(…)` / backtick substitution. A listing
    # nested deeper in it still feeds that output (`$(echo $(sudo -l reboot))`), so only the outermost such
    # word is read, once (spans arrive out of order and nest; rescanning each level was cubic).
    covered = -1
    for word_start, word_end, word in sorted(_iter_shell_command_word_spans(command)):
        if word_start < covered or (body := _substitution_body(word)) is None:
            continue
        covered = word_end
        for start, _, inner in _iter_shell_command_word_spans(body):
                name = _deobfuscate_shell_word_for_detection(inner)
                if (_is_sudo(name) or _is_eval(name)) and (listed := _listed(body, start, evals=evals, capped=capped)):
                    yield listed
    # eval runs its arguments as code: `eval "$(sudo -l reboot)"` is `$(sudo -l reboot)` again. Inside eval
    # code a `sh -c` string is code too (`eval "sh -c '\$(sudo -l reboot)'"`), and nothing else reads it for
    # a listing (carried_command_variants scans the carriers of the command it is given, not of its eval code).
    # shlex keeps the backslash of a double-quoted `\$` / `` \` `` that bash drops, so eval code is read both ways.
    for payload, payload_depth in _nested_payloads(command, depth, capped):
        if depth or payload_depth > depth:
            bare = _DQ_ESCAPE_RE.sub(r"\1", payload) if payload_depth > depth else payload
            for code in dict.fromkeys((payload, bare)):
                if walk is not None:
                    yield from _extended(code, capped, payload_depth, walk[1], walk[0], walk[2])
                elif _may_list(code):
                    yield from _executed(code, capped, payload_depth, None)
    # The same holds for su -c, runuser -c, env -S and the other launchers inside eval code (decision 47), up to
    # as many launchers deep as the carrier walk reads at the top (review S3: each level re-read the rest).
    if walk is not None and depth and walk[2] < _MAX_CARRIER_DEPTH:
        for payload in launcher_payloads(command):
            yield from _extended(payload, capped, depth, walk[1], walk[0], walk[2] + 1)

    def argv(segment: str) -> list[str]:
        segment = _unevaled(segment, evals, capped).strip()
        return _shell_segment_tokens(segment, _wrapper_prefix_end(segment, 0)) or []

    # The output is piped to a program that runs its stdin (`| sh`, `| sudo bash -s`, `| at now`). Either side
    # may be eval (`eval sudo -l reboot | sh`, `sudo -l reboot | eval sh`): the pipe joins what eval runs.
    stages = _pipeline_stages(command)
    for left, right in itertools.pairwise(stages):
        if left is not None and right is not None \
                and (listed := _listed(left.strip(), 0, peel=True, evals=evals, capped=capped)) \
                and _reads_stdin_program(argv(right)):
            yield listed
    # The output is a shell's stdin or script, or sourced: `bash < <(sudo -l reboot)`, `source <(sudo -l x)`.
    for stage in stages:
        if stage is None or (match := _PROCSUB_RE.search(stage)) is None:
            continue
        if listed := _listed(stage, match.end(), peel=True, evals=evals, capped=capped):
            head = argv(stage[:match.start()])
            if _reads_stdin_program(head, rcfile=match.group() != "<(") or (bool(head) and head[-1] in ("source", ".")):
                yield listed
    if walk is not None:
        yield from _flows(command, evals, capped, 0)


def _flows(code: str, evals: int, capped: list[str] | None, nest: int):
    """The listings whose output *code* runs, read on its pipelines, groups and substitutions (hardening round
    3): the output passes along a pipeline to a stage that runs it (:func:`_runs_stdin`), to an output process
    substitution that runs it (``> >(sh)``), or reaches a shell as its stdin, script or rcfile through any
    process substitution of the stage (``bash … <(true) < <(sudo -l reboot)``, fix review 7 S3). Group,
    substitution and process-substitution bodies are read the same way, *nest* levels deep; past
    ``_MAX_EVAL_NESTING`` levels the code is recorded in *capped*."""
    from approval.detection.patterns import _MAX_EVAL_NESTING, _iter_shell_command_word_spans

    if nest > _MAX_EVAL_NESTING:
        if capped is not None and _MAY_LIST_RE.search(code) and _MAY_LIST_FLAG_RE.search(code):
            capped.append(code)
        return
    for pipeline in _pipelines(code):
        output: list[str] = []
        for start, end in pipeline:
            stage = code[start:end]
            if output and _runs_stdin(stage, evals, nest, capped):
                yield from output
            yield from _here_string_runs(stage, evals, nest, capped)
            output = output + _emits(stage, evals, nest)
            if output and any(_code_runs_stdin(body, evals, nest + 1, capped) for body in _bodies(stage, "output")):
                yield from output
            yield from _fed_procsubs(stage, evals, nest)
            group = _group_body(stage)
            for body in ([group] if group is not None else []) + _bodies(stage, "input") + _bodies(stage, "output"):
                yield from _flows(body, evals, capped, nest + 1)
            if (spliced := _xargs_arg_file(stage)) is not None:
                yield from _flows(spliced, evals, capped, nest + 1)
    # A command word that is or holds a substitution runs what that substitution emits: `$(bwrap … sudo -l
    # reboot)`, `""$(sudo -l reboot)`, `$(sudo -l reboot)''` (fix review 6 N3).
    for _, _, word in _iter_shell_command_word_spans(code):
        for body in _bodies(word, "substitution"):
            yield from _emitted(body, evals, nest + 1)


def _emits(stage: str, evals: int, nest: int) -> list[str]:
    """The listings whose output *stage* writes: a listing (behind wrappers or eval), a group or eval code that
    emits one, or a command that gets one in a substitution or an input process substitution and prints it."""
    group = _group_body(stage)
    if group is not None:
        return _emitted(group, evals, nest + 1)
    if listed := _listed(stage.strip(), 0, peel=True, evals=evals):
        return [listed]
    code, left = _uneval(stage, evals, None)
    if code is not stage:
        return _emitted(code, left, nest + 1)
    return [listed for body in _bodies(stage, "input") for listed in _emitted(body, evals, nest + 1)]


def _emitted(code: str, evals: int, nest: int) -> list[str]:
    from approval.detection.patterns import _MAX_EVAL_NESTING

    if nest > _MAX_EVAL_NESTING:
        return []
    return [listed for pipeline in _pipelines(code) for start, end in pipeline
            for listed in _emits(code[start:end], evals, nest)]


def _runs_stdin(stage: str, evals: int, nest: int, capped: list[str] | None) -> bool:
    """Whether *stage* runs the text on its stdin: a program that reads it as code (``literal_stdin``'s test,
    with BASH_ENV / ENV), a group or eval code with such a program (``(sh)``, ``eval 'cat | sh'``), a launcher
    whose command is one (``su -c sh``), or xargs making the text its program (``xargs sudo``, ``xargs bash -c``)."""
    from approval.detection.literal_stdin import reads_stdin_stage
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _read_shell_word, _shell_segment_tokens
    from approval.detection.wrappers import _wrapper_prefix_end, launcher_payload

    group = _group_body(stage)
    if group is not None:
        return _code_runs_stdin(group, evals, nest + 1, capped)
    code, left = _uneval(stage, evals, None)
    if code is not stage:
        return _code_runs_stdin(code, left, nest + 1, capped)
    if reads_stdin_stage(stage):
        return True
    segment = stage.strip()
    chain: list[int] = []
    program = _wrapper_prefix_end(segment, 0, chain)
    for start in [*chain, program]:
        tokens = _shell_segment_tokens(segment, start) or []
        word = _deobfuscate_shell_word_for_detection(tokens[0]) if tokens else ""
        name = re.split(r"[\\/]", word)[-1].lower()
        if name == "xargs":
            return _xargs_runs_items(tokens)
        if start == program:
            if payload := launcher_payload(name, tokens):
                return _code_runs_stdin(payload, evals, nest + 1, capped)
            raw = _read_shell_word(segment, program)[2]
            return bool(tokens) and _program_runs_stdin(word, name, tokens, raw, evals, nest, capped)
    return False


def _program_runs_stdin(word: str, name: str, tokens: list[str], raw: str, evals: int, nest: int,
                        capped: list[str] | None) -> bool:
    """The runners one step from a blocked form (review S4): a shell whose ``-c`` code runs its stdin (``sh -c
    sh``, ``bash -c 'cat | sh'``), ``su`` / ``runuser`` with no command and ``sudo -s`` / ``-i`` with none (each
    starts a shell on stdin), ``$SHELL``, and a command word that is what a substitution reading stdin prints
    (``$(cat)``, also as eval's code: ``eval "$(cat)"``). That last is the program word *raw* as the shell reads
    it, so its code is judged whole however it is spaced (``$( cat - )``, fix review MF3); the tokens split it."""
    from approval.detection.literal_stdin import _reads_stdin_program
    from approval.detection.patterns import _SHELL_NAMES
    from approval.detection.stdin_programs import _bash_exec_payload

    if word in ("$SHELL", "${SHELL}"):
        name, tokens = "sh", ["sh", *tokens[1:]]
        if _reads_stdin_program(tokens):
            return True
    if name in _SHELL_NAMES:
        found, payload = _bash_exec_payload(tokens[1:])
        return found and payload is not None and _code_runs_stdin(payload, evals, nest + 1, capped)
    if name in ("su", "runuser"):
        return True  # launcher_payload found no command: su starts the user's shell
    if name == "sudo":
        return any(option in ("--shell", "--login") or re.fullmatch(r"-[A-Za-z]*[is][A-Za-z]*", option)
                   for option in tokens[1:])
    body = _substitution_body(raw)
    return body is not None and _passes_stdin(body)


def _passes_stdin(code: str) -> bool:
    """Whether *code* prints the text on its stdin: a pipeline of it starts with ``tee``, or with ``cat``,
    ``tac``, ``head`` or ``tail`` given no file but stdin."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _shell_segment_tokens
    from approval.detection.stdin_programs import is_stdin_path
    from approval.detection.wrappers import _wrapper_prefix_end

    for (start, end), *_ in _pipelines(code):
        segment = code[start:end].strip()
        argv = _shell_segment_tokens(segment, _wrapper_prefix_end(segment, 0)) or []
        name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower() if argv else ""
        if name == "tee":
            return True
        if name not in ("cat", "tac", "head", "tail"):
            continue
        operands, args = [], iter(argv[1:])
        for arg in args:
            if name in ("head", "tail") and arg in ("-n", "-c", "--lines", "--bytes"):
                next(args, None)
            elif arg == "-" or not arg.startswith("-"):
                operands.append(arg)
        if all(arg == "-" or is_stdin_path(arg) for arg in operands):
            return True
    return False


def _code_runs_stdin(code: str, evals: int, nest: int, capped: list[str] | None) -> bool:
    """Whether a stage of *code* runs the text on its stdin. Code nested past ``_MAX_EVAL_NESTING`` that may run
    it is recorded in *capped*, so the caller fails closed (review S2): this is only asked with a listing's
    output pending."""
    from approval.detection.patterns import _MAX_EVAL_NESTING

    if nest > _MAX_EVAL_NESTING:
        if capped is not None and _MAY_RUN_RE.search(code):
            capped.append(code)
        return False
    return any(_runs_stdin(code[start:end], evals, nest, capped)
               for pipeline in _pipelines(code) for start, end in pipeline)


def _xargs_runs_items(tokens: list[str]) -> bool:
    """Whether ``xargs …`` (*tokens*) runs its input items as the program: its command is only wrappers
    (``xargs sudo``, ``xargs nice``), or a shell or interpreter whose code the items become (``xargs -0 bash -c``)."""
    from approval.detection.patterns import _argv_carried_program, _shell_segment_tokens
    from approval.detection.stdin_programs import _xargs_stdin_program
    from approval.detection.wrappers import _wrapper_prefix_end

    values = tokens[1:]
    program = _argv_carried_program("xargs", values)
    if program is None or program >= len(values):
        return False  # no command: xargs runs echo
    command = shlex.join(values[program:]) + " x"
    if _wrapper_prefix_end(command, 0) == len(command) - 1:
        return True
    # `xargs -I{} {}`: the replace string is the program, so each item runs as it (review S4).
    replace = _xargs_replace(values[:program])
    if replace and (argv := _shell_segment_tokens(command, _wrapper_prefix_end(command, 0)) or []) and replace in argv[0]:
        return True
    return _xargs_stdin_program(0, [(0, 0, token) for token in tokens], values) is not None


def _xargs_replace(options: list[str]) -> str | None:
    """The replace string xargs *options* set: ``-I R`` / ``-IR``, ``-i`` (``{}``) / ``-iR``, ``--replace[=R]``."""
    replace, index = None, 0
    while index < len(options):
        option, index = options[index], index + 1
        if option.startswith("--replace"):
            replace = option.partition("=")[2] or "{}"
        elif option.startswith("-") and not option.startswith("--"):
            for at, char in enumerate(option[1:], start=2):
                rest = option[at:]
                if char == "I":
                    replace = rest or (options[index] if index < len(options) else None)
                elif char == "i":
                    replace = rest or "{}"
                elif char not in "adELnPsel":
                    continue
                index += not rest and char in "adELnPsI"  # the value is the next word
                break
    return replace


def _here_string_runs(stage: str, evals: int, nest: int, capped: list[str] | None):
    """Listings in a here-string's substitutions when *stage* runs its stdin: the shell expands the word before
    the program reads it, so ``sh <<< "$(sudo -l reboot)"`` and ``bash <<< $(sudo -l reboot)`` run the listing
    (review S4). Single-quoted text is literal, and ``literal_stdin`` reads it."""
    from approval.detection.patterns import _read_shell_word

    if "<<<" not in stage:
        return
    for match in re.finditer(r"<<<\s*", stage):
        _, end, word = _read_shell_word(stage, match.end())
        listed = [listed for body in _bodies(word, "substitution") for listed in _emitted(body, evals, nest + 1)]
        if listed and _runs_stdin(stage[:match.start()] + " " + stage[end:], evals, nest, capped):
            yield from listed


def _xargs_arg_file(stage: str) -> str | None:
    """``xargs -a <(…) sh -c`` read as ``… | xargs sh -c``: the process substitution is the file xargs reads."""
    from approval.detection.stdin_programs import _xargs_arg_file_splice
    from approval.detection.wrappers import _wrapper_prefix_end

    if "xargs" not in stage:
        return None
    segment = stage.strip()
    chain: list[int] = []
    _wrapper_prefix_end(segment, 0, chain)
    for start in chain:
        if segment.startswith("xargs", start) and (spliced := _xargs_arg_file_splice(segment, start)):
            return spliced[2].lstrip()
    return None


def _fed_procsubs(stage: str, evals: int, nest: int):
    """Listings that a process substitution of *stage* hands its shell as stdin, script or rcfile, or to
    ``source``: every one in the stage, including one on fd N the shell reads (``--rcfile /dev/fd/3``)."""
    from approval.detection.literal_stdin import _PROCSUB_RE, _StageHeads, _closing_parens, _env_reads_stdin, fd_stdin_stage

    if "<" not in stage or "(" not in stage:
        return
    for reading in filter(None, (stage, fd_stdin_stage(stage))):
        closing, heads = _closing_parens(reading), _StageHeads(reading)
        for match in _PROCSUB_RE.finditer(reading):
            end = closing.get(match.end() - 1)
            if end is None or not (listed := _emitted(reading[match.end():end], evals, nest + 1)):
                continue
            stdin = match.group() != "<("
            if heads.feeds(match.start(), rcfile=stdin) or (stdin and _env_reads_stdin(reading[:match.start()])):
                yield from listed


def _pipelines(code: str) -> list[list[tuple[int, int]]]:
    """The ``(start, end)`` spans of the top-level pipelines' stages of *code*. Quotes, substitutions,
    ``( … )``, ``{ …; }`` and process substitutions stay inside one stage; ``|&`` joins two stages, and the
    ``&`` of ``>&``, ``<&`` and ``&>`` is a redirection, not a separator (decision 30)."""
    from approval.detection.parser_budget import _scan_shell

    pipelines, stages, start, depth, skip = [], [], 0, 0, -1
    for kind, i, j, quote in _scan_shell(code, subst="uq", brace=True, comments=True):
        if kind != "char" or quote is not None or i < skip:
            continue
        char = code[i]
        if char in "({" and (char == "(" or _brace_word(code, i)):
            depth += 1
        elif char in ")}" and (char == ")" or _brace_word(code, i)):
            depth = max(depth - 1, 0)
        if depth or char not in "|&;\n":
            continue
        before, after = code[i - 1:i], code[i + 1:i + 2]
        if char == "&" and (before in ("<", ">") or after == ">"):
            continue
        stages.append((start, i))
        start = j
        if char == "|" and before not in ("|", ">") and after != "|":
            if after == "&":
                start = skip = i + 2
            continue
        pipelines.append(stages)
        stages = []
    stages.append((start, len(code)))
    pipelines.append(stages)
    return [kept for pipeline in pipelines
            if (kept := [(_stage_start(code, s, e), e) for s, e in pipeline if code[s:e].strip()])]


def _stage_start(code: str, start: int, end: int) -> int:
    """Where the command of the stage ``code[start:end]`` starts, after any leading reserved words."""
    match = _RESERVED_LEAD_RE.match(code, start, end)
    return match.end() if match else start


def _brace_word(code: str, i: int) -> bool:
    """Whether the ``{`` / ``}`` at *i* is the reserved word of a group, not text (``a{b,c}``, ``{}``)."""
    if code[i] == "{":
        return code[i + 1:i + 2].isspace() and (code[max(0, i - 64):i].rstrip()[-1:] or ";") in ";&|({\n"
    return (code[i - 1:i] or " ").isspace() or code[i - 1:i] == ";"


def _group_body(stage: str) -> str | None:
    """The code of a ``( … )`` subshell or ``{ …; }`` group that *stage* is, else None."""
    from approval.detection.literal_stdin import _closing_parens

    text = stage.strip()
    if text.startswith("(") and not text.startswith("(("):
        close = _closing_parens(text).get(0)
        return text[1:close] if close is not None else None
    if text[:1] == "{" and text[1:2].isspace() and (close := text.rfind("}")) > 0:
        return text[1:close]
    return None


def _bodies(text: str, kind: str) -> list[str]:
    """The code inside *text*'s top-level substitutions and process substitutions, outside single quotes:
    *kind* ``substitution`` (``$(…)``, backticks), ``input`` (those and ``<(…)``) or ``output`` (``>(…)``)."""
    from approval.detection.literal_stdin import _closing_parens
    from approval.detection.parser_budget import _scan_shell

    if "(" not in text and "`" not in text:
        return []
    bodies, closing = [], None
    for step, i, j, quote in _scan_shell(text, subst="uq"):
        if step == "subst" and kind != "output" and j is not None:
            bodies.append(text[i + 1:j - 1] if text[i] == "`" else text[i + 2:j - 1])
        elif step == "char" and quote is None and text.startswith("(", i + 1) and kind != "substitution" \
                and text[i] == ("<" if kind == "input" else ">"):
            closing = _closing_parens(text) if closing is None else closing
            if (end := closing.get(i + 1)) is not None:
                bodies.append(text[i + 2:end])
    return bodies


def _flowed(command: str, evals: int) -> str:
    """*command* with every listing saved to a variable or a file put back where it is read: each later ``$x``
    / ``${x}`` of ``x=$(sudo -l reboot)`` becomes ``$(sudo -l reboot)``, so the command word, ``eval $x`` and
    ``echo $x | sh`` read as the plain form; each later word ``f`` of ``sudo -l reboot > f`` (or ``| tee f``)
    becomes ``<(sudo -l reboot)``, so ``sh f``, ``sh < f``, ``source f`` and ``cat f | sh`` read as the
    process-substitution forms. All flows go into this one reading, in one pass, so none is dropped and a long
    script costs one more reading however many it holds (review S1, S3); a word two flows reach reads both
    listings. A file word at a command position is left alone: the shell looks that name up on PATH; so is one a
    ``-n`` shell reads, which parses it and runs nothing (N2)."""
    from approval.detection.patterns import _iter_shell_command_starts

    variables: dict[str, list[tuple[int, list[str]]]] = {}
    files: dict[str, list[tuple[int, list[str]]]] = {}
    for after, name, listed in _variable_flows(command, evals):
        variables.setdefault(name, []).append((after, listed))
    for after, name, listed in _file_flows(command, evals):
        files.setdefault(name, []).append((after, listed))
    if not variables and not files:
        return command
    starts = set(_iter_shell_command_starts(command)) if files else set()
    noexec, ordered = _NOEXEC_RE.search(command) is not None, sorted(starts)
    # File names that are not one plain run (`$f.log`, `a+b`) first, then variable references, then plain words.
    others = "|".join(re.escape(name) for name in sorted(files, key=len, reverse=True)
                      if not _PLAIN_WORD_RE.fullmatch(name))
    word_re = re.compile((rf"(?<![\w./~-])(?:{others})(?![\w./~-])|" if others else "")
                         + r"\$(?:\{(?P<braced>[A-Za-z_]\w*)\}|(?P<bare>[A-Za-z_]\w*))|(?<![\w./~-])[\w./~-]+(?![\w./~-])")

    def put_back(match: re.Match) -> str:
        text, name = match.group(), match.group("braced") or match.group("bare")
        if name in variables:
            flows, opener = variables[name], "$("
        elif text in files and match.start() not in starts:
            flows, opener = files[text], "<("
        else:
            return text
        listed = [item for after, items in flows if after <= match.start() for item in items]
        if not listed or (opener == "<(" and noexec and _parsed_only(command, ordered, match.start(), text)):
            return text
        return opener + "; ".join(_canonical(item) for item in dict.fromkeys(listed)) + ")"

    return word_re.sub(put_back, command)


def _parsed_only(command: str, starts: list[int], at: int, name: str) -> bool:
    """Whether the file word *name* at offset *at* is read by a shell that runs none of it: one whose ``-n`` is
    noexec (``_NOEXEC_SHELLS``), with no ``-c`` string, whose script or stdin the word is (``bash -n f``, ``sh
    -n < f``), and whose options only set noexec (:func:`_noexec_only`)."""
    from approval.detection.literal_stdin import _script_word
    from approval.detection.patterns import (
        _deobfuscate_shell_word_for_detection, _shell_command_segment, _shell_segment_tokens)
    from approval.detection.stdin_programs import _bash_exec_payload
    from approval.detection.wrappers import _wrapper_prefix_end

    index = bisect.bisect_right(starts, at) - 1
    if index < 0:
        return False
    segment = _shell_command_segment(command, starts[index])
    argv = _shell_segment_tokens(segment, _wrapper_prefix_end(segment, 0)) or []
    if not argv or re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(argv[0]))[-1].lower() not in _NOEXEC_SHELLS:
        return False
    word = _script_word(argv, rcfile=False)
    if word is None or _deobfuscate_shell_word_for_detection(argv[word]) != name or _bash_exec_payload(argv[1:])[0]:
        return False
    return _noexec_only(argv[1:word])


def _noexec_only(options: list[str]) -> bool:
    """Whether shell *options* set noexec and nothing that may run the script after all: each one is a ``-n``
    bundle that may add only ``-v`` / ``-x`` / ``-e`` / ``-u``, ``-o noexec``, ``--`` or a redirection (fix review
    MF1). Any other option fails closed: a ``+`` option (``+n``, ``+o noexec``), a long option (zsh and yash
    ``--exec``), another ``-o`` name (zsh and yash ``-o exec``) and ``-i`` (an interactive shell ignores ``-n``)."""
    noexec, words = False, iter(options)
    for option in words:
        if re.fullmatch(r"-[nvxeu]+", option):
            noexec = noexec or "n" in option
        elif option == "-o" and next(words, None) == "noexec":
            noexec = True
        elif re.fullmatch(r"[<>&|]+", option):
            next(words, None)  # the redirection's word
        elif option != "--":
            return False
    return noexec


def _variable_flows(command: str, evals: int):
    """``(after, x, listings)`` for each ``x=$(…)`` whose substitution emits listings: ``$x`` after offset
    *after* reads them."""
    from approval.detection.patterns import _iter_shell_command_starts, _read_shell_word

    if "=" not in command:
        return
    starts = None
    for match in _ASSIGNED_RE.finditer(command):
        starts = set(_iter_shell_command_starts(command)) if starts is None else starts
        if match.start() not in starts and not _DECLARING_RE.search(command, max(0, match.start() - 64), match.start()):
            continue
        _, value_end, value = _read_shell_word(command, match.end())
        body = _substitution_body(value)
        listed = _emitted(body, evals, 1) if body is not None else []
        if listed:
            yield value_end, match.group(1), listed


def _file_flows(command: str, evals: int):
    """``(after, f, listings)`` for each file ``f`` a stage writes listings to (``sudo -l reboot > f``, ``… |
    tee f``): a word ``f`` after offset *after* reads them."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _shell_segment_tokens

    if ">" not in command and "tee" not in command:
        return
    for pipeline in _pipelines(command):
        output: list[str] = []
        for start, end in pipeline:
            stage = command[start:end]
            output = output + _emits(stage, evals, 1)
            if not output:
                continue
            files = _stdout_files(stage)
            tokens = _shell_segment_tokens(stage.strip(), 0) or []
            if tokens and os.path.basename(_deobfuscate_shell_word_for_detection(tokens[0])) == "tee":
                files += [token for token in tokens[1:] if not token.startswith("-")]
            for name in filter(None, dict.fromkeys(map(_deobfuscate_shell_word_for_detection, files))):
                if name.startswith("/") and re.sub(r"\A/+", "/", os.path.normpath(name)) == "/dev/null":
                    continue  # it keeps nothing: `sudo -l reboot >//dev/null; bash -s </dev/null` runs no listing
                yield end, name, output


def _stdout_files(stage: str) -> list[str]:
    """The files that the stdout of *stage* goes to at some step of its redirections, read left to right as
    the shell applies them: ``> f``, ``> f 2>&1``, ``2>&1 > f``, ``&> f``, ``2> f 1>&2`` and ``2> f 1>&2-``
    write the listing to ``f``; ``2> f``, ``2>> f`` and ``2> f > /dev/null`` give it stderr only (FB2). A path
    naming a descriptor (``/dev/stderr``, ``/dev/fd/N``, ``/proc/self/fd/N``) is that descriptor's file at that
    step. When stdout may point to a descriptor the reading cannot place (``> /proc/$$/fd/2``, ``>&$n``, ``>
    $log``), every file of the stage counts (fix review MF2)."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection

    unknown = object()  # what a descriptor points to when it may be any file of the stage
    fds: dict[str, object] = {}  # descriptor -> the file word it points to; None: no file of this stage
    files, words, unplaced = [], [], False

    def target(word: str) -> object:
        name = _deobfuscate_shell_word_for_detection(word)
        path = re.sub(r"\A/+", "/", os.path.normpath(name)) if name.startswith("/") else name
        if not re.search(r"[$`*?\[]", name) and (descriptor := _DESCRIPTOR_PATH_RE.fullmatch(path)):
            return fds.get(_STANDARD_FDS.get(descriptor.group("std"), descriptor.group("fd")))
        words.append(word)
        # A word that may expand to a descriptor path, or a /proc or /dev/fd path not of this process's own.
        return unknown if re.search(r"[$`*?\[]", name) or path.startswith(("/proc/", "/dev/fd/")) else word

    for match in _REDIRECT_RE.finditer(stage):
        op, word = match.group("op"), match.group("word")
        fd = match.group("fd") or ("0" if op[0] == "<" else "1")
        if op.startswith("<<"):
            fds[fd] = None  # a here-document's text
        elif op in (">&", "<&") and (move := re.fullmatch(r"(\d+)(-?)|-", word)):
            fds[fd] = fds.get(move.group(1)) if move.group(1) else None
            if move.group(2):
                fds[move.group(1)] = None
        elif op in ("&>", "&>>") or (op == ">&" and not match.group("fd")):  # `>&f` is `&> f`
            fds["1"] = target(word)
            fds["2"] = fds["1"]
        else:  # `N>&f` is an error; read it as `N> f`
            fds[fd] = target(word)
        if fds.get("1") is unknown:
            unplaced = True
        elif fds.get("1") is not None:
            files.append(fds["1"])
    return files + words if unplaced else files


def _canonical(listed: str) -> str:
    """The plain listing (``sudo -l CMD``) for a yield ``sudo CMD``."""
    return "sudo -l " + listed.removeprefix("sudo ")


def _substitution_body(word: str) -> str | None:
    """The command inside *word* when the whole word is one command substitution (double quotes allowed)."""
    if len(word) > 1 and word[0] == word[-1] == '"':
        word = word[1:-1]
    if word.startswith("$(") and word.endswith(")"):
        return word[2:-1]
    if len(word) > 1 and word[0] == word[-1] == "`" and "`" not in word[1:-1]:
        return word[1:-1]
    return None


def _is_sudo(word: str) -> bool:
    if match := _PARAM_DEFAULT_RE.fullmatch(word):
        word = match.group(1)
    return os.path.basename(word).lower() == "sudo"


def _is_eval(word: str) -> bool:
    return os.path.basename(word).lower() == "eval"


def _unevaled(text: str, evals: int, capped: list[str] | None) -> str:
    """*text* with each leading ``eval`` replaced by the code it runs (``eval eval 'bash -s'`` is ``bash -s``),
    at most *evals* of them, so a pipe or a process substitution joins what eval runs. Code that still starts
    with eval past that is recorded in *capped*, as the floor's own walk does."""
    return _uneval(text, evals, capped)[0]


def _uneval(text: str, evals: int, capped: list[str] | None) -> tuple[str, int]:
    """:func:`_unevaled` and the evals still left; *text* itself (the same object) when it runs no eval."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _eval_payload, _shell_segment_tokens
    from approval.detection.wrappers import _wrapper_prefix_end

    while True:
        segment = text.strip()
        tokens = _shell_segment_tokens(segment, _wrapper_prefix_end(segment, 0)) or []
        if not tokens or not _is_eval(_deobfuscate_shell_word_for_detection(tokens[0])):
            return text, evals
        if evals <= 0:
            if capped is not None:
                capped.append(text)
            return text, evals
        text, evals = _eval_payload(tokens[1:]) or "", evals - 1


def _listed(text: str, start: int, *, peel: bool = False, evals: int = 0,
            capped: list[str] | None = None) -> str | None:
    """``sudo CMD`` when the command at *start* in *text* is a listing ``_SUDO_LIST`` exempts, else None. An
    ``eval`` there is read through, up to *evals* of them (:func:`_unevaled`). With *peel*, wrappers before it
    are skipped, up to the ``sudo`` whose list flag stops the wrapper walk (``nice sudo -l reboot``)."""
    from approval.detection.patterns import _shell_command_segment, _shell_segment_tokens, _skip_shell_whitespace
    from approval.detection.wrappers import _wrapper_prefix_end

    start = _skip_shell_whitespace(text, start)
    if peel:
        chain: list[int] = []
        end = _wrapper_prefix_end(text, start, chain)
        start = chain[-1] if end == start and chain else end
    segment = _shell_command_segment(text, start)
    code = _unevaled(segment, evals, capped)
    if code is not segment:
        return _listed(code, 0, peel=True)
    tokens = _shell_segment_tokens(segment, 0)
    if not tokens or not _is_sudo(tokens[0]):
        return None
    index = 1
    while index < len(tokens) and _NON_INTERACTIVE_RE.fullmatch(tokens[index]):
        index += 1
    if index + 1 >= len(tokens) or not _LIST_FLAG_RE.fullmatch(tokens[index]):
        return None
    return "sudo " + shlex.join(tokens[index + 1:])
