"""A sudo listing whose output is run, for the hardline floor (fork, 2026-12-20).

``sudo -l CMD`` runs nothing: it prints CMD's full path when sudoers permits it, so the power rules leave a
listing alone (``patterns._POWER_CMDPOS``). The shell runs that path, though, when the listing's output is the
command: ``$(sudo -l reboot)``, `` `sudo -l reboot` ``, ``eval "$(sudo -l reboot)"``, ``sudo -l reboot | sh``,
``bash < <(sudo -l reboot)``. :func:`executed_sudo_listings` yields each such listing with its list flags
dropped (``sudo reboot``), so the floor reads it as the command it runs. A listing whose output is data
(``echo $(sudo -l reboot)``, ``sudo -l reboot | tee log``, ``x=$(sudo -l reboot)``) yields nothing, and output
kept in a variable and run later is not followed. Heuristic hardening, not a security boundary.
"""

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


def executed_sudo_listings(command: str, capped: list[str] | None = None, depth: int = 0):
    """``sudo CMD`` for each sudo listing in *command* whose printed path the shell runs. eval code nested past
    the floor's ``_MAX_EVAL_NESTING`` is recorded in *capped*, as the floor's own walk does, so the caller
    fails closed."""
    from approval.detection.literal_stdin import _PROCSUB_RE, _pipeline_stages, _reads_stdin_program
    from approval.detection.patterns import (
        _MAX_EVAL_NESTING, _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _nested_payloads,
        _shell_segment_tokens,
    )
    from approval.detection.wrappers import _wrapper_prefix_end

    if "-" not in command or not _MAY_LIST_RE.search(command):
        return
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
            yield from executed_sudo_listings(payload, capped, payload_depth)
            if payload_depth > depth and (bare := _DQ_ESCAPE_RE.sub(r"\1", payload)) != payload:
                yield from executed_sudo_listings(bare, capped, payload_depth)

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
    # Only a stage's first process substitution can be one (a later one follows the first as an argument).
    for stage in stages:
        if stage is None or (match := _PROCSUB_RE.search(stage)) is None:
            continue
        if listed := _listed(stage, match.end(), peel=True, evals=evals, capped=capped):
            head = argv(stage[:match.start()])
            if _reads_stdin_program(head, rcfile=match.group() != "<(") or (bool(head) and head[-1] in ("source", ".")):
                yield listed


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
    return os.path.basename(word).lower() == "sudo"


def _is_eval(word: str) -> bool:
    return os.path.basename(word).lower() == "eval"


def _unevaled(text: str, evals: int, capped: list[str] | None) -> str:
    """*text* with each leading ``eval`` replaced by the code it runs (``eval eval 'bash -s'`` is ``bash -s``),
    at most *evals* of them, so a pipe or a process substitution joins what eval runs. Code that still starts
    with eval past that is recorded in *capped*, as the floor's own walk does."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _eval_payload, _shell_segment_tokens
    from approval.detection.wrappers import _wrapper_prefix_end

    while True:
        segment = text.strip()
        tokens = _shell_segment_tokens(segment, _wrapper_prefix_end(segment, 0)) or []
        if not tokens or not _is_eval(_deobfuscate_shell_word_for_detection(tokens[0])):
            return text
        if evals <= 0:
            if capped is not None:
                capped.append(text)
            return text
        text, evals = _eval_payload(tokens[1:]) or "", evals - 1


def _listed(text: str, start: int, *, peel: bool = False, evals: int = 0,
            capped: list[str] | None = None) -> str | None:
    """``sudo CMD`` when the command at *start* in *text* is a listing ``_SUDO_LIST`` exempts, else None. An
    ``eval`` there is read through, up to *evals* of them (:func:`_unevaled`)."""
    from approval.detection.patterns import _shell_command_segment, _shell_segment_tokens, _skip_shell_whitespace
    from approval.detection.wrappers import _wrapper_prefix_end

    start = _skip_shell_whitespace(text, start)
    if peel:
        start = _wrapper_prefix_end(text, start)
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
