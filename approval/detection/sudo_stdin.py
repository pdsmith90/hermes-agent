"""The sudo stdin guard: with no ``SUDO_PASSWORD`` configured, a command that makes sudo read its
password from stdin (``-S`` / ``--stdin``) is the model piping a guessed password, so it is refused
on every approval mode. With ``SUDO_PASSWORD`` set for the bound profile, ``_transform_sudo_command``
adds ``-S`` itself and the guard stays off.

Detection reuses the hardline floor's command-position machinery (wrapper peeling, carried
``sh -c`` / ``env -S`` / ``eval`` payloads, subshells and compound commands), then parses sudo's
own option grammar at each ``sudo`` / ``sudoedit`` word: getopt bundles (``-ES`` is ``-E -S``,
``-uS`` is ``-u S``), operand-taking options, unambiguous long-option prefixes (``--st`` is
``--stdin``), interspersed ``VAR=value`` words and redirections between options.

This is heuristic hardening of the in-process approval floor, not a security boundary.
"""

import functools
import itertools
import re

from agent.secret_scope import UnscopedSecretError, get_secret
from approval.detection import parser_budget as _parser_budget
from approval.detection.env_split import _env_split_payload, _split_env_string, env_long_option
from approval.detection.parser_budget import _scan_shell
from approval.detection.patterns import (
    _ARGV_CARRIERS, _ENV_ASSIGNMENT_RE, _PARSER_LIMIT_DESCRIPTION, _PIPE_INTERPRETERS_RE, _SHELL_NAMES, _carrier_words,
    _command_parser_limit_exceeded, _deobfuscate_shell_word_for_detection, _iter_shell_command_starts,
    _iter_shell_command_word_spans, _normalize_command_for_detection, _read_shell_word, _shell_command_segment,
    _shell_segment_tokens,
)
from approval.detection.wrappers import (
    _long_option, _option_kind, _short_bundle, _skip_redirects, _wrapper_prefix_end, hardline_detection_variants,
)

SUDO_STDIN_DESCRIPTION = "sudo password guessing via stdin (sudo -S/--stdin)"

_SUDO_WORDS = frozenset({"sudo", "sudoedit"})
_CASE_WORD_RE = re.compile(r"\bcase\b")
_ENV_EXPANSION_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")

# Linear over-approximation for a scan that ran out of budget: a sudo word followed, inside the
# same simple command, by a short bundle holding S or a --st... long option.
_SUDO_STDIN_FALLBACK_RE = re.compile(r"\bsudo(?:edit)?\b[^;&|\n]*?\s['\"]*-(?:[A-Za-z]*S|-st)")

# Fork backstop (pds's whole-text rule): `sudo -S` right after a separator anywhere in the text, so a
# string the walk does not unwrap still blocks (`ssh h 'echo pw | sudo -S ls'`, `nsenter … sh -c`,
# `python3 -c 'os.system(…)'`). Case-sensitive (`sudo -s` is a shell), and a `$(` or backtick is not a
# start here (`echo '$(sudo -S x)'` is quoted text; a real substitution is read by the walk).
_SUDO_STDIN_BACKSTOP_RE = re.compile(r"(?:^|[;&|\n])\s*sudo\s+(?:-S|--stdin)\b")
# Carriers nest (`ssh a "ssh b '…'"`); past this depth, text that still names sudo with an S flag fails closed.
_MAX_CARRIED_DEPTH = 4
_INTERPRETER_RE = re.compile(_PIPE_INTERPRETERS_RE)
# A shell string handed to a call that runs it through a shell (Python os.system / os.popen / subprocess with
# shell=True, Perl and Ruby system / exec, PHP shell_exec / passthru, Node child_process).
_CALL_STRING_RE = re.compile(
    r"""\b(?:system|popen[234]?|exec|shell_exec|passthru|execSync|spawnSync|spawn|getoutput|getstatusoutput"""
    r"""|check_output|check_call|call|run|Popen)\s*\(\s*[rbuRBU]{0,2}(["'`])(.*?)(?<!\\)\1""", re.DOTALL)


def _sudo_requests_stdin(segment: str) -> bool:
    """Whether the simple command *segment*, starting at a sudo/sudoedit word, sets ``-S`` before
    its command operand. Adapted from beardthelion's option walk in #122933."""

    _, pos, _ = _read_shell_word(segment, 0)
    while True:
        start, pos, word = _read_shell_word(segment, _skip_redirects(segment, pos))
        if start == pos:
            return False
        token = _long_option("sudo", _deobfuscate_shell_word_for_detection(word))
        if token == "--" or token == "-":
            return False
        if not token.startswith("-"):
            if _ENV_ASSIGNMENT_RE.fullmatch(token):
                continue  # sudo parses options through interspersed VAR=value words
            return False
        if token.startswith("--"):
            if token.split("=", 1)[0] == "--stdin":
                return True
        elif "S" in _short_bundle("sudo", token)[0]:
            return True
        if "=" not in token and _option_kind("sudo", token) is not None:
            _, pos, _ = _read_shell_word(segment, _skip_redirects(segment, pos))


def _case_bodies_marked(variant: str) -> str:
    """*variant* with a line break after each unquoted ``)`` when it holds a ``case`` word: the
    pattern's ``)`` in ``case x in a) cmd;; esac`` / ``(a) cmd`` puts ``cmd`` at a command position the
    shared start finder does not mark. A ``)`` closing a subshell gains a harmless extra start."""
    if not _CASE_WORD_RE.search(variant):
        return variant
    cuts = [j for kind, i, j, quote in _scan_shell(variant, subst="u", brace=True, comments=True)
            if kind == "char" and quote is None and variant[i] == ")"]
    bounds = [0, *cuts, len(variant)]
    return "\n".join(variant[a:b] for a, b in itertools.pairwise(bounds))


def _env_split_operand(tokens: list[str]) -> str | None:
    """The raw ``env -S`` / ``--split-string`` operand, for operands the literal projection declines."""
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token == "--" or not token.startswith("-"):
            return None
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        if token.startswith("--"):
            name, equals, value = token.partition("=")
            if env_long_option(name) == "--split-string":
                return value if equals else following
            index += 1 if equals or _option_kind("env", token) is None else 2
            continue
        _, owner, rest = _short_bundle("env", token)
        if owner == "-S":
            return rest or following
        index += 2 if owner and not rest else 1
    return None


def _unprojected_env_split_runs_sudo(variant: str, start: int, word: str) -> bool:
    """``env -S 'F=-S sudo ${F} id'``: env expands ``${NAME}`` in its split string, which the literal
    projection declines to evaluate. A sudo program word there may take its flags from the
    expansion, so it fails closed."""

    if re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower() != "env":
        return False
    tokens = _shell_segment_tokens(_shell_command_segment(variant, start), 0)
    if not tokens or _env_split_payload(tokens) is not None:
        return False
    operand = _env_split_operand(tokens)
    if not operand or "$" not in operand:
        return False
    # Split by env's own word rules (`sudo\\_-S` is two words) with each ${NAME} read as unset.
    words = [w for w in _split_env_string(_ENV_EXPANSION_RE.sub("", operand)) or () if not _ENV_ASSIGNMENT_RE.fullmatch(w)]
    return bool(words) and re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(words[0]))[-1].lower() in _SUDO_WORDS


def _wrapper_chain_sudo_starts(variant: str):
    """Offsets of sudo words inside a leading exec-wrapper chain (``xargs sudo -S id``,
    ``nice -n 5 sudo -S id``): the shared word walk stops at wrappers it has no grammar for, and
    the wrapper peel blanks sudo along with the rest of the chain. Option values are not wrappers."""
    for start in _iter_shell_command_starts(variant):
        wrappers: list[int] = []
        _wrapper_prefix_end(variant, start, wrappers)
        for offset in wrappers:
            _, _, word = _read_shell_word(variant, offset)
            if re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower() in _SUDO_WORDS:
                yield offset


def _program_name(word: str) -> str:
    return re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower().removesuffix(".exe")


def _stdin_fed(text: str, start: int) -> bool:
    """Whether the command at *start* of a carried command *text* may get a password on its stdin from that
    text: it follows a separator there (pds's rule: a pipe into it, or an earlier command), or its own words
    redirect its input (``<<< pw``, ``< file``, a heredoc)."""
    if any(kind == "char" and quote is None and text[i] in ";&|\n"
           for kind, i, _, quote in _scan_shell(text, 0, start, subst="uq", stop_unterminated=True, comments=True)):
        return True
    segment = _shell_command_segment(text, start)
    return any(kind == "char" and quote is None and segment[i] == "<"
               for kind, i, _, quote in _scan_shell(segment, subst="uq", comments=True))


def _carried_texts(text: str):
    """The commands the carriers in *text* run elsewhere or as code: ssh's remote command, su/runuser -c, the
    program of docker/kubectl exec, nsenter and the other argv carriers, a shell's -c string, eval's code, and the
    shell string interpreter code hands to system(), popen(), exec() or subprocess."""
    from approval.detection.stdin_programs import _bash_exec_payload, _eval_payload, carrier_splice

    for start, _, word in _iter_shell_command_word_spans(text):
        name = _program_name(word)
        segment = _shell_command_segment(text, start)
        if name in _SHELL_NAMES or name == "eval":
            values = [value for _, _, value in _carrier_words(text, start, start + len(segment))[1:]]
            payload = _eval_payload(values) if name == "eval" else _bash_exec_payload(values, name)[1]
            if payload:
                yield payload
        elif name in _ARGV_CARRIERS or name in ("ssh", "su", "runuser"):
            splice = carrier_splice(text, start, name)
            if splice is not None:
                # An argv carrier's replacement only drops the carrier: its program is the text after it.
                yield re.sub(r"^ :?\n", "", splice[2]) or _shell_command_segment(text, splice[1])
        elif _INTERPRETER_RE.fullmatch(name) and "sudo" in segment:
            for token in (_shell_segment_tokens(segment, 0) or ())[1:]:
                yield from (match.group(2) for match in _CALL_STRING_RE.finditer(token) if "sudo" in match.group(2))


@functools.lru_cache(maxsize=64)
def _carried_requests_stdin(text: str, depth: int) -> bool:
    """Whether the carried command *text* (or a command carried inside it) runs a sudo that reads its stdin where
    *text* feeds that stdin. A sudo the carried command does not feed reads the carrier's own stdin (the ssh
    session's, the container's), which the upstream fix leaves alone (``ssh host sudo -S whoami``)."""
    if depth > _MAX_CARRIED_DEPTH:
        dequoted = re.sub(r"[\\'\"]", "", text)
        return "sudo" in dequoted.lower() and _STDIN_FLAG_HINT_RE.search(dequoted) is not None
    starts = [start for start, _, word in _iter_shell_command_word_spans(text) if _program_name(word) in _SUDO_WORDS]
    for start in (*starts, *_wrapper_chain_sudo_starts(text)):
        if _sudo_requests_stdin(_shell_command_segment(text, start)) and _stdin_fed(text, start):
            return True
    return any(_may_request_sudo_stdin(carried) and _carried_requests_stdin(carried, depth + 1)
               for carried in _carried_texts(text))


def _scan(command: str) -> tuple:
    if _command_parser_limit_exceeded(command):
        return (True, _PARSER_LIMIT_DESCRIPTION)
    capped: list[str] = []
    variants = list(dict.fromkeys(itertools.chain((command,), hardline_detection_variants(command, capped=capped))))
    for variant in itertools.chain.from_iterable(dict.fromkeys((v, _case_bodies_marked(v))) for v in variants):
        for start, _, word in _iter_shell_command_word_spans(variant):
            name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower()
            if name in _SUDO_WORDS and _sudo_requests_stdin(_shell_command_segment(variant, start)):
                return (True, SUDO_STDIN_DESCRIPTION)
            if _unprojected_env_split_runs_sudo(variant, start, word):
                return (True, SUDO_STDIN_DESCRIPTION)
        for start in _wrapper_chain_sudo_starts(variant):
            if _sudo_requests_stdin(_shell_command_segment(variant, start)):
                return (True, SUDO_STDIN_DESCRIPTION)
    # Final review S4: a carried command reads by the same option grammar as a local one (bundles, -u USER -S,
    # paths, `command`, groups, quotes), not only the backstop's literal spelling.
    for variant in variants:
        if any(_may_request_sudo_stdin(carried) and _carried_requests_stdin(carried, 1)
               for carried in _carried_texts(variant)):
            return (True, SUDO_STDIN_DESCRIPTION)
    if _SUDO_STDIN_BACKSTOP_RE.search(_normalize_command_for_detection(command)):
        return (True, SUDO_STDIN_DESCRIPTION)
    # eval code nested past the carrier depth was not inspected: fail closed like the hardline floor.
    return (True, _PARSER_LIMIT_DESCRIPTION) if capped else (False, None)


# A command can only spell sudo reading stdin when, with quoting and escapes removed, it names sudo
# and holds a short bundle with S or a --st... option, unless an expansion could build either.
# Checked first so the full command-position walk runs only on commands that may need it.
_EXPANSION_CHARS = frozenset("$`{")
_STDIN_FLAG_HINT_RE = re.compile(r"-[A-Za-z]*S|--st")


def _may_request_sudo_stdin(command: str) -> bool:

    if not _EXPANSION_CHARS.isdisjoint(command):
        return True
    text = re.sub(r"[\\'\"]", "", _normalize_command_for_detection(command))
    return "sudo" in text.lower() and _STDIN_FLAG_HINT_RE.search(text) is not None


def _sudo_password_configured() -> bool:
    """Whether the bound profile configures ``SUDO_PASSWORD``, read through the profile scope as
    ``_transform_sudo_command`` reads it: ``os.environ`` holds the launch profile's value, which
    must not switch the guard off for another profile. A multiplexed read with no scope bound
    counts as unconfigured, so the guard stays on."""
    try:
        return get_secret("SUDO_PASSWORD") is not None
    except UnscopedSecretError:
        return False


def check_sudo_stdin_guard(command: str) -> tuple:
    """``(is_blocked, description)`` for a command that makes sudo read a password from stdin."""
    if not _may_request_sudo_stdin(command) or _sudo_password_configured():
        return (False, None)
    try:
        with _parser_budget.parser_budget(command):
            return _scan(command)
    except (RecursionError, _parser_budget.ParserBudgetExceeded):
        if _SUDO_STDIN_FALLBACK_RE.search(command):
            return (True, SUDO_STDIN_DESCRIPTION)
        return (False, None)
