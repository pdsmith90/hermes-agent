"""A compound command whose stdin is a fetching process substitution (round 3 group (d), item 47).

``{ sh; } < <(curl …)``: a redirection after a group's closer gives every command in the group that stdin, so
``sh`` runs the fetched text as ``sh < <(curl …)`` does, after a pipe too (the redirection replaces the pipe). The
rules that read ``PROGRAM < <(curl …)`` see one command, so each pipeline head of the group is read again as
``HEAD < <(BODY)``. The redirections after the closer are followed in order, the last one for fd 0 winning, with
``N< <(…)`` then ``0<&N`` (or ``/dev/fd/N``) copying the substitution in.
"""

import re
import shlex

from approval.detection.literal_stdin import _group_ends, _payload_head, _pipeline_spans

_GATE_RE = re.compile(r"<\s*+<\(")  # the cheap test before any parse
_REDIRECT_RE = re.compile(r"[ \t]*+(\d*+)(<<<|<<-?|&>>?|>>?\|?|>&|<&|<>|<)[ \t]*+")
_FD_PATH_RE = re.compile(r"/+dev/+(?:stdin|fd/+(\d+))")
_MAX_HEADS = 16


def group_procsub_fetch(text: str) -> int | None:
    """Offset of the first group of *text* whose stdin, set after its closer, is a fetching process substitution
    and one of whose pipeline heads runs it (read as ``HEAD < <(BODY)``), or None."""
    from approval.detection.interpreter_grammar import _fetches

    if not _GATE_RE.search(text):
        return None
    for opener, end in sorted(_group_ends(text).items()):
        if text[opener - 1:opener] in ("<", ">", "$"):
            continue  # a process or command substitution's own `(`
        body = _stdin_procsub(text, end)
        if body is not None and _fetches(body) and _head_runs_stdin(text[opener:end], body):
            return opener
    return None


def _stdin_procsub(text: str, end: int) -> str | None:
    """The body of the process substitution that is fd 0 after the redirections at *end*, or None."""
    from approval.detection.parser_budget import _scan_dollar_paren_end
    from approval.detection.patterns import _read_shell_word

    fds: dict[int, str | None] = {}  # fd -> the procsub body it holds, None for anything else
    while redirect := _REDIRECT_RE.match(text, end):
        fd, operator = redirect.groups()
        pos = redirect.end()
        if text.startswith(("<(", ">("), pos):
            if (close := _scan_dollar_paren_end(text, pos)) is None:
                return None
            target, end, procsub = text[pos:close], close, text[pos + 2:close - 1]
        else:
            start, end, target = _read_shell_word(text, pos)
            if start == end:
                return None
            procsub = None
        numbers = (1, 2) if operator[0] == "&" else (int(fd) if fd else 0 if operator[0] == "<" else 1,)
        if operator in ("<&", ">&") and target.rstrip("-").isdigit():
            source = fds.get(int(target.rstrip("-")))
        elif operator == "<" and procsub is not None:
            source = procsub
        elif operator == "<" and (path := _FD_PATH_RE.fullmatch(target)):
            source = fds.get(int(path.group(1) or 0))
        else:
            source = None
        for number in numbers:
            fds[number] = source
    return fds.get(0)


def _head_runs_stdin(group: str, body: str) -> bool:
    """Whether a pipeline head of *group* (its opener to its closer) runs ``< <(BODY)`` as code. A head shlex
    cannot split counts as one (fail closed)."""
    from approval.detection.patterns import detect_remote_exec_command

    spans = _pipeline_spans(group)
    heads = [span for index, span in enumerate(spans)
             if span is not None and (index == 0 or spans[index - 1] is None)]
    for span in heads[:_MAX_HEADS]:
        _, argv = _payload_head(group[span[0]:span[1]])
        if argv is None:
            return True
        if argv and argv[0] not in ("}", ")") and detect_remote_exec_command(
                shlex.join(argv) + " < <(" + body + ")")[0]:
            return True
    return len(heads) > _MAX_HEADS
