"""Two refusals for file-tool calls a cron run has no use for.

A cron session's working directory is the gateway's, in practice the user's
home directory. A ``search_files`` call that names no ``path`` therefore walks
the whole home directory and stops at the search time limit with nothing a job
can use. And a ``read_file`` of a cron run document from its top returns the
job's whole prompt section, tens of kilobytes, before the result.

Both rules stood in the jobs' prompts and were ignored, so they are enforced
here: the refusal is immediate, marked as a guardrail refusal (nothing failed),
and names the call to make instead. Outside a cron session nothing changes, and
a task on a container, remote or hosted backend is left alone: its paths name
another filesystem than the one these checks read.
"""

from __future__ import annotations

import re
from pathlib import Path

from tools.results import GUARDRAIL_REFUSAL_KEY

# The frames cron.scheduler.run_job stamps around a finished run's prompt and response
# (cron/scheduler_prompt.py). Restated, not imported: that module loads the scheduler.
# tests/tools/test_cron_file_guards.py builds its documents with the writer's own code.
_PROMPT_HEADING = "## Prompt\n\n"
_PROMPT_SEPARATOR = "\n\n"
_PROMPT_FRAME_RE = re.compile(r"(?m)^\*\*Prompt Characters:\*\* (\d+)\n" + re.escape(_PROMPT_HEADING))
_RESPONSE_FRAME_RE = re.compile(r"(?m)^\*\*Response Characters:\*\* (\d+)\n## Response\n\n")
_RESPONSE_TERMINATOR = "\n"
# How far before its stamped position a response frame is still looked for (frame_before_stamp),
# and the longest stamp taken for a length: twelve digits is a thousand gigabytes of response.
_STAMP_SLACK = 1024
_STAMP_DIGITS = 12


def _in_cron_session() -> bool:
    from gateway.session_context import get_session_env
    from utils import is_truthy_value
    return is_truthy_value(get_session_env("HERMES_CRON_SESSION", ""))


def _on_this_host(task_id: str) -> bool:
    from terminal_backends.hosted_scope import hosted_scope
    from terminal_backends.workspace_paths import _terminal_env_type_for_task
    return hosted_scope() is None and _terminal_env_type_for_task(task_id).strip() == "local"


def _refusal(message: str) -> str:
    from tools.registry import tool_error
    return tool_error(message, **{GUARDRAIL_REFUSAL_KEY: True})


def frame_before_stamp(document: str, floor: int, stamped: int, frame_re: re.Pattern) -> re.Match | None:
    """The response frame of a run document whose stored prompt is shorter than its stamp.

    Secret-shaped text in a stored document can be masked after the writer counted it, so the
    prompt ends before the stamp says and the response frame is not at ``stamped``. It is then
    looked for among the frames that start in the ``_STAMP_SLACK`` characters before
    ``stamped`` (never before ``floor``, the end of the prompt frame). A frame that starts
    inside the body an earlier one declares for itself is that frame's quotation and is
    skipped, so a frame quoted in the response never wins, however far the prompt shrank. Of
    the rest the last is taken: one quoted near the end of the prompt comes before the real
    one. ``frame_re`` captures the stamped length as group 1; a stamp too long to be a length
    the writer counted is quoted text and is skipped, which also keeps ``int`` from raising on
    it. The cron reader of these documents (cron/scheduler_prompt.py) calls this with its own
    pattern."""
    found, body_end = None, floor
    for frame in frame_re.finditer(document, max(floor, stamped - _STAMP_SLACK)):
        if frame.start() >= stamped:
            break
        if frame.start() >= body_end and len(frame.group(1)) <= _STAMP_DIGITS:
            found, body_end = frame, frame.end() + int(frame.group(1))
    return found


def prompt_section_lines(document: str) -> tuple[int, int] | None:
    """``(first, response)``: the 1-based line where a run document's prompt section starts
    and the line where its response section starts, or ``None`` when the document is not a
    finished run the writer framed.

    The response frame is where the prompt's stamp puts it, whatever became of the response
    after it. When the stored prompt is shorter than its stamp the frame is found just before
    that position (``frame_before_stamp``) and believed only if its own stamp runs exactly to
    the end of the document, as the cron reader requires too: a frame quoted in the prompt
    fails that. The prompt frame must own the document's first prompt heading. A script-mode
    run and a failed run (its prompt is written without frames) have no such pair and are not
    guarded.
    """
    prompt = _PROMPT_FRAME_RE.search(document)
    if prompt is None or document.find(_PROMPT_HEADING) != prompt.end() - len(_PROMPT_HEADING):
        return None
    stamped = prompt.end() + int(prompt.group(1)) + len(_PROMPT_SEPARATOR)
    response = _RESPONSE_FRAME_RE.match(document, stamped)
    if response is None:
        response = frame_before_stamp(document, prompt.end(), stamped, _RESPONSE_FRAME_RE)
        if response is None or response.end() + int(response.group(1)) + len(_RESPONSE_TERMINATOR) != len(document):
            return None
    return document.count("\n", 0, prompt.start()) + 1, document.count("\n", 0, response.start()) + 1


def report_prompt_read_refusal(resolved_path: str, offset: int, limit: int, task_id: str = "default",
                               tail: int | None = None) -> str | None:
    """Refusal for a cron ``read_file`` whose lines include a run document's prompt section. For a tail
    read (``tail``: the last N lines) the window judged is the one the read returns, not ``[offset, N]``."""
    if not _in_cron_session() or not _on_this_host(task_id):
        return None
    from hermes_constants import get_hermes_home
    try:
        path = Path(resolved_path).resolve()
        if path.suffix != ".md" or (get_hermes_home() / "cron" / "output").resolve() not in path.parents:
            return None
        # newline="" keeps a bare carriage return from counting as a line: read_file counts "\n" only.
        with open(path, encoding="utf-8", errors="replace", newline="") as handle:
            document = handle.read()
            span = prompt_section_lines(document)
    except (OSError, RuntimeError, ValueError):
        return None
    if span is None:
        return None
    first, response = span
    if tail is not None:
        # read_file's count: a final line without its newline still counts.
        offset = max(1, document.count("\n") + (not document.endswith("\n")) - tail + 1)
    if offset >= response or offset + limit - 1 < first:
        return None
    return _refusal(
        f"BLOCKED: lines {first}-{response - 1} of this cron run document are the job's prompt, not its "
        f"result. Nothing was read. Call read_file again with offset={response} for the result, or with "
        f"limit={first - 1} for the header and the fact-store ledger.")


def home_search_refusal(resolved_root: str, task_id: str = "default") -> str | None:
    """Refusal for a cron ``search_files`` rooted at the home directory or above it."""
    if not _in_cron_session() or not _on_this_host(task_id):
        return None
    try:
        root, home = Path(resolved_root).resolve(), Path.home().resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if root != home and root not in home.parents:
        return None
    return _refusal(
        f"BLOCKED: this search would cover the whole home directory ({root}) and stop at the search time "
        "limit. Nothing was searched. Call search_files again with `path` set to the directory to search: "
        "the job's own scripts, logs or cron/output/<job_id> directory under the Hermes home, or the "
        "project the question is about.")
