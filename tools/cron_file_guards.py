"""Two refusals for file-tool calls a cron run has no use for.

A cron session's working directory is the gateway's, in practice the user's
home directory. A ``search_files`` call that names no ``path`` therefore walks
the whole home directory and stops at the search time limit with nothing a job
can use. And a ``read_file`` of a cron run document from its top returns the
job's whole prompt section, tens of kilobytes, before the result.

Both rules stood in the jobs' prompts and were ignored, so they are enforced
here: the refusal is immediate, marked as a guardrail refusal (nothing failed),
and names the call to make instead. Outside a cron session nothing changes.
"""

from __future__ import annotations

import re
from pathlib import Path

from agent.tool_result_classification import GUARDRAIL_REFUSAL_KEY

# The length frames cron.scheduler.run_job stamps around a run's prompt and response
# (cron/scheduler_prompt.py). Restated, not imported: that module loads the scheduler.
# tests/tools/test_cron_file_guards.py builds its documents from the writer's constants.
_PROMPT_FRAME_RE = re.compile(r"(?m)^\*\*Prompt Characters:\*\* (\d+)\n## Prompt\n\n")
_RESPONSE_FRAME_RE = re.compile(r"\*\*Response Characters:\*\* \d+\n## Response\n\n")
_PROMPT_SEPARATOR = "\n\n"


def _in_cron_session() -> bool:
    from gateway.session_context import get_session_env
    from utils import is_truthy_value
    return is_truthy_value(get_session_env("HERMES_CRON_SESSION", ""))


def _refusal(message: str) -> str:
    from tools.registry import tool_error
    return tool_error(message, **{GUARDRAIL_REFUSAL_KEY: True})


def prompt_section_lines(document: str) -> tuple[int, int] | None:
    """``(first, response)``: the 1-based line where a run document's prompt section starts
    and the line where its response section starts. ``None`` unless both length frames are
    where the writer puts them, so a script-mode run, an unframed archive or a truncated
    write is never guarded, and a heading quoted inside the prompt is never a boundary."""
    prompt = _PROMPT_FRAME_RE.search(document)
    if prompt is None:
        return None
    response = _RESPONSE_FRAME_RE.match(document, prompt.end() + int(prompt.group(1)) + len(_PROMPT_SEPARATOR))
    if response is None:
        return None
    return document.count("\n", 0, prompt.start()) + 1, document.count("\n", 0, response.start()) + 1


def report_prompt_read_refusal(resolved_path: str, offset: int, limit: int) -> str | None:
    """Refusal for a cron ``read_file`` whose lines include a run document's prompt section."""
    if not _in_cron_session():
        return None
    from hermes_constants import get_hermes_home
    try:
        path = Path(resolved_path).resolve()
        if path.suffix != ".md" or (get_hermes_home() / "cron" / "output").resolve() not in path.parents:
            return None
        span = prompt_section_lines(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, RuntimeError, ValueError):
        return None
    if span is None:
        return None
    first, response = span
    if offset >= response or offset + limit - 1 < first:
        return None
    return _refusal(
        f"BLOCKED: lines {first}-{response - 1} of this cron run document are the job's prompt, not its "
        f"result. Nothing was read. Call read_file again with offset={response} for the result, or with "
        f"limit={first - 1} for the header and the fact-store ledger.")


def home_search_refusal(resolved_root: str) -> str | None:
    """Refusal for a cron ``search_files`` rooted at the home directory or above it."""
    if not _in_cron_session():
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
