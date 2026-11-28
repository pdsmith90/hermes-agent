"""Two refusals for file-tool calls a cron run has no use for (tools/cron_file_guards.py).

Both rules stood in the jobs' prompts and were ignored. A research job sent 13
``search_files`` calls without a ``path``; each walked the whole home directory
(the scheduler's working directory) to the search time limit, about 13 of the
run's 30 minutes. A briefing job read every run document from its top on 3 of
11 mornings, which returns the job's whole prompt section before the result:
its context overflowed twice and the briefing misreported one of the reports.

The run documents here are built from the scheduler's own frame constants, so
a change to the writer's format fails these tests instead of silently
disarming the read guard.
"""

import json

import pytest

import tools.file_tools as ft
from agent.tool_result_classification import is_guardrail_refusal
from cron.scheduler_prompt import (
    _PROMPT_FRAME, _PROMPT_HEADING, _PROMPT_SEPARATOR, _RESPONSE_FRAME, _RESPONSE_HEADING,
    _RESPONSE_TERMINATOR, _job_doc_header)
from tools import cron_file_guards as guards

PROMPT = ("You are a scheduled job.\n\n## Script Output\nfid=1\n\n"
          "Read each report with sed -n '/^## Response$/,$p'.\n## Response\n\nquoted, not the boundary\n"
          f"{_RESPONSE_FRAME}7\n{_RESPONSE_HEADING}also quoted")
RESPONSE = "# Research\n\nfid=5 answered.\nBacklog 2 -> 1"


def run_document(prompt=PROMPT, response=RESPONSE):
    """A finished agent run, assembled the way cron.scheduler.run_job writes it."""
    header = _job_doc_header("research", "abc123def456", "2026-01-02 04:25:30", "agent") + "\n"
    return (header + f"{_PROMPT_FRAME}{len(prompt)}\n{_PROMPT_HEADING}{prompt}{_PROMPT_SEPARATOR}"
            + f"{_RESPONSE_FRAME}{len(response)}\n{_RESPONSE_HEADING}{response}{_RESPONSE_TERMINATOR}")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home directory holding a Hermes home with one run document and one project."""
    hermes = tmp_path / ".hermes"
    (hermes / "cron" / "output" / "abc123def456").mkdir(parents=True)
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "notes.txt").write_text("needle in the project\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    return tmp_path


@pytest.fixture
def report(home):
    path = home / ".hermes" / "cron" / "output" / "abc123def456" / "2026-01-02_04-55-31.md"
    path.write_text(run_document())
    return path


def _lines(text):
    return text.split("\n")


# ── where the prompt section is ──────────────────────────────────────────────


def test_the_prompt_section_is_found_by_its_length_frame_not_by_quoted_headings():
    doc = run_document()
    first, response = guards.prompt_section_lines(doc)
    lines = _lines(doc)
    assert lines[first - 1] == f"{_PROMPT_FRAME}{len(PROMPT)}"
    assert lines[response - 1] == f"{_RESPONSE_FRAME}{len(RESPONSE)}"
    # The prompt quotes both the heading and a whole response frame; neither is the boundary.
    assert "\n".join(lines[response - 1:]).endswith(RESPONSE + _RESPONSE_TERMINATOR)
    assert "also quoted" in "\n".join(lines[first - 1:response - 1])


@pytest.mark.parametrize("doc", [
    _job_doc_header("render", "abc", "2026-01-02 05:29:00", "no_agent (script)") + "\n---\n\nrendered 12 facts\n",
    "# Cron Job: old\n\n## Prompt\n\nunframed prompt\n\n## Response\n\nunframed answer\n",
    run_document().replace(f"{_PROMPT_FRAME}{len(PROMPT)}", f"{_PROMPT_FRAME}{len(PROMPT) + 3}"),
    run_document().split(_RESPONSE_FRAME)[0][:-40],
])
def test_a_document_without_a_well_formed_frame_has_no_prompt_section_to_guard(doc):
    assert guards.prompt_section_lines(doc) is None


# ── read_file on a run document ──────────────────────────────────────────────


def test_a_cron_read_from_the_top_is_refused_and_names_the_offset_of_the_result(report):
    first, response = guards.prompt_section_lines(report.read_text())
    out = ft.read_file_tool(str(report))
    assert is_guardrail_refusal(out)
    error = json.loads(out)["error"]
    assert error.startswith("BLOCKED: ")
    assert f"offset={response}" in error and f"limit={first - 1}" in error
    assert "quoted, not the boundary" not in out


def test_the_result_and_the_header_stay_readable(report):
    first, response = guards.prompt_section_lines(report.read_text())
    result = json.loads(ft.read_file_tool(str(report), offset=response))
    assert "fid=5 answered." in result["content"] and "scheduled job" not in result["content"]
    header = json.loads(ft.read_file_tool(str(report), limit=first - 1))
    assert "# Cron Job: research" in header["content"] and "scheduled job" not in header["content"]


@pytest.mark.parametrize("window", [
    lambda first, response: {"offset": 1, "limit": first},              # the first prompt line
    lambda first, response: {"offset": response - 1, "limit": 500},     # the last one
    lambda first, response: {"offset": first + 1, "limit": 2},          # wholly inside
])
def test_any_window_that_touches_the_prompt_section_is_refused(report, window):
    first, response = guards.prompt_section_lines(report.read_text())
    assert is_guardrail_refusal(ft.read_file_tool(str(report), **window(first, response)))


def test_a_tilde_path_is_the_same_document(report, home):
    assert is_guardrail_refusal(ft.read_file_tool("~/.hermes/cron/output/abc123def456/" + report.name))


def test_outside_a_cron_session_the_whole_document_is_read(report, monkeypatch):
    monkeypatch.delenv("HERMES_CRON_SESSION")
    result = json.loads(ft.read_file_tool(str(report)))
    assert "scheduled job" in result["content"] and "fid=5 answered." in result["content"]


def test_a_cron_run_reads_other_files_whole(home):
    notes = home / "project" / "report.md"
    notes.write_text(run_document())      # same text, but not a run document: it is outside cron/output
    assert "scheduled job" in json.loads(ft.read_file_tool(str(notes)))["content"]
    script_lane = home / ".hermes" / "cron" / "output" / "abc123def456" / "2026-01-02_05-29-00.md"
    script_lane.write_text(_job_doc_header("render", "abc", "2026-01-02 05:29:00", "no_agent (script)") + "\nok\n")
    assert "no_agent" in json.loads(ft.read_file_tool(str(script_lane)))["content"]


# ── search_files over the home directory ─────────────────────────────────────


@pytest.mark.parametrize("root", ["home", "parent", "tilde"])
def test_a_cron_search_rooted_at_or_above_home_is_refused_without_searching(home, root, monkeypatch):
    searched = []
    monkeypatch.setattr(ft, "_get_file_ops", lambda task_id: searched.append(task_id) or pytest.fail("searched"))
    path = {"home": str(home), "parent": str(home.parent), "tilde": "~"}[root]
    out = ft.search_tool("needle", path=path)
    assert is_guardrail_refusal(out) and json.loads(out)["error"].startswith("BLOCKED: ")
    assert "`path`" in json.loads(out)["error"] and not searched


def test_a_cron_search_without_a_path_is_refused_when_the_working_directory_is_home(home, monkeypatch):
    monkeypatch.setattr(ft, "_resolve_path_for_task", lambda path, task_id: home / path)
    for path in (".", "./"):
        assert is_guardrail_refusal(ft._handle_search_files({"pattern": "needle", "path": path}))
    assert is_guardrail_refusal(ft._handle_search_files({"pattern": "needle"}))
    assert is_guardrail_refusal(ft._handle_search_files({"pattern": "needle", "path": None}))


def test_a_cron_search_of_a_directory_under_home_runs(home):
    result = json.loads(ft.search_tool("needle", path=str(home / "project")))
    assert result.get("total_count") == 1, result


def test_a_search_of_home_outside_a_cron_session_is_not_refused(home, monkeypatch):
    monkeypatch.delenv("HERMES_CRON_SESSION")
    assert not is_guardrail_refusal(ft.search_tool("needle", path=str(home)))
