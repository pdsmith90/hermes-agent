"""Two refusals for file-tool calls a cron run has no use for (tools/cron_file_guards.py).

Both rules stood in the jobs' prompts and were ignored. A research job sent 13
``search_files`` calls without a ``path``; each walked the whole home directory
(the scheduler's working directory) to the search time limit, about 13 of the
run's 30 minutes. A briefing job read every run document from its top on 3 of
11 mornings, which returns the job's whole prompt section before the result:
its context overflowed twice and the briefing misreported one of the reports.

The run documents here are assembled by the scheduler's own header writer and
frame constants, so a change to the writer's format fails these tests instead
of silently disarming the read guard.
"""

import json

import pytest

import tools.builtin.files.tool as ft
import terminal_backends.workspace_paths as ftp
from tools.results import is_guardrail_refusal
from cron import scheduler as sched
from cron.scheduler_prompt import (
    _PROMPT_FRAME, _PROMPT_HEADING, _RESPONSE_FRAME, _RESPONSE_HEADING, _RESPONSE_TERMINATOR)
from tools import cron_file_guards as guards
from tools import terminal_tool

JOB = {"schedule_display": "25 4 * * *"}
LEDGER = "## Fact-store ledger (system-generated)\ncreated 1, updated 0\n"
SECRET_LINE = "never print a line shaped like EXAMPLE_API_KEY=<value>"
PROMPT = ("You are a scheduled job.\n" + SECRET_LINE + "\n\n## Script Output\nfid=1\n\n"
          "Read each report with sed -n '/^## Response$/,$p'.\n## Response\n\nquoted, not the boundary\n"
          f"{_RESPONSE_FRAME}7\n{_RESPONSE_HEADING}also quoted")
RESPONSE = "# Research\n\nfid=5 answered.\nBacklog 2 -> 1"


def _framed_response(response):
    return f"{_RESPONSE_FRAME}{len(response)}\n{_RESPONSE_HEADING}{response}{_RESPONSE_TERMINATOR}"


def run_document(prompt=PROMPT, response=RESPONSE, ledger=LEDGER):
    """A finished agent run, assembled the way cron.scheduler.run_job writes it."""
    return sched._run_doc_header(JOB, "research", "abc123def456", prompt, ledger=ledger,
                                 prompt_stamp=f"{_PROMPT_FRAME}{len(prompt)}\n") + _framed_response(response)


def masked(document):
    """The stored form of a run whose prompt held secret-shaped text: masked after the stamp was counted."""
    assert SECRET_LINE in document
    return document.replace("EXAMPLE_API_KEY=<value>", "EXAMPLE_API_KEY=***")


def failed_run_document():
    return sched._run_doc_header(JOB, "research (FAILED)", "abc123def456", PROMPT, ledger=LEDGER) + "## Error\n\nboom\n"


SCRIPT_RUN = "# Cron Job: render\n\n**Job ID:** abc\n**Mode:** no_agent (script)\n\n---\n\nrendered 12 facts\n"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home directory holding a Hermes home with one job's output directory and one project."""
    hermes = tmp_path / ".hermes"
    (hermes / "cron" / "output" / "abc123def456").mkdir(parents=True)
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "notes.txt").write_text("needle in the project\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(terminal_tool, "_session_cwd", {})
    return tmp_path


@pytest.fixture
def report(home):
    path = home / ".hermes" / "cron" / "output" / "abc123def456" / "2026-01-02_04-55-31.md"
    path.write_text(run_document())
    return path


def _span(path):
    with open(path, newline="") as handle:
        return guards.prompt_section_lines(handle.read())


# ── where the prompt section is ──────────────────────────────────────────────


def cut_short(document):
    return document[:-5]


def wrong_response_stamp(document):
    return document.replace(f"{_RESPONSE_FRAME}{len(RESPONSE)}", f"{_RESPONSE_FRAME}{len(RESPONSE) + 2}")


STORED_FORMS = {
    "as-stamped": lambda d: d,
    "prompt-masked-after-the-stamp": masked,
    "response-cut-short": cut_short,
    "response-stamp-wrong": wrong_response_stamp,
}


@pytest.mark.parametrize("stored", STORED_FORMS.values(), ids=STORED_FORMS.keys())
def test_the_prompt_section_runs_from_its_frame_to_the_response_frame(stored):
    document = stored(run_document())
    first, response = guards.prompt_section_lines(document)
    lines = document.split("\n")
    assert lines[first - 1] == f"{_PROMPT_FRAME}{len(PROMPT)}" and lines[first] == _PROMPT_HEADING.strip()
    assert lines[response - 1].startswith(_RESPONSE_FRAME) and lines[response] == "## Response"
    assert "fid=5 answered." in "\n".join(lines[response:]) or stored is not STORED_FORMS["as-stamped"]
    # The prompt quotes the heading and a whole response frame; neither is the boundary.
    assert "also quoted" in "\n".join(lines[first - 1:response - 1])
    assert "\n".join(lines[:first - 1]).endswith(LEDGER)


@pytest.mark.parametrize("stored", [lambda d: d, masked, lambda d: d[:-9] + "\n"],
                         ids=["as-stamped", "prompt-masked", "cut-so-the-quoted-frame-ends-the-document"])
def test_a_frame_quoted_in_the_response_is_not_the_boundary(stored):
    response = RESPONSE + "\nThe writer stamps:\n" + _framed_response("x" * 8)
    document = stored(run_document(response=response))
    _first, start = guards.prompt_section_lines(document)
    assert document.split("\n")[start - 1] == f"{_RESPONSE_FRAME}{len(response)}"


LONG_TOKEN = "EXAMPLE_TOKEN=" + "a1B2" * 30
QUOTING_RESPONSE = "Outer response introduction\n" + _framed_response("QUOTED INNER ANSWER").rstrip("\n")
LOST_TAIL = "\nThis tail will be lost."


def far_shrunk(document):
    """A stored prompt 117 characters shorter than its stamp: more than a response frame's own length, so a
    frame quoted at the top of the response starts before the stamped position."""
    assert document.count(LONG_TOKEN) == 1
    return document.replace(LONG_TOKEN, "EXAMPLE_TOKEN=***")


def test_a_frame_quoted_in_the_response_loses_even_when_the_prompt_shrank_past_it():
    response = QUOTING_RESPONSE + LOST_TAIL
    document = far_shrunk(run_document(prompt=PROMPT + "\n" + LONG_TOKEN, response=response))
    _first, start = guards.prompt_section_lines(document)
    assert document.split("\n")[start - 1] == f"{_RESPONSE_FRAME}{len(response)}"
    # Cut so that the quoted frame ends the document: the real frame no longer runs to the end and the
    # quoted one must not stand in for it. Nothing is guarded then, and no result line is called prompt.
    assert guards.prompt_section_lines(document[:-len(LOST_TAIL + "\n")] + "\n") is None


def test_a_quoted_frame_with_an_absurd_stamp_is_skipped_not_converted():
    absurd = f"{_RESPONSE_FRAME}{'9' * 5000}\n{_RESPONSE_HEADING}quoted"
    prompt = PROMPT + "\nthe writer ends a run with:\n" + absurd
    # A stamp that puts the response inside the quoted frame's digits, as if the stored prompt had grown:
    # nothing is at the stamped position and the quoted frame starts just before it.
    short = prompt.index(absurd) + 100
    document = run_document(prompt=prompt).replace(f"{_PROMPT_FRAME}{len(prompt)}", f"{_PROMPT_FRAME}{short}")
    assert guards.prompt_section_lines(document) is None       # int() refuses a 5000-digit string


def test_a_frame_quoted_at_the_end_of_the_prompt_loses_to_the_real_one():
    prompt = PROMPT + "\nthe writer ends a run with:\n" + _framed_response("an example").rstrip("\n")
    document = masked(run_document(prompt=prompt))
    _first, start = guards.prompt_section_lines(document)
    assert document.split("\n")[start - 1] == f"{_RESPONSE_FRAME}{len(RESPONSE)}"


@pytest.mark.parametrize("document", [
    SCRIPT_RUN,
    failed_run_document(),
    "# Cron Job: old\n\n## Prompt\n\nunframed prompt\n\n## Response\n\nunframed answer\n",
    run_document(ledger=LEDGER + "\n" + _PROMPT_HEADING + "a heading the frame does not own\n"),
    run_document().replace(f"{_PROMPT_FRAME}{len(PROMPT)}", f"{_PROMPT_FRAME}{len(PROMPT) - 3}"),    # the prompt grew
    run_document().replace(f"{_PROMPT_FRAME}{len(PROMPT)}", f"{_PROMPT_FRAME}{len(PROMPT) + 5000}"),
    run_document().split(_RESPONSE_FRAME + str(len(RESPONSE)))[0],                              # no response frame
    cut_short(masked(run_document())),      # away from its stamped position a frame must run to the end
], ids=["script-run", "failed-run", "unframed", "foreign-first-heading", "stamp-too-small", "stamp-far-too-large",
        "no-response-frame", "prompt-masked-and-response-cut-short"])
def test_a_document_that_is_not_a_framed_finished_run_is_not_guarded(document):
    assert guards.prompt_section_lines(document) is None


# ── read_file on a run document ──────────────────────────────────────────────


@pytest.mark.parametrize("stored", [run_document, lambda: masked(run_document())], ids=["as-stamped", "masked"])
def test_a_cron_read_from_the_top_is_refused_and_names_the_offset_of_the_result(report, stored):
    report.write_text(stored())
    first, response = _span(report)
    out = ft.read_file_tool(str(report))
    assert is_guardrail_refusal(out)
    error = json.loads(out)["error"]
    assert error.startswith("BLOCKED: ")
    assert f"offset={response}" in error and f"limit={first - 1}" in error
    assert "quoted, not the boundary" not in out


def test_the_result_and_the_header_stay_readable(report):
    first, response = _span(report)
    result = json.loads(ft.read_file_tool(str(report), offset=response))
    assert "fid=5 answered." in result["content"] and "scheduled job" not in result["content"]
    header = json.loads(ft.read_file_tool(str(report), limit=first - 1))
    assert "# Cron Job: research" in header["content"] and "created 1, updated 0" in header["content"]
    assert "scheduled job" not in header["content"]


@pytest.mark.parametrize("window", [
    lambda first, response: {"offset": 1, "limit": first},              # the first prompt line
    lambda first, response: {"offset": response - 1, "limit": 500},     # the last one
    lambda first, response: {"offset": first + 1, "limit": 2},          # wholly inside
])
def test_any_window_that_touches_the_prompt_section_is_refused(report, window):
    first, response = _span(report)
    assert is_guardrail_refusal(ft.read_file_tool(str(report), **window(first, response)))


def _total_lines(path):
    """The line count read_file reports: a final line without its newline still counts."""
    with open(path, newline="") as handle:
        text = handle.read()
    return text.count("\n") + (not text.endswith("\n"))


def test_a_tail_read_is_judged_on_the_lines_it_returns(report):
    """A negative offset reads the last N lines: the refusal judges that window, not [1, N]."""
    first, response = _span(report)
    total = _total_lines(report)
    reaches_prompt = total - response + 2  # the smallest N whose last N lines hold a prompt line
    assert reaches_prompt < first  # the fixture has tails that [1, N] would wrongly pass
    for lines in range(reaches_prompt, total + 3):
        out = ft.read_file_tool(str(report), offset=-lines)
        assert is_guardrail_refusal(out), lines
        assert "scheduled job" not in out and "quoted, not the boundary" not in out


def test_a_tail_of_the_response_alone_stays_readable(report):
    _, response = _span(report)
    total = _total_lines(report)
    result = json.loads(ft.read_file_tool(str(report), offset=-(total - response + 1)))
    assert not is_guardrail_refusal(json.dumps(result)) and "Backlog 2 -> 1" in result["content"]


def test_a_tail_read_of_another_file_is_not_refused(home):
    notes = home / "project" / "notes.txt"
    notes.write_text("".join(f"line {n}\n" for n in range(1, 21)))
    result = json.loads(ft.read_file_tool(str(notes), offset=-3))
    assert "line 20" in result["content"] and "line 17" not in result["content"]


def test_a_carriage_return_in_the_header_does_not_shift_the_lines(report):
    report.write_text(run_document(ledger="## Fact-store ledger\nnote: a\rb\n"), newline="")
    first, response = _span(report)
    assert not is_guardrail_refusal(ft.read_file_tool(str(report), limit=first - 1))
    assert is_guardrail_refusal(ft.read_file_tool(str(report), limit=first))
    assert "fid=5 answered." in json.loads(ft.read_file_tool(str(report), offset=response))["content"]


def test_a_tilde_path_is_the_same_document(report):
    assert is_guardrail_refusal(ft.read_file_tool("~/.hermes/cron/output/abc123def456/" + report.name))


def test_outside_a_cron_session_the_whole_document_is_read(report, monkeypatch):
    monkeypatch.delenv("HERMES_CRON_SESSION")
    result = json.loads(ft.read_file_tool(str(report)))
    assert "scheduled job" in result["content"] and "fid=5 answered." in result["content"]


@pytest.mark.parametrize("where", ["project/report.md", ".hermes/research/report.md",
                                   ".hermes/cron/output/abc123def456/report.txt"])
def test_only_a_markdown_document_under_cron_output_is_guarded(home, where):
    path = home / where
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run_document())
    assert "scheduled job" in json.loads(ft.read_file_tool(str(path)))["content"]


@pytest.mark.parametrize("document", [SCRIPT_RUN, failed_run_document()], ids=["script-run", "failed-run"])
def test_a_run_document_without_frames_is_read_whole(report, document):
    report.write_text(document)
    assert "# Cron Job:" in json.loads(ft.read_file_tool(str(report)))["content"]


# ── search_files over the home directory ─────────────────────────────────────


@pytest.mark.parametrize("root", ["home", "parent", "tilde"])
def test_a_cron_search_rooted_at_or_above_home_is_refused_without_searching(home, root, monkeypatch):
    monkeypatch.setattr(ft, "_get_file_ops", lambda task_id: pytest.fail("the search ran"))
    path = {"home": str(home), "parent": str(home.parent), "tilde": "~"}[root]
    out = ft.search_tool("needle", path=path)
    assert is_guardrail_refusal(out) and json.loads(out)["error"].startswith("BLOCKED: ")
    assert "`path`" in json.loads(out)["error"]


@pytest.mark.parametrize("args", [{}, {"path": "."}, {"path": "./"}, {"path": None}, {"path": " "}])
def test_a_cron_search_without_a_path_is_refused_when_the_working_directory_is_home(home, args, monkeypatch):
    monkeypatch.setenv("TERMINAL_CWD", str(home))
    assert is_guardrail_refusal(ft._handle_search_files({"pattern": "needle", **args}))


def test_a_cron_search_without_a_path_is_not_refused_in_a_job_working_directory(home, monkeypatch):
    monkeypatch.setenv("TERMINAL_CWD", str(home / "project"))
    searched = []

    def reached(task_id):
        searched.append(task_id)
        raise RuntimeError("the search was reached, which is all this test needs")

    monkeypatch.setattr(ft, "_get_file_ops", reached)
    assert not is_guardrail_refusal(ft._handle_search_files({"pattern": "needle"}))
    assert searched


def test_a_cron_search_of_a_directory_under_home_runs(home):
    result = json.loads(ft.search_tool("needle", path=str(home / "project")))
    assert result.get("total_count") == 1, result


def test_a_search_of_home_outside_a_cron_session_is_not_refused(home, monkeypatch):
    monkeypatch.delenv("HERMES_CRON_SESSION")
    assert not is_guardrail_refusal(ft.search_tool("needle", path=str(home)))


# ── a task whose paths are not this host's ───────────────────────────────────


@pytest.mark.parametrize("backend", ["docker", "ssh", "modal"])
def test_a_task_on_another_filesystem_is_left_alone(report, home, backend, monkeypatch):
    monkeypatch.setattr(ftp, "_terminal_env_type_for_task", lambda task_id="default": backend)
    assert guards.home_search_refusal("/", "task") is None
    assert guards.home_search_refusal(str(home), "task") is None
    assert guards.report_prompt_read_refusal(str(report), 1, 2000, "task") is None


def test_a_hosted_task_is_left_alone(report, home, monkeypatch):
    from terminal_backends import hosted_scope as sandbox_scope
    monkeypatch.setattr(sandbox_scope, "hosted_scope", lambda: object())
    assert guards.home_search_refusal(str(home), "task") is None
    assert guards.report_prompt_read_refusal(str(report), 1, 2000, "task") is None


def test_a_backend_name_with_stray_whitespace_is_still_local(report, home, monkeypatch):
    monkeypatch.setattr(ftp, "_terminal_env_type_for_task", lambda task_id="default": "local ")
    assert is_guardrail_refusal(guards.home_search_refusal(str(home), "task"))


def test_the_same_calls_on_the_local_backend_are_refused(report, home):
    assert is_guardrail_refusal(guards.home_search_refusal("/", "task"))
    assert is_guardrail_refusal(guards.report_prompt_read_refusal(str(report), 1, 2000, "task"))
