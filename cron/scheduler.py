# health: allow FILE_LINES -- security fix for #82010: distinguish an explicitly-empty toolset allowlist (fail closed, nothing allowed) from an absent one (no restriction); the added lines are minimal fail-closed branches at this existing chokepoint. Also #141468: match the `mcp-<server>` toolset spelling so a narrow job's MCP allowlist is not widened into every enabled server — a minimal branch at the same chokepoint.
"""Cron job scheduler: tick() runs due jobs (gateway calls it every 60s from a background thread).
A file lock (~/.hermes/cron/.tick.lock) keeps overlapping processes to one tick at a time.
"""

import atexit
import concurrent.futures
import contextlib
import contextvars
import errno
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone, UTC

# fcntl is Unix-only; Windows uses msvcrt
try:
    import fcntl
except ImportError:
    fcntl = None
    try:
        import msvcrt
    except ImportError:
        msvcrt = None
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

# Must precede repo-level imports: standalone invocations (e.g. module reload after
# `hermes update`) otherwise fail with ModuleNotFoundError for hermes_time et al.
_checkout_root = Path(__file__).resolve().parent.parent
# Append, never prepend: the checkout must not shadow same-named installed packages.
if str(_checkout_root) not in sys.path:
    sys.path.append(str(_checkout_root))

from cron.worker_bootstrap import WORKER_MARKER, finish_worker_boot
from hermes_constants import get_hermes_home, hermes_home_key
from hermes_cli.observability.shared_metrics_gateway import note_cron_execution, note_cron_skipped
from cron.env_settings import cron_env_setting
from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_cli.config import (
    load_config, load_config_readonly)
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.fallback_config import get_fallback_chain, scoped_fallback_chain
from hermes_time import now as _hermes_now, safe_strftime
from agent.interrupt_compat import request_hard_interrupt
from agent.delegation_context import (
    enter_non_dispatcher_owned_context, exit_non_dispatcher_owned_context)
from agent.memory_provider import ctx_bound
from agent.session_activity import AwakeIdleMeter
from agent.turn_failure_copy import is_max_iteration_handoff
from hermes_cli._startup_fast import project_root_str

logger = logging.getLogger(__name__)


def _set_cron_session_title(sessions, session_id, base_title):
    """Persist a non-blank, unique title for a finished cron session through ``sessions`` (the session
    repository); returns it (None if unset). Runs BEFORE end()/close() so no write races the close.
    Duplicate title (``ValueError``) -> next_title_in_lineage(); if unavailable, raise rather than end up
    untitled.

    Centralizes the title write so the cron finally block can guarantee a non-blank, unique title is
    persisted before end()/close() tear the store down (issues #50535, #50536, #50537):
    - #50535: never leaves the session blank. base_title already carries a cron-id fallback for nameless
    jobs; this also guards a failed write. Recover by appending a #N suffix via next_title_in_lineage()
    when supported, instead of swallowing the error and ending up untitled. - #50536: this runs synchronously in the cron
    finally block ahead of the session close, so no in-flight title write can race the close.
    """
    if not sessions or not session_id:
        return None
    title = (base_title or "").strip()
    if not title:
        return None
    try:
        sessions.set_title(session_id, title)
        return title
    except ValueError:
        # Unique-title collision: fall back to the next lineage title (base #2, #3, ...).
        next_title_fn = getattr(sessions, "next_title_in_lineage", None)
        if next_title_fn is None:
            raise
        deduped = next_title_fn(title)
        if not deduped or deduped == title:
            raise
        sessions.set_title(session_id, deduped)
        return deduped


def _job_route_pinned(job: dict) -> bool:
    """True when the job carries its own provider, model or endpoint. Unpinned jobs store none of
    these (they follow the main model at fire time), so any value is an explicit operator pin."""
    return any(isinstance(job.get(k), str) and job[k].strip() for k in ("provider", "model", "base_url"))


def _job_fallback_chain(job: dict, cfg: Any) -> Optional[list]:
    """The fallback chain this job may walk, at credential resolution AND mid-run (#100437).

    A pinned job never borrows the global ``fallback_providers`` chain, the same rule a pinned
    ``delegate_task`` child follows (``scoped_fallback_chain``): a chain entry is a different
    provider and usually a different model, which is exactly what the pin ruled out. Same-provider
    credential-pool rotation is not the chain and still applies. Unpinned jobs inherit the chain.
    """
    return scoped_fallback_chain(
        get_fallback_chain(cfg), None, pinned=_job_route_pinned(job), owner="cron job")


def _fallback_chain_phrase(job: Optional[dict] = None) -> str:
    """Backup-provider clause for a provider-failure notice: "pinned, no fallback" vs "the backups
    failed too" vs "none configured" (most installs). Fails open to "the backups failed too" if
    config can't be read — never crash delivery.
    """
    if job is not None and _job_route_pinned(job):
        return (
            "This job is pinned to its own provider/model, so it does not fall back to "
            f"`fallback_providers`; `hermes cron edit {job.get('id')} --unpin` lets it follow the "
            "main model and its fallback chain."
        )
    try:
        cfg = load_config() or {}
        chain = get_fallback_chain(cfg)
    except Exception:
        return "No backup provider succeeded either."
    if chain:
        return "No backup provider succeeded either."
    return (
        "No backup provider is configured — add one with `hermes fallback add`, "
        "or set a cron-wide default via `cron.model` + `cron.model_provider` in config.yaml."
    )


def _failure_streak_nudge(job: dict) -> str:
    """Review nudge when a recurring job keeps failing, else "". The failure message is delivered
    BEFORE mark_job_run records this run, hence stored ``failure_streak`` + 1. Threshold:
    ``cron.failure_nudge_threshold`` (default 3, 0 disables)."""
    schedule_kind = (job.get("schedule") or {}).get("kind")
    if schedule_kind not in {"cron", "interval"}:
        return ""
    try:
        cfg = load_config() or {}
        threshold = int(
            ((cfg.get("cron") or {}) if isinstance(cfg, dict) else {}).get(
                "failure_nudge_threshold", 3
            )
        )
    except Exception:
        threshold = 3
    if threshold <= 0:
        return ""
    streak = int(job.get("failure_streak") or 0) + 1  # +1 = this run
    if streak < threshold:
        return ""
    job_ref = job.get("name") or job.get("id") or "this job"
    return (
        f"\nThis job has failed {streak} runs in a row — worth a review. "
        f"Fix its prompt/config, or pause it with `hermes cron pause {job_ref}` "
        "(resume/remove also available) to stop the noise."
    )


def _detect_gateway_code_skew() -> tuple[str, str] | None:
    """Boot-vs-disk revision skew for THIS process, or None. Test seam over
    ``gateway.code_skew.detect_code_skew``; a broken import must never take delivery down."""
    try:
        from gateway.code_skew import detect_code_skew

        return detect_code_skew()
    except Exception:
        return None


def _current_gateway_code_sha() -> str | None:
    """Full revision currently on disk; kept separate from display-shortened skew labels."""
    try:
        from gateway.code_skew import current_code_sha

        return current_code_sha()
    except Exception:
        return None


class CronTickYielded(RuntimeError):
    """A stale-code ticker yielded this tick to a fresh gateway.

    Raised by ``tick()`` BEFORE the tick lock when boot fingerprint ≠ disk, this process does NOT
    own the runtime lock and its live holder reports the disk revision — the stale process must
    stay out of the dispatch race (contention would starve the fresh ticker). Skew ``None`` never
    yields (fail open). Raised, not returned, so ``record_ticker_error`` sees it and ``hermes cron
    status`` isn't green.
    """

    def __init__(self, boot_rev: str, disk_rev: str) -> None:
        self.boot_rev = boot_rev
        self.disk_rev = disk_rev
        super().__init__(
            f"Cron tick yielded to a fresh gateway process (stale code: "
            f"booted on {boot_rev}, disk is at {disk_rev})"
        )


_STALE_YIELD_RE = re.compile(r"stale code: booted on (\S+), disk is at (\S+)\)")


def stale_code_yield_labels(recorded_error: str | None) -> tuple[str, str] | None:
    """``(boot_rev, disk_rev)`` when a persisted ``ticker_last_error`` is a ``CronTickYielded``.

    ``hermes cron status`` runs in another process and only sees the marker text; a yielding
    ticker still refreshes its heartbeat, so this is the one signal that separates "stale code,
    firing nothing" from a healthy loop (#117275).
    """
    if not recorded_error or not recorded_error.startswith(CronTickYielded.__name__):
        return None
    match = _STALE_YIELD_RE.search(recorded_error)
    return (match.group(1), match.group(2)) if match else None


def _should_yield_tick_to_fresh_gateway() -> tuple[str, str] | None:
    """``(boot_rev, disk_rev)`` when THIS profile's tick must yield to a fresher gateway, else None.

    Yields only when ALL hold: code skew, this process is not the cron owner for the profile being
    ticked, and another live host gateway whose served set covers that profile reports a fresh
    heartbeat on the disk revision. Every probe failure returns None — yielding is a certainty
    claim, never a guess.

    The question is asked PER PROFILE. One process multiplexes every profile, so "do I own the
    runtime lock" (process-global, stamped at boot for the launch home) cannot answer it: a
    stale multiplexer that holds the lock must still keep ticking the profiles nobody else ticks,
    and must still yield the ones a fresher gateway serves.

    ``gateway_state.json`` is per-HOME and last-writer-wins, not per-process: during a
    ``--replace`` takeover both the stale and the fresh gateway stamp it, so which one this
    predicate reads is write-order dependent. The pid equality in ``live_gateway_ticking`` is what
    binds the record to the current lock holder; the takeover window itself fails open (no yield).
    """
    skew = _detect_gateway_code_skew()
    if skew is None:
        return None
    disk_sha = _current_gateway_code_sha()
    if disk_sha is None:
        return None
    try:
        from cron.scheduler_ownership import live_gateway_ticking, owns_cron_tick_for

        home = _get_hermes_home()
        if owns_cron_tick_for(home):
            return None
        holder_status = live_gateway_ticking(home)
        if holder_status is None or holder_status.get("code_sha") != disk_sha:
            return None
    except Exception:
        return None
    return skew


def _summarize_cron_failure_for_delivery(job: dict, error: str | None) -> str:
    """One-line failure notice for chat delivery (full details stay in the run output).

    Deterministic scheduler/script shapes are matched first (their text can contain "timed out"
    and would otherwise be blamed on the model service); everything else goes through the shared
    ``classify_api_error`` verdict and the copy table in ``scheduler_failure_copy``."""
    from cron.scheduler_failure_copy import (
        classify_cron_failure_reason, generic_failure_notice, inactivity_notice,
        provider_failure_notice, script_timeout_notice)

    job_name = job.get("name") or job.get("id") or "cron job"
    job_id = job.get("id") or job_name
    text = (error or "unknown error").strip()
    lower = text.lower()

    # Script runner contract ("Script timed out after {n}s: {path}") — also for agent jobs with a
    # context script. Must precede provider classification so it never claims a model failure.
    # See #78503, #82460.
    if lower.startswith("script timed out"):
        return script_timeout_notice(job_name, job_id)

    # Scheduler inactivity watchdog ("idle for {n}s (limit {m}s)"): the job's OWN tool call went
    # quiet, no model service involved. Its text may still contain "timed out", so it must be
    # recognised before the classifier (field-reported: a stuck `terminal` call was blamed on the
    # provider and the operator debugged the wrong system).
    if re.search(r"idle for \d+s\s*\(limit \d+s\)", lower):
        return inactivity_notice(job_name, job_id)

    # no_agent jobs never reach a model, so provider errors are structurally impossible for them:
    # gate on job MODE before classifying, or a script's own wording ("429", "timed out") would
    # blame the wrong subsystem.
    if not job.get("no_agent"):
        notice = provider_failure_notice(
            job_name, job_id, classify_cron_failure_reason(text),
            backup_provider_phrase=_fallback_chain_phrase(job), provider=job.get("provider"))
        if notice is not None:
            return notice

    # Strip exception wrappers; bound input first so a multi-KB blob can't slow the regexes.
    cleaned = re.sub(r"^(RuntimeError|Exception|ValueError|HTTPStatusError):\s*", "", text[:2000])
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".")
    if len(cleaned) > 180:
        cleaned = cleaned[:177].rstrip() + "..."
    message = generic_failure_notice(job_name, job_id, cleaned)

    # Import-class failures (#95294 part 3): a long-lived gateway whose checkout was updated
    # underneath it (interrupted `hermes update`, manual git pull) serves MIXED modules and every
    # agent cron job dies with `cannot import name X`. The error reads like a code bug, so APPEND
    # cause + fix — never replace the raw error, which carries the failing symbol. Fail-safe: skew
    # is None on non-git/no-fingerprint; no_agent jobs excluded (a fresh subprocess resolves
    # imports against disk, so its ImportError is the script's own problem).
    if not job.get("no_agent") and re.search(
        r"cannot import name|modulenotfounderror|importerror", lower
    ):
        try:
            skew = _detect_gateway_code_skew()
        except Exception:
            skew = None  # delivery must never die on a diagnostics probe
        if skew is not None:
            boot_rev, disk_rev = skew
            message += (
                f" Likely cause: the gateway is running stale code (booted "
                f"on {boot_rev}, disk is at {disk_rev}) — run "
                "`hermes gateway restart` to fix it."
            )

    return message


DEFAULT_FAILURE_REPEAT_ALERT_HOURS = 6.0


def _failure_repeat_alert_hours() -> float:
    """``cron.failure_repeat_alert_hours``: how long an ``alerted`` incident stays silent before one
    reminder ping. ``0`` (or negative) re-alerts on every failing run (the pre-gate behaviour)."""
    from cron.jobs import _cron_config_number

    return _cron_config_number("failure_repeat_alert_hours", DEFAULT_FAILURE_REPEAT_ALERT_HOURS, float)


def _repeat_alert_withheld(incident: dict) -> bool:
    """An ``alerted`` incident withholds the per-run ping until the reminder cooldown has elapsed
    since its last ping. A missing/unparseable ``alerted_at`` (ledger written before the column
    existed) delivers rather than swallowing an alert."""
    hours = _failure_repeat_alert_hours()
    if hours <= 0:
        return False
    alerted_at = incident.get("alerted_at")
    if not alerted_at:
        return False
    try:
        from cron.jobs import _elapsed_seconds, _ensure_aware

        last = _ensure_aware(datetime.fromisoformat(str(alerted_at)))
    except (TypeError, ValueError):
        return False
    return _elapsed_seconds(_hermes_now(), last) < hours * 3600


def _upsert_incident_for_failure(
    job: dict, error: str, *, output_file: Optional[Any] = None
) -> tuple[bool, Optional[str]]:
    """Record a durable failure incident (grouped by job + error signature). Returns
    ``(withheld, incident_id)``; withheld=True when the signature's incident is already ``closed``
    (operator ack) or ``alerted`` inside the ``cron.failure_repeat_alert_hours`` cooldown (a ping
    already went out) -> suppress the per-run ping. Store errors log at debug; the caller delivers
    as if none existed."""
    try:
        from cron.incidents import get_incident, upsert_incident

        incident_id, _is_new = upsert_incident(
            job["id"], str(error or ""), job_name=job.get("name"), output_file=output_file)
        incident = get_incident(incident_id)
        state = incident.get("state") if incident else None
        withheld = state == "closed" or (state == "alerted" and _repeat_alert_withheld(incident))
        return withheld, incident_id
    except Exception as exc:
        logger.debug(
            "Incident store unavailable for job %s (delivery unaffected): %s",
            job["id"], exc)
        return False, None


def _resolve_incidents_for_recovered_job(job: dict) -> None:
    """Best-effort: a successful run marks the job's open incidents ``resolved`` (never touches an
    operator ``closed`` ack). Store errors log at debug; delivery is unaffected."""
    try:
        from cron.incidents import close_incidents_for_recovered_job

        close_incidents_for_recovered_job(job["id"])
    except Exception as exc:
        logger.debug("Incident store unavailable for job %s (delivery unaffected): %s", job["id"], exc)


def _mark_incident_alerted(incident_id: Optional[str]) -> None:
    """Best-effort: mark incident ``alerted`` (no-op for closed; never resurrects an acked one)."""
    if not incident_id:
        return
    try:
        from cron.incidents import set_incident_state

        set_incident_state(incident_id, "alerted")
    except Exception as exc:
        logger.debug("Failed marking incident %s alerted: %s", incident_id, exc)


class CronPromptInjectionBlocked(Exception):
    """Raised by _build_job_prompt when the assembled prompt (incl. runtime-loaded skill content,
    unseen by create-time scanning) trips the injection scanner; run_job turns it into a clean
    "job blocked" delivery.

    Assembled-prompt scanning (including loaded skill content) plugs the gap from #3968: create-time
    scanning only covers the user-supplied prompt field; skill content loaded at runtime was never scanned,
    so a malicious skill could carry an injection payload that reached the non-interactive (auto-approve)
    cron agent.
    """


def _is_cron_prompt_injection_block(exc: Exception) -> bool:
    """Recognize a scanner block even if a gateway reload left two class objects alive.

    The prompt builder and scheduler are late-bound across module reloads. An old exception class
    with the same fully-qualified name can otherwise escape the pre-agent handler and bypass the
    normal saved-output/failure-notice path.
    """
    exc_type = type(exc)
    return isinstance(exc, CronPromptInjectionBlocked) or (
        exc_type.__name__ == CronPromptInjectionBlocked.__name__
        and exc_type.__module__ == CronPromptInjectionBlocked.__module__
    )


def _prompt_injection_block_sources(
    job: dict, *, extra_prompt: Optional[str], prerun_script, runtime_data_prompt: Optional[str],
) -> str:
    """Identify the scanned input section that independently matches, without returning its text."""
    from cron.prompt_scan import _scan_cron_skill_assembled
    from tools.cronjob_tools import _scan_cron_prompt

    matches = []
    user_prompt = str(job.get("prompt") or "")
    if extra_prompt:
        user_prompt = f"{user_prompt}\n\n## Run Context\n{extra_prompt}"
    if _scan_cron_prompt(user_prompt):
        matches.append("job prompt/per-run context")
    if prerun_script is not None and prerun_script[1]:
        if _scan_cron_skill_assembled(str(prerun_script[1]))[1]:
            matches.append("pre-run script output")
    if runtime_data_prompt and _scan_cron_skill_assembled(runtime_data_prompt)[1]:
        matches.append("monitor data")
    if matches:
        return ", ".join(matches)

    possible = ["job prompt"]
    if prerun_script is not None and prerun_script[1]:
        possible.append("pre-run script output")
    if runtime_data_prompt:
        possible.append("monitor data")
    if job.get("context_from"):
        possible.append("upstream job output")
    if job.get("skill") or job.get("skills"):
        possible.append("attached skill content")
    possible.append("job notepad if present")
    return "could not isolate within " + ", ".join(possible)


def _resolve_cron_disabled_toolsets(cfg: dict) -> list[str]:
    """Toolsets a cron-spawned agent must never receive: ``messaging``/``clarify`` always
    (interactive); ``cronjob`` by default (loop prevention, not a security boundary —
    ``cron.allow_agent_scheduling: true`` lifts only that); ``agent.disabled_toolsets`` layered on
    top so per-job ``enabled_toolsets`` cannot widen past config.yaml's denylist.

    See #25752.
    """
    # NOTE: "memory" is deliberately NOT here, reverting upstream 03dc4aad5 ("hide memory tool
    # from cron agents") on this fork. "memory" is not only the built-in tool's toolset:
    # memory_provider_tools_enabled treats it as an explicit disable of the EXTERNAL provider
    # tools too, and fact_store/fact_feedback are the only memory tools a cron job has. Adding it
    # here removed fact writing from every cron agent on 2026-08-09. The unbacked built-in
    # memory() is the lesser problem: the cron prompts tell the model it does not work in cron.
    cron_cfg = (cfg or {}).get("cron") or {}
    if cron_cfg.get("allow_agent_scheduling"):
        disabled = ["messaging", "clarify"]
    else:
        disabled = ["cronjob", "messaging", "clarify"]

    # code_execution: only when it cannot possibly succeed. Under approvals.cron_mode=deny (the
    # default) tools/approval.py refuses execute_code outright — no user is present to approve —
    # so offering it hands the model a tool guaranteed to fail (daily-review burned its whole
    # 80-call budget against that wall on 2026-08-09). Gated rather than unconditional: with
    # cron_mode=approve the tool genuinely works. The code_execution toolset contains ONLY
    # execute_code, so unlike a "memory" entry this cannot strip anything else.
    try:
        from tools.approval_context import _get_cron_approval_mode
        if _get_cron_approval_mode() == "deny":
            disabled.append("code_execution")
    except Exception:
        logger.debug("cron: could not resolve approval mode; leaving code_execution exposed", exc_info=True)

    agent_cfg = (cfg or {}).get("agent") or {}
    from agent.skill_utils import parse_config_string_list

    user_disabled = parse_config_string_list(agent_cfg.get("disabled_toolsets"))
    for name in user_disabled:
        name = str(name).strip()
        if name and name not in disabled:
            disabled.append(name)
    return disabled


def _merge_mcp_into_per_job_toolsets(per_job: list[str], cfg: dict) -> list[str]:
    """Layer enabled MCP servers onto a per-job ``enabled_toolsets`` allowlist (else a per-job list
    silently drops every MCP server). Mirrors ``_get_platform_tools``: ``no_mcp`` sentinel -> none
    (stripped); any MCP server already listed -> allowlist, add nothing; else union all enabled."""
    result = [t for t in per_job if t != "no_mcp"]
    if "no_mcp" in per_job:
        return result
    # lazy: avoid heavy hermes_cli import at module load; shares MCP-membership with gateway/CLI
    from hermes_cli.tools_config import enabled_mcp_server_names
    enabled_mcp = enabled_mcp_server_names(cfg)
    # A job names an MCP server by its TOOLSET name (``mcp-<server>``) or by the bare alias the
    # registry registers for it; compare against BOTH, or a job that named one server never matched
    # and the fallback below unioned EVERY enabled server into its allowlist (#141468).
    # A server that is CONFIGURED but disabled still counts as named: it is the user's selection, it
    # stays off, and it must not fall through to every enabled server either - the same rule the
    # interactive resolver follows (hermes_cli.tools_config._merge_mcp_servers).
    configured = cfg.get("mcp_servers") if isinstance(cfg.get("mcp_servers"), dict) else {}
    known = enabled_mcp | {str(name) for name in configured}
    if set(result) & (known | {f"mcp-{name}" for name in known}):
        return result
    for name in sorted(enabled_mcp):
        if name not in result:
            result.append(name)
    return result


def _resolve_cron_enabled_toolsets(job: dict, cfg: dict) -> list[str]:
    """Toolset list for a cron job. Precedence: per-job ``enabled_toolsets`` (+ MCP merge) >
    ``cron`` platform config (``_get_platform_tools``, which strips _DEFAULT_OFF_TOOLSETS so fresh
    installs run without ``moa``). A lookup failure fails CLOSED: the run errors out.

    1. Per-job ``enabled_toolsets`` (set via ``cronjob`` tool on create/update). Keeps the agent's
    job-scoped toolset override intact — #6130. Enabled MCP servers are layered on per
    ``_merge_mcp_into_per_job_toolsets`` so a native-toolset allowlist does not silently strip MCP tools.
    An explicitly-set EMPTY list is a zero-toolset allowlist, not a clear to the platform default —
    it is falsy, so it must be compared with ``is not None``, else it fell through to the config
    default and widened an unattended job back to every toolset (#82010). 2.
    Mirrors gateway behavior (``_get_platform_tools(cfg, platform_key)``) so users can gate cron toolsets
    globally without recreating every job. 3. Never ``None``: AIAgent reads ``None`` as "every
    toolset", so an unreadable ``platform_toolsets.cron`` restriction would hand an unattended job
    the full default set (#111380). The raise reaches ``run_job``'s failure path, which records the
    error on the job and opens an incident, so the operator sees it instead of a widened run.
    """
    per_job = job.get("enabled_toolsets")
    if per_job is not None:
        if not per_job:
            # Explicit zero: no toolsets at all — no MCP merge either, else every enabled server
            # would ride back in and widen the allowlist the operator just emptied (#82010).
            return []
        return _merge_mcp_into_per_job_toolsets(list(per_job), cfg or {})
    try:
        from hermes_cli.tools_config import _get_platform_tools  # lazy: avoid heavy import at cron module load
        return sorted(_get_platform_tools(cfg or {}, "cron"))
    except Exception as exc:
        raise RuntimeError(
            "Cron toolset resolution failed, so this run was refused rather than given every "
            f"tool. Check `platform_toolsets.cron` in config.yaml (`hermes cron doctor`): {exc}"
        ) from exc


def _resolve_job_reasoning_config(job: dict, cfg: dict, model: str) -> dict | None:
    """Effective reasoning config for a cron run. A per-job ``reasoning_effort`` pin beats global
    and per-model config and is model-independent by design (also governs an auth-fallback swap);
    clamping stays with provider transports. An unparseable pin warns and falls back to config."""
    from hermes_constants import parse_reasoning_effort, resolve_reasoning_config

    pinned = job.get("reasoning_effort")
    if pinned is not None:
        parsed = parse_reasoning_effort(pinned)
        if parsed is not None:
            logger.info("Job '%s': using per-job reasoning_effort '%s'", job.get("id", "?"), pinned)
            return parsed
        logger.warning(
            "Job '%s': invalid stored reasoning_effort %r — ignoring the pin "
            "and falling back to config resolution. Fix with `cronjob "
            "action=update job_id=%s reasoning_effort=<level>` (valid: none, "
            "minimal, low, medium, high, xhigh, max, ultra).",
            job.get("id", "?"),
            pinned,
            job.get("id", "?"))
    return resolve_reasoning_config(cfg if isinstance(cfg, dict) else {}, str(model))


from cron.jobs import (
    _ensure_cron_dir, advance_next_runs, claim_dispatch, claim_job_for_fire, fire_claim_fence,
    clear_run_claim, get_due_jobs, heartbeat_fire_claim, heartbeat_run_claim, mark_job_run,
    save_job_output, self_removal_delivery_allowed, self_removal_delivery_scope, use_cron_store)
from cron import store_health
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.executions import (
    FIRER_FINISHED_STATES, _TERMINAL_STATES, HANDOFF_ADOPTION_GRACE_SECONDS, create_execution, finish_execution,
    get_execution, mark_execution_handoff_pending, mark_execution_running,
    recover_interrupted_executions, settle_unstarted_execution, terminalize_dead_owner)
from cron.scheduler_liveness import ExecutionProgressStamper, _inactivity_watchdog_loop
from cron.scheduler_bookkeeping import _BoundedCronSessionDB, _classify_delivery_outcome
from cron.cancellation import (CancelRequest, _CancelEventLike, _CombinedCancelEvent, cancel_reason,
                               clear_cancel, finish_lost_execution,
                               run_job_unless_cancelled as _run_job_unless_cancelled)

# Response marker that suppresses delivery (output is still saved locally for audit).
SILENT_MARKER = "[SILENT]"

# Agent-declared failure marker for cron runs. Unlike SILENT, it is deliberately strict so a
# report that merely quotes the token cannot turn a healthy run into a failed one.
CRON_FAILURE_MARKER = "[CRON_FAILURE]"


def _cron_failure_marker_error(text: str) -> Optional[str]:
    """Return failure evidence when an agent response declares a cron failure.

    Only the exact, standalone first line is control text. The caller keeps the complete response
    in the saved run output while routing this evidence through normal failure bookkeeping.
    """
    lines = (text or "").splitlines()
    if not lines or lines[0].rstrip() != CRON_FAILURE_MARKER:
        return None
    evidence = "\n".join(lines[1:]).strip()
    return evidence or "Cron agent reported failure."


def _is_cron_silence_response(text: str) -> bool:
    """True when a cron final response should suppress delivery: ``[SILENT]`` (or SILENT /
    NO_REPLY / NO REPLY) as the whole response OR its own first/last line — NOT mid-sentence.
    Shares the webhook-lane matcher in :mod:`gateway.response_filters` so the two cannot drift.

    Recognizes the bracketed ``[SILENT]`` sentinel (whole-response, first line, or last line) plus the
    bracketless ``SILENT`` / ``NO_REPLY`` / ``NO REPLY`` variants the model emits when it drops the brackets
    (#51438, #46917). Whitespace-trimmed and case-insensitive. A token buried mid-sentence is treated as
    real content and delivered.
    """
    from gateway.response_filters import is_autonomous_silence_response

    return is_autonomous_silence_response(text)


def _normalize_report_text(text: str) -> str:
    """Lower-case, collapse whitespace and fold every dash to "-", so a marker
    written "Research —" also matches "Research – 2026-…" and "Research - …"."""
    text = (text or "").replace("\u2014", "-").replace("\u2013", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def _report_gate_missing_marker(job: dict, final_response: str) -> Optional[str]:
    """Return the job's ``report_marker`` when the final response is not the report.

    A cron run ends on the first text turn that carries no tool call, whatever that text says.
    On 2026-09-06 experiment-design ended 25 minutes of real work on "Let me check what's
    happening and fix all four facts" (141 chars, no report), and doc-paper-ingest ended on a
    self-assessment essay after reading three papers and storing nothing. Every prompt mandates
    a report header; ``report_marker`` names it, and ``run_job`` grants ONE follow-up turn when
    it is absent. Checked over the WHOLE response, not the first line: legitimate reports
    routinely open with a sentence of narration. Silence sentinels bypass the gate.
    """
    marker = str(job.get("report_marker") or "").strip()
    if not marker or job.get("no_agent"):
        return None
    text = (final_response or "").strip()
    if not text or _is_cron_silence_response(text):
        return None
    if _normalize_report_text(marker) in _normalize_report_text(text):
        return None
    return marker


def _ends_in_promoted_reasoning(messages) -> bool:
    """True when the last assistant row of ``messages`` is a reasoning-only clean stop.

    agent/turn_final_response.py promotes the reasoning of such a turn to the final response but
    keeps the row's ``content`` empty and carries the text in the ``api_content`` replay sidecar —
    the only case where a final assistant row has a sidecar — so the row tells working from reply.
    """
    for msg in reversed(messages or []):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            content = msg.get("content")
            return (content is None or (isinstance(content, str) and not content.strip())) and bool(
                str(msg.get("api_content") or "").strip())
    return False


def _strip_report_preamble(job: dict, text: str) -> str:
    """Return ``text`` from its report header down, for delivery.

    The report gate accepts a header anywhere in the body because real reports routinely open
    with a line or two of narration; that narration is worthless on the phone (the 2026-09-11
    morning briefing and the 2026-09-12 daily trace mining both shipped a working-notes
    paragraph above their headers). Trims the delivered copy only — the cron output file keeps
    the full response. A line that STARTS with the marker (after markdown decoration) wins over
    one that merely mentions it, so "Writing the Morning Briefing now." is not the cut point.
    A second header with a body after it wins over the first: everything between two drafts
    is narration (2026-09-23).
    """
    marker = str(job.get("report_marker") or "").strip()
    body = text or ""
    if not marker or job.get("no_agent") or _is_cron_silence_response(body):
        return body
    norm_marker = _normalize_report_text(marker)
    lines = body.splitlines(keepends=True)
    normalized = [_normalize_report_text(line.lstrip("#*_> \t")) for line in lines]
    starts = [i for i, n in enumerate(normalized) if n.startswith(norm_marker)]
    if starts:
        start = starts[0]
        # 2026-09-23: daily-trace-mining shipped its first draft, then "Wait — I need to double
        # check…", "Let me reconsider…", then a second draft — 5.5 KB on the phone. When the
        # header opens more than one block, the LAST one that still has a body is the model's
        # final report; a trailing one-liner ("Daily Trace Mining done.") is not a draft.
        for cand in reversed(starts[1:]):
            if sum(1 for line in lines[cand:] if line.strip()) >= _REPORT_MIN_LINES:
                start = cand
                break
    else:
        start = next((i for i, n in enumerate(normalized) if norm_marker in n), None)
    if not start:
        return body
    return "".join(lines[start:])


_MANIFEST_BEGIN_LINE = re.compile(r"^[ \t]*@@HERMES_CRON_MANIFEST_JSON_BEGIN@@[ \t]*$", re.MULTILINE)
_MANIFEST_END_LINE = re.compile(r"^[ \t]*@@HERMES_CRON_MANIFEST_JSON_END@@[ \t]*$", re.MULTILINE)


def _morning_briefing_manifest(prompt: str) -> Optional[dict]:
    """The manifest block the pre-run script printed, or None.

    A marker counts only on a line of its own: the job prompt may mention one in prose
    (STEP 1 quoted the BEGIN marker until 2026-09-26, and that morning's briefing parsed
    nothing because the assembled prompt then held two). Every begin line is tried and
    the first block that validates wins.
    """
    for begin in _MANIFEST_BEGIN_LINE.finditer(prompt):
        end = _MANIFEST_END_LINE.search(prompt, begin.end())
        if end is None:
            return None
        try:
            manifest = json.loads(prompt[begin.end():end.start()].strip())
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(manifest, dict) or manifest.get("version") != 1:
            continue
        if not isinstance(manifest.get("executions"), list) or not isinstance(manifest.get("report_files"), list):
            continue
        return manifest
    return None


def _enforce_morning_briefing_coverage(job: dict, prompt: str, final_response: str) -> str:
    """Append scheduler-verified gaps the LLM omitted from the morning Telegram brief."""
    if job.get("name") != "morning-briefing":
        return final_response
    manifest = _morning_briefing_manifest(prompt)
    raw_response = final_response or ""
    body = _strip_report_preamble(job, raw_response).strip()
    date = str(manifest.get("date") if manifest else "") or _hermes_now().date().isoformat()
    if manifest is None:
        gaps = ["the execution manifest is unavailable; inventory could not be verified"]
    else:
        gaps: list[str] = []
        executions = [row for row in manifest["executions"] if isinstance(row, dict)]
        report_files = [row for row in manifest["report_files"] if isinstance(row, dict)]
        files_by_job: dict[str, set[str]] = {}
        for report in report_files:
            job_id = str(report.get("job_id") or "")
            if job_id:
                files_by_job.setdefault(job_id, set()).add(str(report.get("path") or ""))

        by_job: dict[str, list[dict]] = {}
        for row in executions:
            job_id = str(row.get("job_id") or "")
            if job_id:
                by_job.setdefault(job_id, []).append(row)

        response_lines = body.splitlines()
        for job_id, rows in by_job.items():
            name = str(rows[0].get("name") or job_id)
            name_token = re.compile(rf"(?<![a-z0-9_-]){re.escape(name.casefold())}(?![a-z0-9_-])")
            matching_lines = [
                line for line in response_lines
                if name_token.search(line.casefold()) or job_id.casefold() in line.casefold()
            ]
            report_paths = files_by_job.get(job_id, set())
            run_count = len(rows)
            # Only problems are appended. A completed run with a clean delivery that the briefing
            # does not name is routine work, not a gap: the 2026-09-24 replay would have appended
            # three such jobs to the phone, and a repeat run whose reports all exist needs no
            # "ran 2x" wording either.
            unflagged = "not flagged" if matching_lines else "omitted from the summary"

            if run_count > 1 and len(report_paths) < run_count:
                gaps.append(
                    f"{name}: {run_count} execution(s) but only {len(report_paths)} report file(s) "
                    "were recorded"
                )

            for row in rows:
                status = str(row.get("status") or "unknown").lower()
                delivery = str(row.get("delivery") or "not recorded").lower()
                issue = str(row.get("issue") or "details in hermes cron runs")
                if status in ("failed", "unknown") and not any(
                    re.search(r"\b(error|failed|failure|blocked|unavailable|unknown)\b", line, re.IGNORECASE)
                    for line in matching_lines
                ):
                    gaps.append(
                        f"{name}: status={status}, issue={issue}, delivery={delivery}, "
                        f"reports={'none' if not report_paths else len(report_paths)}; {unflagged}"
                    )
                if delivery in ("failed", "unknown", "not_configured") and not any(
                    "deliver" in line.casefold()
                    and re.search(r"\b(failed|failure|unknown|not configured|unresolved)\b", line, re.IGNORECASE)
                    for line in matching_lines
                ):
                    gaps.append(f"{name}: delivery={delivery}; job status={status}, but {unflagged}")
                if status == "completed" and not report_paths:
                    gaps.append(f"{name}: completed execution has no saved report file")
                mismatch = row.get("ledger_mismatch")
                # "false positive" is how #169 (2026-10-17) tells the briefing to carry a mismatch it
                # verified, on the job's own line (2026-10-18, #174).
                if mismatch and not any(
                    re.search(r"\b(ledger|prose|mismatch|unreported|claims?|false[\s-]positives?)\b", line, re.IGNORECASE)
                    for line in matching_lines
                ):
                    gaps.append(f"{name}: ledger/prose mismatch — {str(mismatch)[:200]}; {unflagged}")

        for orphan in manifest.get("unmatched_report_files", []):
            if not isinstance(orphan, dict):
                continue
            gaps.append(
                f"{orphan.get('name') or orphan.get('job_id') or 'unknown job'}: "
                f"report file has no execution row ({orphan.get('path') or 'path unavailable'})"
            )
        if manifest.get("execution_ledger_available") is False:
            gaps.append("execution ledger unavailable; run inventory is incomplete")
        if manifest.get("prior_briefing_correction_scan_available") is False:
            gaps.append("prior-briefing retraction scan unavailable; correction status is unverified")
        for correction in manifest.get("prior_briefing_corrections", []):
            if not isinstance(correction, dict):
                continue
            fact_id = str(correction.get("fact_id") or "")
            correction_already_reported = any(
                "correction" in line.casefold()
                and re.search(rf"\bfid\s*[=:]?\s*{re.escape(fact_id)}\b", line, re.IGNORECASE)
                for line in response_lines
            )
            if not correction_already_reported:
                gaps.append(
                    f"Correction — {correction.get('prior_brief_date') or 'prior'} briefing reported "
                    f"fid={fact_id} {correction.get('prior_status') or 'with a prior status'}; "
                    f"current fact is {correction.get('current_status') or 'changed'} "
                    f"({correction.get('marker') or 'retraction marker'}, updated "
                    f"{correction.get('updated_at') or 'recently'}). Disregard the earlier status."
                )

    if not gaps:
        return final_response

    if _is_cron_silence_response(body):
        raw_response = f"Morning Briefing — {date}"
        body = raw_response
    if not body:
        raw_response = f"Morning Briefing — {date}"
        body = raw_response
    has_header = any(
        _normalize_report_text(line.lstrip("#*_> \t")).startswith("morning briefing")
        for line in body.splitlines()
    )
    if not has_header:
        raw_response = f"Morning Briefing — {date}\n\n{raw_response}"
    logger.warning(
        "Morning briefing coverage check found %d gap(s); appending the scheduler-verified ledger",
        len(gaps),
    )
    return raw_response.rstrip() + "\n\n**Scheduler-verified coverage gaps**\n" + "".join(
        f"- {gap}\n" for gap in dict.fromkeys(gaps)
    )


#: Wall-clock cap on the follow-up turn. The first turn is guarded by the
#: inactivity watchdog; the follow-up is one bounded continuation.
_REPORT_GATE_TIMEOUT_S = 600.0
# 2026-10-04: a second follow-up when the first came back without the marker (or empty). topic-deep-dive's
# first follow-up was itself a reasoning-only stop — 98 tokens of planning, no tool call — and the night's
# slot was lost. A [SILENT] answer, a timeout or an exception still end the gate at once.
_REPORT_GATE_MAX_FOLLOW_UPS = 2
#: A later header line counts as a redraft only when at least this many non-blank lines
#: follow it — fewer is a sign-off, not a report.
_REPORT_MIN_LINES = 3


def _report_gate_follow_up(marker: str, attempt: int = 1) -> str:
    if attempt > 1:
        # The first nudge got another tool-less planning turn (2026-10-04, topic-deep-dive):
        # name the failure mode and make this the last chance.
        return (
            f"REPORT GATE, LAST CALL: your previous two messages contained neither a tool call nor "
            f"the report — planning text runs nothing, and a text turn with no tool call ends this "
            f"run. Either call the tools you planned NOW, or write the complete final report as plain "
            f"text, starting with the mandated header \"{marker} …\". There is no further turn. Do not "
            f"explain this message."
        )
    return (
        f"REPORT GATE: your last message was not the report — it does not contain "
        f"\"{marker}\". A text turn with no tool call ends this run, so nothing after "
        f"it will happen. If work remains, do it NOW with tool calls; then produce "
        f"the complete final report as plain text, starting with the mandated "
        f"header \"{marker} …\". Do not explain this message."
    )


#: The tool gate's one nudge (2026-12-09), sent when a job that sets ``require_tool_call`` ended its
#: run without a single tool call. The last sentence covers a prompt that itself calls for no tool
#: call on some path (paper-trader's STEP 0: account data missing, log nothing).
_TOOL_GATE_FOLLOW_UP = (
    "TOOL GATE: this run has not made a single tool call, so no step that needs one (writing a "
    "file, running a command) has happened; your last message only stated a result. A text turn "
    "with no tool call ends this run. If your instructions call for tool calls, make them NOW, then "
    "give the final response your instructions specify. If your instructions say this run needs no "
    "tool call, repeat your final response unchanged. Do not explain this message."
)


def _count_tool_calls(messages) -> Optional[int]:
    """Tool calls carried by the assistant rows of ``messages``; None when there are none to read."""
    if not isinstance(messages, list) or not messages:
        return None
    return sum(len(msg.get("tool_calls") or []) for msg in messages
               if isinstance(msg, dict) and msg.get("role") == "assistant")


def _tool_gate_fires(job: dict, final_response: str, messages) -> bool:
    """True when ``job`` sets ``require_tool_call`` and its run made no tool call at all.

    A cron run ends on the first text turn that carries no tool call. On 2026-12-09 paper-trader
    answered "HOLD — portfolio already at benchmark weights …" in its first turn and never ran its
    logging steps (write_file, then paper-propose.py), so no proposal was recorded. The job has no
    report header, so the report gate could not see it. An empty first turn fires too; a silence
    sentinel or a declared ``[CRON_FAILURE]`` does not (each is a declared outcome), and neither does
    a result with no messages to read.
    """
    if not job.get("require_tool_call") or job.get("no_agent"):
        return False
    text = (final_response or "").strip()
    if _is_cron_silence_response(text) or _cron_failure_marker_error(text) is not None:
        return False
    return _count_tool_calls(messages) == 0


def _tool_gate_follow_up(agent, AIAgent, job_id: str, job_name: str, history: list,
                         task_id) -> tuple[str, Optional[str], Optional[list], bool]:
    """Run the tool gate's one follow-up turn in the same conversation.

    Returns ``(note, text, messages, timed_out)``. ``text`` replaces the first response, and
    ``messages`` the run's conversation, unless they are None: a timeout, an exception, a failed or
    incomplete turn, nothing, the "No reply" explainer, or a silence answer keep the first response
    (the gate exists to get the steps done, never to lose the answer already given). The follow-up
    goes through the same filter as the first turn (``_final_response_from_result``). ``timed_out``
    means the follow-up may still be running on ``agent``, so no further turn may be started on it.
    """
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        second = pool.submit(
            contextvars.copy_context().run, agent.run_conversation, _TOOL_GATE_FOLLOW_UP,
            conversation_history=history, task_id=task_id,
        ).result(timeout=_REPORT_GATE_TIMEOUT_S)
        text = _final_response_from_result(second, job_id, job_name, AIAgent).strip()
    except concurrent.futures.TimeoutError:
        request_hard_interrupt(agent, "Cron tool-gate follow-up timed out")
        return (f"the follow-up timed out after {int(_REPORT_GATE_TIMEOUT_S)}s — first response kept",
                None, None, True)
    except Exception as exc:
        logger.warning("Job '%s': tool-gate follow-up failed: %s", job_name, exc)
        return f"the follow-up failed ({type(exc).__name__}) — first response kept", None, None, False
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if not text:
        return "the follow-up returned nothing — first response kept", None, None, False
    if _is_cron_silence_response(text):
        return "the follow-up answered [SILENT] — first response kept", None, None, False
    messages = second.get("messages")
    calls = _count_tool_calls(messages)
    if calls is None:
        return "the follow-up answered (its messages unreadable) — its response delivered", text, None, False
    if calls == 0:
        return "the follow-up made no tool call either — its response delivered", text, messages, False
    return f"the follow-up made {calls} tool call(s)", text, messages, False

# Persistent pool for parallel cron jobs: tick() submits and returns; long jobs never block it.
# Keyed by profile home: one host gateway multiplexes every profile, and ``max_parallel_jobs`` is a
# per-profile config key — a single process-global pool is sized by whichever profile ticked first
# and then imposes that limit on all the others.
_parallel_pools: dict[str, concurrent.futures.ThreadPoolExecutor] = {}
_parallel_pool_max_workers: dict[str, Optional[int]] = {}


def _inflight_key(job_id: str, home: Optional[Path | str] = None) -> tuple:
    """``(home key, job id)`` — the identity of one in-flight cron run.

    ONE gateway process ticks every profile, so a job id alone is not unique: two profiles
    routinely carry identically named jobs (``daily-brief``) and sharing a key made the second
    profile's run read as a duplicate of the first and get skipped. ``home`` defaults to the
    active cron scope's home, which the ticker binds per profile for the whole tick.
    """
    return (hermes_home_key(home) if home is not None else hermes_home_key(_get_hermes_home()), job_id)


# Home key -> the real home Path that produced it. ``hermes_home_key`` normcases (it lower-cases on
# Windows), so ``Path(key[0])`` is a case-folded path that matches nothing else on disk; bookkeeping
# that needs the profile home reads it here instead of reconstructing it from the key.
_inflight_home_paths: dict[str, Path] = {}


def _remember_inflight_home(home: Path) -> Path:
    """Record ``home`` under its key so a claim can be mapped back to a usable path."""
    _inflight_home_paths[hermes_home_key(home)] = home
    return home


def _inflight_home_path(home_key: str) -> Path:
    """Real home Path for an in-flight key's home half (falls back to the key itself)."""
    return _inflight_home_paths.get(home_key) or Path(home_key)


# In-flight state below is keyed by ``_inflight_key``; the public accessors still report bare job
# ids so host-wide consumers (shutdown drain, idle-exit, metrics) see the union across profiles.
_running_job_ids: set = set()
_running_fire_owners: dict[tuple, dict[object, tuple[Optional[str], Path]]] = {}
# Parent gateway threads synchronously waiting on restart-safe scope workers.
# Shutdown must not misclassify these as ownerless in-process runs: the tool
# process sweep cannot reach the worker's transient scope.
_restart_safe_waiter_job_ids: set = set()
# in-flight key -> pid of the restart-safe external worker executing it (absent for in-process
# runs), so a drain observer can name the process holding the gateway open.
_running_worker_pids: dict[tuple, int] = {}
# In-flight keys whose external worker runs in its OWN transient systemd scope
# (``GatewayChildDispatch.mode == "scoped"``). Only that worker outlives a gateway restart: a
# systemd stop kills the service cgroup, so a ``degraded`` direct subprocess (no reachable user
# bus) dies with the gateway even though it is external. The gateway's restart after-turn wait
# skips exactly this set — see ``get_restart_wait_cron_counts``.
_scope_isolated_job_ids: set = set()
_running_lock = threading.Lock()

# Per in-flight id: time.time() claim instant + the future owning its release (``_FUTURE_PENDING``
# until pool.submit returns). Past-allowance with no live future = leak; the sweep force-releases.
_running_since: dict = {}
# in-flight key -> stale-inflight allowance (s), resolved once per run by get_wedged_job_ids.
_running_allowance_s: dict = {}
_running_futures: dict = {}

# Installed in ``_running_futures`` at claim time so a sweep landing before ``pool.submit`` returns
# never sees ``missing`` and releases a claim about to get its future.
_FUTURE_PENDING = object()
# Identity tokens fence cleanup and late future attachment after recovery.
_running_registration_owners: dict = {}

# Forced-release count/history for ``get_inflight_guard_stats()``; mirrored to JSONL for probes.
_forced_release_count: int = 0
_forced_releases: list = []
_FORCED_RELEASE_HISTORY = 20

# Stale-allowance floor (minutes); per-job allowance is max(2 * interval, this).
_INFLIGHT_MIN_ALLOWANCE_MINUTES = 30.0


# Execution tokens (``_running_fire_owners`` identity keys) force-interrupted at shutdown; see
# ``mark_running_jobs_interrupted``. ``run_one_job`` checks its OWN token before writing
# ``last_status`` so a still-running agent thread can't overwrite "interrupted" with a false "ok".
# Token keying scopes the flag to one execution (recurring jobs reuse IDs); legacy paths without a
# fire owner fall back to the bare job ID.
# ``run_one_job``'s own completion path checks its OWN token before writing ``last_status`` so a cron agent
# thread that keeps running in-process after its tool was killed out from under it — and produces a
# plausible-looking final response from truncated output — can never overwrite the interrupted status with a
# false "ok" (#60432). Token keying keeps an interruption scoped to that exact execution: a later run of the
# same job ID (recurring jobs reuse the ID every fire) must not inherit the stale flag.
_interrupted_job_ids: set = set()


def get_running_job_ids() -> frozenset[str]:
    """Thread-safe snapshot of executing job IDs (dispatch until ``_process_job`` returns). Read by
    the gateway shutdown drain, otherwise blind to cron work (runs outside ``_running_agents``).

    _drain_active_agents``) reads this to treat in-flight cron work as active the same way it already treats
    in-flight chat sessions via ``_running_agents`` — cron jobs run through their own thread pool here,
    entirely outside that dict, so without this the drain is structurally blind to them (#60432).
    """
    with _running_lock:
        return frozenset(key[1] for key in _running_job_ids | _running_fire_owners.keys())


def get_running_job_details() -> list[dict]:
    """Per in-flight job: ``{"job_id", "elapsed_s", "worker_pid", "restart_safe"}`` (``worker_pid``
    None for in-process runs; ``restart_safe`` True when the worker owns its own systemd scope). The
    drain wait publishes this so ``hermes update`` can say WHICH job it is waiting on."""
    now = time.time()
    with _running_lock:
        return [
            {"job_id": key[1],
             "elapsed_s": round(now - _running_since[key], 1) if key in _running_since else None,
             "worker_pid": _running_worker_pids.get(key),
             "restart_safe": key in _scope_isolated_job_ids}
            for key in sorted(_running_job_ids | _running_fire_owners.keys())
        ]


def get_wedged_job_ids() -> frozenset[str]:
    """In-flight job IDs older than their stale-inflight allowance (``max(2 * interval,
    cron.inflight_max_minutes)``) — the scheduler's own definition of a claim that can no longer be
    making progress. ``sweep_stale_inflight`` cannot release these while the worker thread is still
    alive (a delivery blocked on a dead transport, #115469), so the gateway restart drain reads this to
    skip them the way it skips wedged chat turns; restart is their remedy.
    """
    return frozenset(key[1] for key in _wedged_inflight_keys())


def _wedged_inflight_keys() -> frozenset[tuple]:
    """In-flight keys behind :func:`get_wedged_job_ids`, before the projection to bare job IDs."""
    now = time.time()
    with _running_lock:
        ages = {key: now - started for key, started in _running_since.items() if key in _running_job_ids}
        allowances = {key: _running_allowance_s[key] for key in ages if key in _running_allowance_s}
    if not ages:
        return frozenset()
    floor_seconds = _inflight_min_allowance_minutes() * 60.0
    unresolved = [key for key in ages if key not in allowances]
    if unresolved:
        # One jobs.json parse per run, not per tick per job: the restart drain polls this every
        # 0.1 s on the event loop for the whole wait, and get_job() re-reads the file each call.
        # ``load_jobs`` reads the ACTIVE scope's store, so only claims from that home can have
        # their interval resolved; a claim from another profile falls back to the floor.
        by_id: dict = {}
        with contextlib.suppress(Exception):
            from cron.jobs import load_jobs
            by_id = {j.get("id"): j for j in load_jobs()}
        local_home = hermes_home_key(_get_hermes_home())
        with _running_lock:
            for key in unresolved:
                allowance = floor_seconds
                local_job = by_id.get(key[1]) if key[0] == local_home else None
                interval_minutes = _job_interval_minutes(local_job or {})
                if interval_minutes:
                    allowance = max(allowance, 2.0 * interval_minutes * 60.0)
                allowances[key] = allowance
                if key in _running_job_ids:  # released meanwhile -> don't resurrect the entry
                    _running_allowance_s[key] = allowance
    return frozenset(
        key for key, age in ages.items() if age >= max(allowances[key], floor_seconds))


def get_restart_wait_cron_counts() -> dict:
    """In-flight cron runs split for the gateway restart wait: ``awaitable``, ``wedged`` and
    ``restart_safe`` (scoped external worker, not wedged). The three are disjoint and sum to the
    number of in-flight runs.

    A ``scoped`` worker runs in a transient user scope outside the gateway cgroup, so a systemd
    stop/restart cannot reach it: the shutdown drain deliberately leaves it unmarked
    (``mark_running_jobs_interrupted``) and its final send rides the durable delivery queue, drained
    by whichever gateway is live next. Holding the restart wait for it only keeps the gateway in
    ``draining`` (refusing new turns) for up to ``agent.restart_after_turn_timeout``. A ``degraded``
    worker (external subprocess, no reachable user bus) stays in the gateway cgroup and dies with a
    systemd stop, so it stays awaitable.

    Counted per in-flight KEY, not per bare job ID: one multiplexed gateway can run the same job ID
    in two profiles, and projecting to bare IDs first lets one profile's wedged or scoped run hide
    the other profile's live run, which the restart would then kill (e.g. a scoped ``daily-brief``
    in profile A next to a degraded ``daily-brief`` in profile B).
    """
    wedged = _wedged_inflight_keys()
    with _running_lock:
        inflight = _running_job_ids | _running_fire_owners.keys()
        restart_safe = (_scope_isolated_job_ids & inflight) - wedged
    wedged = wedged & inflight
    return {
        "awaitable": len(inflight - wedged - restart_safe),
        "wedged": len(wedged),
        "restart_safe": len(restart_safe),
    }


def is_job_running(job_id: str, home: Optional[Path | str] = None) -> bool:
    """True when THIS process has an in-flight run of ``job_id`` FOR ``home`` (default: the active
    cron scope's home).

    The bare-id accessors above report the host-wide union so the shutdown drain and metrics see
    every profile's work. Liveness consumers must not: one process ticks every profile, so a
    ``daily-brief`` running in profile A would otherwise report profile B's idle ``daily-brief``
    as running and keep B's stale one-shot alive as a "possibly live run".
    """
    key = _inflight_key(job_id, home)
    with _running_lock:
        return key in _running_job_ids or key in _running_fire_owners


def _record_external_cron_worker(job_id: str, pid: Any, *, scope_isolated: bool) -> None:
    """Record the external worker holding *job_id* so a drain observer can name it, and whether
    its scope isolates it from this process.

    ``scope_isolated`` is the strong form of restart-safety: only a ``scoped`` dispatch
    (``GatewayChildDispatch``) puts the worker in its own transient systemd scope, outside the
    gateway cgroup. A ``degraded`` worker is still external but shares the cgroup and dies with a
    systemd stop, so it must NOT be listed as restart-safe. Called once per accepted handoff;
    both maps are cleared by ``release_running_job`` and by the worker waiter's ``finally``.
    """
    key = _inflight_key(job_id)
    with _running_lock:
        with contextlib.suppress(TypeError, ValueError):
            _running_worker_pids[key] = int(pid)
        if scope_isolated:
            _scope_isolated_job_ids.add(key)


def try_register_running_job(job_id: str, *, owner=None, future=_FUTURE_PENDING) -> bool:
    """Atomically add ``job_id`` to the in-flight set; False (caller must skip) if already mid-run.
    Single dedupe owner for ticker + manual runs (the fire claim's 300s TTL is outlived by real
    jobs). Callers MUST pair success with ``release_running_job`` in a ``finally``.
    Dispatchers pass a unique ``owner`` back on release. Direct workers register a running
    ``future`` atomically because no executor submission will replace the pending sentinel.

    This is the single dedupe owner shared by the ticker's ``_submit_with_guard`` and manual runs
    (``tools/cronjob_tools``): the fire claim alone cannot prevent a double-fire because its TTL (300s) is
    routinely outlived by real jobs, after which a manual ``cronjob(action='run')`` would claim successfully
    and run the same job concurrently (idea from #53395 by @izumi0uu).
    Registration also makes the run visible to ``get_running_job_ids`` (the gateway shutdown drain, #60432)
    and ``mark_running_jobs_interrupted``. Dedupe is per PROFILE: the key carries the active cron
    scope's home, so one multiplexing process never treats two profiles' same-named jobs as one.
    """
    from hermes_cli.backend_retirement import retirement

    key = _inflight_key(job_id, _remember_inflight_home(_get_hermes_home()))
    with retirement.work() as admitted, _running_lock:
        if not admitted or key in _running_job_ids:
            return False
        _running_job_ids.add(key)
        # Same critical section as the add: no window where an in-flight id lacks an age the sweep
        # can bound. Sentinel is replaced by the real future once ``pool.submit`` returns.
        _running_since[key] = time.time()
        _running_futures[key] = future
        _running_registration_owners[key] = owner
        return True


def release_running_job(
    job_id: str, home: Optional[Path | str] = None, *, owner=None,
) -> None:
    """Remove the registration unless an explicit ``owner`` has been replaced.

    ``home`` MUST be passed by any caller that does not run inside the same cron scope the claim
    was registered under. The scope is a ContextVar the ticker binds per profile: a pool worker
    releasing in a ``finally`` outside ``ctx.run`` resolves the default (launch) home instead, so
    the discard misses the real key and every secondary profile's claim leaks.
    """
    key = _inflight_key(job_id, home)
    with _running_lock:
        if owner is not None and _running_registration_owners.get(key) is not owner:
            return
        _running_registration_owners.pop(key, None)
        _running_job_ids.discard(key)
        _running_since.pop(key, None)
        _running_allowance_s.pop(key, None)
        _running_futures.pop(key, None)
        _running_worker_pids.pop(key, None)
        _scope_isolated_job_ids.discard(key)


def _inflight_min_allowance_minutes() -> float:
    """Stale allowance floor (min): ``cron.inflight_max_minutes``, else env escape hatch/default."""
    with contextlib.suppress(Exception):
        _ucfg = load_config() or {}
        _cfg_val = (
            _ucfg.get("cron", {}) if isinstance(_ucfg, dict) else {}
        ).get("inflight_max_minutes")
        if _cfg_val is not None:
            val = float(_cfg_val)
            if val > 0:
                return val
    raw = cron_env_setting("HERMES_CRON_INFLIGHT_MAX_MINUTES").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except (ValueError, TypeError):
            logger.warning(
                "Invalid HERMES_CRON_INFLIGHT_MAX_MINUTES=%r; using default %s",
                raw,
                _INFLIGHT_MIN_ALLOWANCE_MINUTES)
    return _INFLIGHT_MIN_ALLOWANCE_MINUTES


# expr -> minutes; cadence never changes, so avoid re-evaluating croniter every tick.
_cron_interval_cache: dict = {}


def _cron_interval_minutes(expr: str) -> Optional[float]:
    """Cron expression cadence (gap between next two fires) in minutes; None -> floor allowance."""
    if expr in _cron_interval_cache:
        return _cron_interval_cache[expr]
    result = None
    ok = False
    with contextlib.suppress(Exception):
        from cron.jobs import _ensure_croniter

        ok = _ensure_croniter()
        if ok:
            from cron.jobs import croniter as _croniter
            from datetime import datetime

            base = datetime.now()
            it = _croniter(expr, base)
            first = it.get_next(datetime)
            second = it.get_next(datetime)
            gap = (second - first).total_seconds() / 60.0
            result = gap if gap > 0 else None
    # Cache a real cadence or a bad-expr None (croniter loaded, expr invalid: stable). Skip the
    # None from a transient croniter ImportError so it can't pin the floor allowance for the
    # process lifetime once the import recovers.
    if result is not None or ok:
        _cron_interval_cache[expr] = result
    return result


def _job_interval_minutes(job: dict) -> Optional[float]:
    """Best-effort job interval in minutes (None if unknown / one-shot -> floor). ``schedule`` is
    persisted as a parsed dict; the string path is only a fallback for programmatic callers."""
    with contextlib.suppress(Exception):
        schedule = job.get("schedule")
        if isinstance(schedule, str) and schedule.strip():
            from cron.jobs import parse_schedule

            schedule = parse_schedule(schedule) or {}
        if isinstance(schedule, dict):
            kind = schedule.get("kind")
            if kind == "interval":
                minutes = schedule.get("minutes")
                return float(minutes) if minutes else None
            if kind == "cron":
                return _cron_interval_minutes(str(schedule.get("expr") or ""))
    return None


def get_inflight_guard_stats() -> dict:
    """Probe-visible snapshot; non-zero ``forced_releases`` means a job wedged and was recovered."""
    now = time.time()
    with _running_lock:
        return {
            "running": sorted(key[1] for key in _running_job_ids),
            "running_ages_seconds": {
                key[1]: round(now - started, 1)
                for key, started in _running_since.items()
            },
            "forced_releases": _forced_release_count,
            "recent_forced_releases": list(_forced_releases)}


def _record_forced_release(job_id: str, name: str, age_seconds: float, allowance_seconds: float) -> None:
    """Persist a countable signal for one forced release (best-effort)."""
    entry = {
        "job_id": job_id,
        "name": name,
        "age_seconds": round(age_seconds, 1),
        "allowance_seconds": round(allowance_seconds, 1),
        "at": _hermes_now().isoformat()}
    with _running_lock:
        _forced_releases.append(entry)
        del _forced_releases[:-_FORCED_RELEASE_HISTORY]
    try:
        path = _get_hermes_home() / "cron" / "inflight_forced_releases.jsonl"
        _ensure_cron_dir(path.parent)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception as e:  # never let telemetry break a tick
        logger.debug("Could not append forced-release record: %s", e)


def _latest_executions_for_releasable_claims() -> dict:
    """Latest durable execution per releasable-looking claim (missing/pending/done future), one
    indexed query so the healthy path pays no DB work. Snapshot under _running_lock — iterating
    the set while try_register/release mutate it raises RuntimeError.

    Scoped to the ACTIVE profile's claims: the executions ledger it queries is that home's.
    """
    local_home = hermes_home_key(_get_hermes_home())
    with _running_lock:
        claim_futures = {
            key[1]: _running_futures.get(key)
            for key in _running_job_ids if key[0] == local_home
        }
    candidates = [
        job_id for job_id, fut in claim_futures.items()
        if fut is None or fut is _FUTURE_PENDING or fut.done()
    ]
    if not candidates:
        return {}
    try:
        from cron.executions import latest_executions as _latest_execs
        return _latest_execs(candidates)
    except Exception:
        return {}


def _row_belongs_to_claim(row: dict, claim_started: float) -> bool:
    """True when the ledger row was claimed at/after this in-memory claim. An older terminal row is
    the PREVIOUS run's (try_register->create_execution window); releasing on it would
    double-dispatch. Unparseable timestamps fail closed (the age path still bounds the claim)."""
    claimed_at = row.get("claimed_at")
    if not claimed_at:
        return False
    try:
        from cron.jobs import _ensure_aware as _ensure_aware_ts
        row_ts = _ensure_aware_ts(datetime.fromisoformat(claimed_at))
        return row_ts.timestamp() >= claim_started
    except (ValueError, TypeError, OSError):
        return False


def _record_stale_release(job: dict, job_id: str, age: float, allowance: float, fut, reason: str) -> None:
    """WARNING log + probe record for one forced release, then ``last_error`` unless the ledger
    already holds the run's real outcome or the job has a finite repeat budget."""
    name = job.get("name") or job_id
    future_state = "pending" if fut is _FUTURE_PENDING else "missing" if fut is None else "finished"
    logger.warning(
        "cron.inflight.forced_release event=forced_release reason=%s job='%s' "
        "id=%s age=%.0fs allowance=%.0fs future=%s — stale in-flight claim "
        "released; the job was skipping every fire with 'already running'",
        reason, name, job_id, age, allowance, future_state)
    _record_forced_release(job_id, name, age, allowance)
    # Ledger already records how the run ended: mark_job_run here would clobber an honest
    # ok status with a synthetic failure or double-write a failure.
    if reason == "ledger-terminal":
        return
    # Age release may lack a ledger row, so last_error is how it surfaces. But a forced release
    # is NOT a real run: never consume a finite repeat budget or let mark_job_run auto-delete.
    repeat = job.get("repeat") or {}
    if isinstance(repeat, dict) and repeat.get("times") is not None:
        logger.warning(
            "cron.inflight.forced_release.job_untouched job='%s' id=%s — "
            "finite-repeat job released without mark_job_run (repeat budget "
            "preserved); row left in place so it re-fires normally",
            name, job_id)
        return
    try:
        mark_job_run(
            job_id, False,
            f"Stale in-flight claim force-released after {age / 60:.1f}m "
            f"(allowance {allowance / 60:.1f}m); previous run never released "
            f"the scheduler in-flight guard")
    except Exception as e:
        logger.warning("Could not record forced release for job %s: %s", job_id, e)


def sweep_stale_inflight(due_jobs: Optional[list] = None) -> list:
    """Force-release in-flight claims that can no longer be making progress; returns released ids.

    Stale = older than ``max(2 * interval, floor)`` AND (no live future — submit path hung before
    ``pool.submit`` returned — or finished without discarding the id) — or the claim's OWN ledger
    row is terminal regardless of age. Each release logs WARNING ``event=forced_release``, bumps
    the probe counter, mirrors JSONL, and writes ``last_error``.
    """
    global _forced_release_count

    by_id = {j.get("id"): j for j in (due_jobs or []) if isinstance(j, dict)}
    floor_seconds = _inflight_min_allowance_minutes() * 60.0
    now = time.time()
    stale: list = []
    from cron.executions import _TERMINAL_STATES as _terminal_states

    _latest = _latest_executions_for_releasable_claims()
    _local_home = hermes_home_key(_get_hermes_home())
    # Compute intervals OUTSIDE _running_lock so croniter doesn't block try_register/release.
    _intervals = {jid: _job_interval_minutes(j) for jid, j in by_id.items()}

    with _running_lock:
        for key in [k for k in _running_job_ids if k[0] == _local_home]:
            job_id = key[1]
            started = _running_since.get(key)
            if started is None:
                # Claim predates this guard — adopt it; sweepable one allowance from now.
                _running_since[key] = now
                continue
            age = now - started
            interval_minutes = _intervals.get(job_id)
            allowance = floor_seconds
            if interval_minutes:
                allowance = max(allowance, 2.0 * interval_minutes * 60.0)
            fut = _running_futures.get(key)
            if fut is _FUTURE_PENDING:
                # Submit path hung before ``pool.submit`` returned — the wedge class; release it.
                pass
            elif fut is not None and not fut.done():
                continue  # genuinely still executing
            # Ledger reconciliation: a terminal row belonging to THIS claim proves it stale even
            # inside its age allowance. Row must be this claim's, else a recurring job's previous
            # run would double-dispatch a fresh claim.
            latest = _latest.get(job_id)
            if (
                latest is not None
                and latest.get("status") in _terminal_states
                and _row_belongs_to_claim(latest, started)
            ):
                reason = "ledger-terminal"
            elif age >= allowance:
                reason = "age"
            else:
                continue
            _running_registration_owners.pop(key, None)
            _running_job_ids.discard(key)
            _running_since.pop(key, None)
            _running_allowance_s.pop(key, None)
            _running_futures.pop(key, None)
            _forced_release_count += 1
            stale.append((job_id, age, allowance, fut, reason))

    for job_id, age, allowance, fut, _reason in stale:
        _record_stale_release(by_id.get(job_id) or {}, job_id, age, allowance, fut, _reason)
    return [s[0] for s in stale]


def mark_running_jobs_interrupted(
    reason: str, *, only_owners: Optional[set] = None,
) -> list:
    """Best-effort: mark every in-flight cron job interrupted; returns the job IDs marked.

    Called by gateway shutdown right after ``process_registry.kill_all()``: a job whose tool was
    killed must never report success. ``only_owners`` (``(job_id, fire_owner)`` pairs) restricts
    marking. Tokens go into ``_interrupted_job_ids`` BEFORE ``last_status`` is written so
    ``run_one_job`` sees them.
    """
    with _running_lock:
        restart_safe_waiters = set(_restart_safe_waiter_job_ids)
        active_fires = [
            (token, key, owner, profile_home)
            for key, executions in _running_fire_owners.items()
            if key not in restart_safe_waiters
            for token, (owner, profile_home) in executions.items()
        ]
        if only_owners is not None:
            active_fires = [fire for fire in active_fires if (fire[1][1], fire[2]) in only_owners]
        registered_keys = {key for _t, key, _o, _p in active_fires}
        if only_owners is None:
            # The key's home half IS the profile home this claim belongs to — the only record of
            # it for a claim that never reached ``_running_fire_owners``. Read the real Path back
            # from the key, never ``Path(key[0])``: the key is normcased.
            active_fires.extend(
                (None, key, None, _inflight_home_path(key[0]))
                for key in (
                    _running_job_ids - registered_keys - restart_safe_waiters
                )
            )
        _interrupted_job_ids.update(
            token if token is not None else key
            for token, key, _owner, _profile_home in active_fires
        )
    marked = []
    for _token, key, fire_owner, profile_home in active_fires:
        job_id = key[1]
        if not fire_owner:
            logger.warning(
                "Job '%s' interrupted before its durable fire owner was registered; "
                "leaving persisted state untouched",
                job_id)
            # Still report it: shutdown uses the returned IDs for the interrupted-cron notice. The
            # in-memory flag WAS recorded above; only the persisted last_status write is skipped.
            # See #82232.
            marked.append(job_id)
            continue
        try:
            with use_cron_store(profile_home):
                if mark_job_run(
                    job_id, False, reason, expected_fire_owner=fire_owner):
                    marked.append(job_id)
        except Exception as e:
            logger.warning("Failed to mark job %s interrupted: %s", job_id, e)
    return marked


def _is_interrupted(job_id: str, token: Optional[object] = None) -> bool:
    """Non-destructive peek: has shutdown marked THIS execution interrupted? Used before deciding
    what to deliver; does not clear the flag (the authoritative pre-``last_status`` check needs it).
    ``token`` scopes to one execution so a fresh run reusing the job ID isn't poisoned."""
    key = _inflight_key(job_id)
    with _running_lock:
        if token is not None and token in _interrupted_job_ids:
            return True
        return key in _interrupted_job_ids


def _consume_interrupted_flag(job_id: str, token: Optional[object] = None) -> bool:
    """Return True and clear the flag if shutdown marked THIS execution interrupted. Called right
    before ``last_status`` is written; consuming stops the flag leaking into a later run."""
    key = _inflight_key(job_id)
    with _running_lock:
        hit = False
        if token is not None and token in _interrupted_job_ids:
            _interrupted_job_ids.discard(token)
            hit = True
        if key in _interrupted_job_ids:
            _interrupted_job_ids.discard(key)
            hit = True
        return hit


def _cron_inactivity_seconds() -> float:
    """Parse HERMES_CRON_TIMEOUT (seconds). 0 = unlimited; bad input = 600. Shared by the
    inactivity monitor and the cwd-lock bound so they can't drift: the lock bound must stay >= the
    inactivity limit or waiters fail while a healthy holder runs."""
    raw = cron_env_setting("HERMES_CRON_TIMEOUT").strip()
    if not raw:
        return 600.0
    try:
        return float(raw)
    except (ValueError, TypeError):
        logger.warning("Invalid HERMES_CRON_TIMEOUT=%r; using default 600s", raw)
        return 600.0


def _get_parallel_pool(max_workers: Optional[int]) -> concurrent.futures.ThreadPoolExecutor:
    """Return (or create) the persistent parallel pool for the ACTIVE profile.

    Pools are per profile home because ``cron.max_parallel_jobs`` is a per-profile config key:
    a single process-global pool is created by whichever profile the multiplexing gateway ticks
    first and then silently imposes that profile's limit on every other profile.
    """
    home = hermes_home_key(_remember_inflight_home(_get_hermes_home()))
    pool = _parallel_pools.get(home)
    if pool is None or _parallel_pool_max_workers.get(home) != max_workers:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=False)
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="cron-parallel")
        _parallel_pools[home] = pool
        _parallel_pool_max_workers[home] = max_workers
    return pool


def discard_parallel_pools(home_keys) -> None:
    """Drop the parallel pools of homes this process no longer ticks.

    Pools are per home and used to live until ``atexit``: a host that serves many profiles — or
    churns them — accumulated one ThreadPoolExecutor and its live ``cron-parallel`` threads per
    home ever ticked, and a deleted profile's pool was never reclaimed. ``wait=False`` so the
    ticker is never blocked; queued work still drains before the executor dies.
    """
    for key in list(home_keys):
        pool = _parallel_pools.pop(key, None)
        _parallel_pool_max_workers.pop(key, None)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=False)


def _shutdown_parallel_pool() -> None:
    """Shut down every profile's persistent pool on process exit."""
    for pool in list(_parallel_pools.values()):
        pool.shutdown(wait=True, cancel_futures=False)
    _parallel_pools.clear()
    _parallel_pool_max_workers.clear()


atexit.register(_shutdown_parallel_pool)
# Per-fire usage audit log; resolves via _get_hermes_home() so profile-scoped paths work.
def _usage_audit_path() -> Path:
    return _get_hermes_home() / "cron" / "usage_audit.jsonl"


def _utcnow_iso_ms() -> str:
    """RFC3339 UTC timestamp with millisecond precision and 'Z' suffix."""
    now = datetime.now(UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def _write_usage_audit(record: dict) -> None:
    """Append one JSONL line to cron/usage_audit.jsonl. NEVER raises — a logger bug must not
    break cron jobs (the whole write is inside one try)."""
    try:
        path = _usage_audit_path()
        _ensure_cron_dir(path.parent)
        line = json.dumps(record, ensure_ascii=False)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:
        logger.warning("usage_audit write failed: %s", e)


def _interpreter_shutting_down(exc: Optional[BaseException] = None) -> bool:
    """True when the interpreter is finalizing (tick fired during gateway teardown): concurrent.
    futures/asyncio refuse new work, so delivery attempts only pollute errors.log — callers skip
    with a warning. ``exc`` lets an already-raised scheduling error count as a shutdown signal.

    A cron tick can fire while the gateway is tearing down — SIGTERM from ``hermes update`` / ``hermes
    gateway stop`` / systemd restart, or an OOM-kill. Once finalization starts, ``concurrent.futures``
    refuses new work with ``RuntimeError: cannot schedule new futures after interpreter shutdown`` and
    asyncio's default executor is gone, so *any* attempt to schedule delivery (live-adapter,
    ``asyncio.run``, or a fresh pool) is doomed and only pollutes ``errors.log`` with a traceback. See
    #55924, #58720.
    """
    from tools.interpreter_shutdown import interpreter_shutting_down

    return interpreter_shutting_down(exc)


# Module override hook for tests / emergency monkeypatches.
_hermes_home: Path | None = None


def _get_hermes_home() -> Path:
    """Hermes home at call time (honouring the test override). Cron is per-profile: never freeze
    this at import or anchor it at the shared default root — either breaks profile isolation.

    Cron is per-profile by design (#4707): the in-process ticker runs inside a profile-scoped gateway, so
    resolving the active HERMES_HOME at call time means a profile's jobs are stored AND executed under that
    profile's home (its .env, config.yaml, scripts, skills).
    """
    return _hermes_home or get_hermes_home()


def _get_lock_paths() -> tuple[Path, Path]:
    """Resolve cron lock paths at call time so profile/env changes are honored."""
    hermes_home = _get_hermes_home()
    lock_dir = hermes_home / "cron"
    return lock_dir, lock_dir / ".tick.lock"


# Errnos that mean "another ticker (or manual tick) holds the tick lock", as opposed to a real failure
# opening/locking the file. Everything else — most importantly EMFILE/ENFILE (fd exhaustion, #87644) and
# EACCES on open() — must be surfaced, never swallowed as lock contention.
def _is_lock_contention_errno(err: OSError) -> bool:
    """True when *err* from the lock syscall means another ticker holds the lock (POSIX flock:
    EWOULDBLOCK/EAGAIN, EACCES on some NFS; msvcrt.locking: EACCES/EDEADLK). Everything else —
    notably EMFILE/ENFILE and EACCES on open() — must be surfaced, never swallowed as contention."""
    if err.errno is None:
        return False
    if fcntl is not None:
        return err.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES)
    if msvcrt is not None:
        return err.errno in (errno.EACCES, errno.EDEADLK)
    return False


def _is_fd_exhaustion_text(text: str) -> bool:
    """Text half of _is_fd_exhaustion (shared with the CLI hint)."""
    lowered = text.lower()
    return "too many open files" in lowered or "emfile" in lowered


def _is_fd_exhaustion(exc: BaseException) -> bool:
    """True when *exc* indicates fd exhaustion: EMFILE/ENFILE errno, or the "Too many open files"
    wording for wrapped exceptions (load_jobs wraps the OSError in a RuntimeError).

    See #87644.
    """
    if isinstance(exc, OSError) and exc.errno in (errno.EMFILE, errno.ENFILE):
        return True
    return _is_fd_exhaustion_text(str(exc))


def _reclaim_fds_best_effort() -> None:
    """Best-effort fd reclamation: gc.collect() closes file objects stuck in reference cycles;
    apply_nofile_soft_limit() raises the RLIMIT_NOFILE soft limit for headroom. Never raises.

    The cron FD-leak family (#60859, #79742, #80792) leaks descriptors from abandoned workers/sessions. Two
    safe, idempotent levers:
    """
    with contextlib.suppress(Exception):
        import gc

        gc.collect()
    with contextlib.suppress(Exception):
        from hermes_cli.resource_limits import apply_nofile_soft_limit

        apply_nofile_soft_limit(None)


def drain_delivery_queue(adapters, loop) -> int:
    """Send queued worker results through this gateway's live adapters."""
    from cron.delivery_queue import _path, drain

    # Only restart-safe workers create the queue file.  Every gateway (macOS,
    # Windows, launchd, Docker) runs this housekeeping tick, so skip the sqlite
    # open/create entirely until a worker has actually queued something.
    if not _path().exists():
        return 0
    def send(queued_job, queued_content, queued_for_failure):
        error = _deliver_result(
            queued_job, queued_content, adapters=adapters, loop=loop,
            for_failure=queued_for_failure,
        )
        # The ping left the process: book the incident alerted. A notice every target hid
        # (warning notifications suppressed) is a durable disposition, not an alert.
        if (not error and queued_for_failure
                and not queued_job.get("_notification_all_targets_suppressed")):
            _mark_incident_alerted(queued_job.get("_failure_incident_id"))
        return error

    return drain(send)


_DEFAULT_SCRIPT_TIMEOUT = 3600  # seconds (1 hour)
# Backward-compatible module override used by tests and emergency monkeypatches.
_SCRIPT_TIMEOUT = _DEFAULT_SCRIPT_TIMEOUT
_RUN_CLAIM_HEARTBEAT_SECONDS = 60.0
_FIRE_CLAIM_HEARTBEAT_GRACE_SECONDS = _RUN_CLAIM_HEARTBEAT_SECONDS * 3
# Pause before re-sampling a fire-claim heartbeat miss; a genuinely re-owned claim misses twice.
_FIRE_CLAIM_MISS_CONFIRM_SECONDS = 1.0


def _cron_cleanup_timeout_seconds() -> float:
    """Return the wall-clock bound for cron post-run cleanup."""
    default = 10.0
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        cron_cfg = cfg.get("cron", {}) if isinstance(cfg, dict) else {}
        configured = cron_cfg.get("cleanup_timeout_seconds")
        if configured is not None:
            timeout = float(configured)
            if timeout >= 0:
                return timeout
    except Exception as exc:
        logger.debug("Failed to load cron cleanup timeout from config: %s", exc)
    return default


def _run_cron_cleanup_with_timeout(
    cleanup, *, job_id: str, label: str, timeout_seconds: Optional[float] = None,
) -> bool:
    """Run fallible post-run cleanup without permanently wedging a cron ID."""
    timeout = (_cron_cleanup_timeout_seconds() if timeout_seconds is None else float(timeout_seconds))
    if timeout <= 0:
        try:
            cleanup()
            return True
        except (Exception, KeyboardInterrupt) as exc:
            logger.debug("Job '%s': %s failed: %s", job_id, label, exc)
            return False

    done = threading.Event()
    error: list[BaseException] = []

    def _runner() -> None:
        try:
            cleanup()
        except BaseException as exc:
            error.append(exc)
        finally:
            done.set()

    # Daemon thread is deliberate: unlike ThreadPoolExecutor workers it is not joined at interpreter
    # exit if cleanup never returns, so the gateway can still shut down.
    worker = threading.Thread(
        target=ctx_bound(_runner), name=f"cron-cleanup-{job_id}", daemon=True)
    worker.start()
    if not done.wait(timeout):
        logger.error(
            "Job '%s': %s exceeded %.1fs; abandoning cleanup so future runs remain dispatchable",
            job_id,
            label,
            timeout)
        return False
    if error:
        logger.debug("Job '%s': %s failed: %s", job_id, label, error[0])
        return False
    return True


def _resolve_job_workdir(job: dict, job_id: str) -> Optional[str]:
    """Configured job workdir, or None when unset / no longer a directory (logged)."""
    workdir = (job.get("workdir") or "").strip() or None
    if workdir and not Path(workdir).is_dir():
        logger.warning(
            "Job '%s': configured workdir %r no longer exists — running without it",
            job_id, workdir)
        return None
    return workdir


def _run_no_agent_job(
    job: dict, job_id: str, job_name: str, cancel_event,
) -> tuple[bool, str, str, Optional[str]]:
    """no_agent short-circuit — the script IS the job (no AIAgent, no tokens). stdout → delivered
    verbatim; empty stdout or wakeAgent=false → silent success; non-zero exit/timeout → error alert.
    """
    # Load .env first so auto-delivery can resolve *_HOME_CHANNEL: the agent path's per-run dotenv
    # reload never runs for no_agent jobs. Does not override existing values.
    try:
        from hermes_cli.env_loader import load_hermes_dotenv

        load_hermes_dotenv(hermes_home=_get_hermes_home())
    except Exception:
        logger.debug("Job '%s': no_agent .env reload failed", job_id, exc_info=True)

    script_path = job.get("script")
    # Legacy/hand-edited no_agent job without a script: pause it, or it re-fires every tick.
    if not str(script_path or "").strip():
        from cron.jobs_invariants import NO_AGENT_WITHOUT_SCRIPT_ERROR

        return _block_and_pause_job(job_id, job_name, NO_AGENT_WITHOUT_SCRIPT_ERROR)

    # Pass workdir as subprocess cwd; never os.chdir() (leaks into concurrent gateway sessions).
    _job_workdir = _resolve_job_workdir(job, job_id)
    try:
        ok, output = _run_job_script_with_claim_heartbeat(
            job, script_path, workdir=_job_workdir, cancel_event=cancel_event)
    except Exception as exc:
        logger.exception("Job '%s': script execution raised unexpectedly", job_id)
        ok, output = False, f"Script execution failed: {exc}"

    now_iso = _hermes_now().strftime("%Y-%m-%d %H:%M:%S")
    header = _job_doc_header(job_name, job_id, now_iso, "no_agent (script)")

    if not ok:
        # Deliver the error: a silently broken watchdog is the worst-case outcome.
        alert = (
            f"⚠ Cron watchdog '{job_name}' script failed\n\n"
            f"{output}\n\n"
            f"Time: {now_iso}"
        )
        return False, f"{header}**Status:** script failed\n\n{output}\n", alert, output

    # wakeAgent=false is a silent signal, same as empty stdout.
    if not _parse_wake_gate(output):
        logger.info("Job '%s' (no_agent): wakeAgent=false gate — silent run", job_id)
        return True, f"{header}**Status:** silent (wakeAgent=false)\n", SILENT_MARKER, None

    if not output.strip():
        logger.info("Job '%s' (no_agent): empty stdout — silent run", job_id)
        return True, f"{header}**Status:** silent (empty output)\n", SILENT_MARKER, None

    return True, f"{header}\n---\n\n{output}\n", output, None


def _apply_monitor_gate(
    job: dict, job_id: str, job_name: str, extra_prompt: Optional[str],
) -> tuple[Optional[tuple], Optional[str], Optional[str]]:
    """Monitor gate (hash-suppressed change detection). Must run BEFORE any agent machinery so an
    unchanged tick costs no LLM/delivery. Returns ``(early_result | None, extra_prompt,
    monitor_context)``. Monitor context is runtime data and must remain distinct from a
    user-authored ``extra_prompt`` so the prompt scanner keeps its strict user-input boundary.
    """
    from cron.monitor import check_monitor, job_has_monitor

    if not job_has_monitor(job):
        return None, extra_prompt, None
    _mon = check_monitor(job)
    _mon_now = _hermes_now().strftime("%Y-%m-%d %H:%M:%S")
    header = _job_doc_header(job_name, job_id, _mon_now, "monitor")
    if not _mon.ok:
        # Source failure is an ERROR, never a change: alert so a broken monitor can't silently
        # stop watching. Stored hash untouched.
        logger.error("Job '%s': monitor source failed: %s", job_id, _mon.error)
        _mon_alert = (
            f"⚠ Cron monitor '{job_name}' source failed\n\n"
            f"{_mon.error}\n\n"
            f"Time: {_mon_now}"
        )
        return (
            False, f"{header}**Status:** monitor source failed\n\n{_mon.error}\n", _mon_alert, _mon.error,
        ), extra_prompt, None
    if not _mon.changed:
        # Unchanged: silent no_change tick (ledger doc kept; SILENT_MARKER blocks delivery).
        logger.info("Job '%s': monitor output unchanged — suppressing agent run", job_id)
        return (
            True, f"{header}**Status:** no_change (agent run suppressed)\n", SILENT_MARKER, None,
        ), extra_prompt, None
    # Changed (or first run): pass monitor output through the runtime-data seam. Keep any manual
    # per-run prompt separate: it remains user input and is therefore still strict-scanned.
    return None, extra_prompt, _mon.context_block


@dataclass
class _CronJobConfig:
    """Config-derived inputs for one agent-backed cron run."""

    cfg: dict
    model: str
    model_cfg: Any
    cron_default_provider: str


def _load_cron_job_config(job: dict, job_id: str, job_name: str) -> _CronJobConfig:
    """Load config.yaml and resolve the run's model: per-job pin > cron.model (fleet default) >
    the main agent model (config ``model:``, then HERMES_MODEL) > the claimed welcome trial's. Re-read
    every tick (no cache) so ``hermes cron edit --model`` and ``hermes model`` both apply next tick."""
    from hermes_cli.anon_auth import trial_model
    model = job.get("model") or cron_env_setting("HERMES_MODEL") or ""
    _cron_default_provider = ""
    _cfg: dict = {}
    _model_cfg: Any = {}
    try:
        from hermes_cli.config_backend import config_exists
        from hermes_cli.config_effective import load_user_config_effective
        _cfg_path = str(_get_hermes_home() / "config.yaml")
        if config_exists(_cfg_path):
            _cfg = load_user_config_effective(Path(_cfg_path))
            # Coerce null to {} so a falsy default never clobbers a resolved env value.
            _model_cfg = _cfg.get("model") or {}
            _cron_cfg_for_model = _cfg.get("cron") or {}
            _cron_default_model = ""
            if isinstance(_cron_cfg_for_model, dict):
                _cron_default_model = str(_cron_cfg_for_model.get("model") or "").strip()
                _cron_default_provider = str(_cron_cfg_for_model.get("model_provider") or "").strip()
            if not job.get("model"):
                if _cron_default_model:
                    model = _cron_default_model
                else:
                    # The main agent model: ``model: <name>`` shorthand or ``model.default``.
                    _main = _model_cfg if isinstance(_model_cfg, str) else (
                        _model_cfg.get("default") or _model_cfg.get("model") or _model_cfg.get("name")
                        if isinstance(_model_cfg, dict) else "")
                    model = str(_main or "").strip() or model
    except Exception as e:  # ConfigBackendUnavailable is not one: run_job fails this fire, never defaults
        logger.warning("Job '%s': failed to load config.yaml, using defaults: %s", job_id, e)
    model = (model if isinstance(model, str) else "").strip() or trial_model()
    # Fail fast: an empty model otherwise reaches the provider as an opaque 400 (#23979).
    if not model:
        raise RuntimeError(
            f"Cron job '{job_name}' has no model configured "
            f"(job.model={job.get('model')!r}, "
            f"HERMES_MODEL={cron_env_setting('HERMES_MODEL')!r}, "
            "config.yaml model.default missing or empty). "
            f"Set a per-job model via "
            f"`hermes cron edit {job_id} --model <name>` or set a "
            "default with `hermes model <name>`."
        )

    with contextlib.suppress(Exception):
        from hermes_constants import apply_ipv4_preference
        _net_cfg = _cfg.get("network", {})
        if isinstance(_net_cfg, dict) and _net_cfg.get("force_ipv4"):
            apply_ipv4_preference(force=True)
    return _CronJobConfig(_cfg, model, _model_cfg, _cron_default_provider)


def _load_prefill_messages(cfg: dict, job_id: str) -> Optional[list]:
    """Prefill messages from env or config.yaml (top-level key canonical; agent.* is legacy)."""
    agent_cfg = cfg.get("agent", {}) if isinstance(cfg.get("agent", {}), dict) else {}
    prefill_file = (
        cron_env_setting("HERMES_PREFILL_MESSAGES_FILE")
        or cfg.get("prefill_messages_file", "")
        or agent_cfg.get("prefill_messages_file", "")
    )
    if not prefill_file:
        return None
    pfpath = Path(prefill_file).expanduser()
    if not pfpath.is_absolute():
        pfpath = _get_hermes_home() / pfpath
    if not pfpath.exists():
        return None
    try:
        with open(pfpath, "r", encoding="utf-8-sig") as _pf:
            prefill_messages = json.load(_pf)
        return prefill_messages if isinstance(prefill_messages, list) else None
    except Exception as e:
        logger.warning("Job '%s': failed to parse prefill messages file '%s': %s", job_id, pfpath, e)
        return None


def _preflight_or_block(job: dict, job_id: str, job_name: str, cfg: dict) -> Optional[tuple]:
    """Pre-dispatch config validation: refuse unrunnable jobs (missing key, unready skill,
    unconfigured delivery) BEFORE AIAgent is built. run_one_job keys off BLOCKED_CONFIG_MARKER to
    record blocked_config and alert once (`preflight_alerted` bit). Must run after the wake gate so
    silent ticks stay silent. Opt-out: `cron.preflight: false`. Returns failure tuple or None.
    """
    # --------------------------------------------------------------- Pre-dispatch configuration validation
    # (T1-26). A job whose configuration cannot possibly produce a successful run — missing provider API key
    # (no fallback chain), unready attached skill, unconfigured delivery platform — is refused HERE, before
    # AIAgent is constructed and before the resolution below can feed a doomed runtime into it, so a
    # misconfigured job never burns an LLM call. run_one_job keys off the BLOCKED_CONFIG_MARKER in the
    # returned error to record last_status='blocked_config' and alert exactly once (dedup persisted via the
    # job's `preflight_alerted` bit — the #73506 alert-once shape).
    _pf_reason = None
    try:
        if _cron_preflight_enabled(cfg):
            _pf_reason = _preflight_job_config(job, cfg)
            if not _pf_reason and job.get("preflight_alerted"):
                # Config healthy again: clear alert-once marker so a future break re-alerts.
                with contextlib.suppress(Exception):
                    from cron.jobs import clear_preflight_alerted
                    clear_preflight_alerted(job_id)
    except Exception:
        # Fail open: the validator must never take down a runnable job.
        logger.debug("Job '%s': preflight validation errored — failing open", job_id, exc_info=True)
        _pf_reason = None
    if not _pf_reason:
        return None
    return _blocked_config_result(job_id, job_name, _pf_reason)


def _blocked_config_result(job_id: str, job_name: str, _pf_reason: str) -> tuple:
    """The ``blocked_config`` failure tuple for *_pf_reason*, alerting once per job."""
    logger.warning(
        "Job '%s' (ID: %s): BLOCKED by pre-dispatch config validation — %s (no LLM call was made)",
        job_name, job_id, _pf_reason)
    already_alerted = False
    try:
        from cron.jobs import mark_preflight_alerted
        already_alerted = mark_preflight_alerted(job_id)
    except Exception:
        logger.debug("Job '%s': could not persist preflight alert marker", job_id, exc_info=True)
    marker = BLOCKED_CONFIG_SILENT_MARKER if already_alerted else BLOCKED_CONFIG_MARKER
    blocked_doc = (
        f"# Cron Job: {job_name}\n\n"
        f"**Job ID:** {job_id}\n"
        f"**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"**Status:** BLOCKED (configuration)\n\n"
        "The pre-run configuration check found a problem, so the agent did not run "
        "(nothing was charged).\n\n"
        f"**Reason:** {_pf_reason}\n\n"
        "Hermes tries again at the next scheduled time and clears this state on the first healthy "
        "run; this alert is not repeated. Check with `hermes cron doctor`. Set `cron.preflight: "
        "false` in config.yaml to disable this check."
    )
    return False, blocked_doc, "", f"{marker} {_pf_reason}"


def _resolve_job_runtime(job: dict, job_id: str, jc: _CronJobConfig) -> tuple[dict, str]:
    """Resolve the runtime, walking the fallback chain on auth/transient-network errors. Returns
    ``(runtime, model)``; provider+model swap atomically (never swap only the provider while keeping
    a paid primary model). Provider precedence: per-job pin > cron.model_provider > persisted
    global config (None lets resolve_runtime_provider read it). A pinned job has no chain here
    (``_job_fallback_chain``): its resolve failure is the job's failure."""
    from hermes_cli.runtime_provider import (
        resolve_runtime_provider, format_runtime_provider_error)
    from hermes_cli.auth import AuthError

    model = jc.model
    requested = job.get("provider") or jc.cron_default_provider or None
    try:
        # Do NOT pass HERMES_INFERENCE_PROVIDER as `requested`: it would override persisted config
        # and resurrect stale providers for unpinned jobs.
        runtime_kwargs = {
            "requested": requested,
            # api_mode must derive from the model actually run, not the stale persisted default.
            "target_model": model,
        }
        if job.get("base_url"):
            runtime_kwargs["explicit_base_url"] = job.get("base_url")
        return resolve_runtime_provider(**runtime_kwargs), model
    except Exception as resolve_exc:
        # Walk the fallback chain on AuthError AND transient network/DNS failures (e.g. during
        # OAuth refresh); anything else re-raises.
        is_auth = isinstance(resolve_exc, AuthError)
        is_transient_net = _is_transient_provider_resolve_error(resolve_exc)
        if not (is_auth or is_transient_net):
            raise RuntimeError(format_runtime_provider_error(resolve_exc)) from resolve_exc

        chain = _job_fallback_chain(job, jc.cfg) or []
        logger.warning(
            "Job '%s': primary provider resolve failed (%s: %s), %s",
            job_id, "auth" if is_auth else "transient network", resolve_exc,
            "trying fallback" if chain else (
                "not falling back: the job is pinned" if _job_route_pinned(job) else "no fallback configured"))
        for entry in chain:
            if not isinstance(entry, dict):
                continue
            fb_provider = str(entry.get("provider") or "").strip()
            fb_model = str(entry.get("model") or "").strip()
            if not fb_provider or not fb_model:
                continue
            try:
                from hermes_cli.fallback_config import effective_runtime_provider, fallback_entry_runtime_kwargs

                runtime = resolve_runtime_provider(**fallback_entry_runtime_kwargs(entry))
                # Named custom entries resolve to the bare "custom" billing class; keep the configured
                # identity so job sessions record the provider name (#98739).
                runtime["provider"] = effective_runtime_provider(entry, runtime)
                logger.info(
                    "Job '%s': fallback resolved to %s model %s",
                    job_id, runtime.get("provider"), fb_model)
                # Delivered with the job output (#74349): a cron agent has no status rail, so the
                # switch would otherwise stay in the scheduler log only. run_job pops it.
                from hermes_cli.fallback_config import pre_agent_fallback_notice
                runtime["_fallback_notice"] = pre_agent_fallback_notice(
                    requested or (jc.model_cfg.get("provider") if isinstance(jc.model_cfg, dict) else ""),
                    model, runtime.get("provider"), fb_model)
                return runtime, fb_model
            except Exception as fb_exc:
                logger.debug("Job '%s': fallback %s failed: %s", job_id, fb_provider, fb_exc)
        raise RuntimeError(format_runtime_provider_error(resolve_exc)) from resolve_exc


def _load_credential_pool(runtime: dict, job_id: str):
    runtime_provider = str(runtime.get("provider") or "").strip().lower()
    if not runtime_provider:
        return None
    try:
        from agent.custom_entry_pool import load_route_pool
        pool = load_route_pool(runtime_provider, runtime.get("base_url"), runtime.get("requested_provider"))
        if pool is not None and pool.has_credentials():
            logger.info(
                "Job '%s': loaded credential pool for provider %s with %d entries",
                job_id, runtime_provider, len(pool.entries()))
            return pool
    except Exception as e:
        logger.debug("Job '%s': failed to load credential pool for %s: %s", job_id, runtime_provider, e)
    return None


def _init_cron_mcp_tools(job_id: str) -> None:
    """Register MCP servers for the agent's tool registry. Idempotent across ticks; non-fatal so a
    broken MCP server never kills a working job."""
    try:
        # Initialize MCP servers so configured mcp_servers are available to the agent's tool registry before
        # AIAgent is constructed. Without this, cron jobs never saw any MCP tools — only the gateway / CLI
        # paths called discover_mcp_tools() at startup. Idempotent: subsequent ticks short-circuit on
        # already-connected servers inside register_mcp_servers(). Non-fatal on failure: a broken MCP server
        # shouldn't kill an otherwise-working cron job. See #4219.
        from tools.mcp_tool_discovery import discover_mcp_tools
        _mcp_tools = discover_mcp_tools()
        if _mcp_tools:
            logger.info("Job '%s': %d MCP tool(s) available", job_id, len(_mcp_tools))
    except Exception as _mcp_exc:
        logger.warning("Job '%s': MCP initialization failed (non-fatal): %s", job_id, _mcp_exc)


def _open_cron_session_db(job: dict):
    """Bound store acquisition separately from the conversation watchdog.

    Canonical runs open a handle on the owner's store and fail closed on acquisition
    errors. Only the legacy non-owner helper path may return no session store.
    """
    # Initialize the SQLite session store so cron job messages are persisted and discoverable via
    # session_search (same pattern as gateway/run.py) — only now, after every early-return path (wake-gate,
    # prompt validation, drift skip) has passed, so a gated run never opens state.db just to abandon the
    # handle (#96290). Bounded with its own timeout (separate from HERMES_CRON_TIMEOUT, which only watches
    # the agent's run_conversation below): the eager open opens/migrates state.db synchronously and has
    # no timeout of its own against a wedged sqlite3.connect (e.g. a stale flock left by a crashed sibling
    # process). An unbounded hang here would wedge the job's worker thread, so the init is bounded and a
    # timeout proceeds without a session store instead of blocking the run forever.
    from gateway.session_cron import current_execution
    owner = current_execution()
    from agent.runtime_session_store import WorkerPersistenceError, is_worker_process
    if owner is None and is_worker_process():
        # Do not turn an unsupported worker assignment into the legacy None
        # fallback: that would run billed inference without durable persistence.
        raise WorkerPersistenceError('worker_cron_registration_required')
    _session_db_timeout = _get_session_db_timeout()
    try:
        from persistence_assembly import open_persistence, profile_scope

        def acquire_store():
            if owner is None:
                return open_persistence(profile_scope(), eager=True)
            store = open_persistence(owner[0].persistence.scope, eager=True)
            try:
                # The owner's accepted-work record and this run's writes must land in one store generation: a
                # handle opened after the file was replaced, or after the owner's store closed, holds another.
                same = owner[0].persistence.serves_same_store(store)
            except Exception:  # health: allow BLE001 -- a failing owner handle means its store is closed
                same = False
            if not same:
                store.close()
                raise RuntimeError('cron requires the canonical owner store')
            return store

        if _session_db_timeout <= 0:
            return acquire_store()
        _session_db_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        # Copy the context so a profile run resolves ITS OWN home/state.db on the worker thread
        # instead of the process-global default.
        _session_db_context = contextvars.copy_context()
        _session_db_future = _session_db_pool.submit(_session_db_context.run, acquire_store)
        try:
            return _session_db_future.result(timeout=_session_db_timeout)
        except concurrent.futures.TimeoutError:
            # The abandoned worker may still finish; close its late result or its SQLite FDs leak.
            # The worker is abandoned (shutdown below doesn't wait for it). If the open later completes
            # inside it, the future's result would be orphaned and its SQLite FDs (.db, WAL, SHM) leak until
            # process exit. Register a done-callback that retrieves and closes any eventual late result
            # (#72782).
            from cron.scheduler_detached_worker import _close_late_session_db_result
            _session_db_future.add_done_callback(_close_late_session_db_result)
            raise
        finally:
            # Abandon a wedged connect() rather than blocking shutdown on it.
            _session_db_pool.shutdown(wait=False)
    except concurrent.futures.TimeoutError:
        if owner is not None:
            raise TimeoutError("Canonical cron session store acquisition timed out")
        logger.error(
            "Job '%s': SessionDB init did not return within %.0fs — proceeding "
            "without a session store for this run instead of blocking it forever",
            job.get("id", "?"), _session_db_timeout)
    except Exception as e:
        if owner is not None:
            raise
        logger.debug("Job '%s': SQLite session store not available: %s", job.get("id", "?"), e)
    return None


def _raise_inactivity_timeout(agent, job_name: str, limit_s: float) -> None:
    """Log the agent's last activity, hard-interrupt it and raise TimeoutError."""
    _activity = {}
    if hasattr(agent, "get_activity_summary"):
        with contextlib.suppress(Exception):
            _activity = agent.get_activity_summary()
    _last_desc = _activity.get("last_activity_desc", "unknown")
    _secs_ago = _activity.get("seconds_since_activity", 0)
    logger.error(
        "Job '%s' idle for %.0fs (inactivity limit %.0fs) "
        "| last_activity=%s | iteration=%s/%s | tool=%s",
        job_name, _secs_ago, limit_s,
        _last_desc, _activity.get("api_call_count", 0), _activity.get("max_iterations", 0),
        _activity.get("current_tool") or "none")
    request_hard_interrupt(agent, "Cron job timed out (inactivity)", tool_reason="cron inactivity watchdog")
    raise TimeoutError(
        f"Cron job '{job_name}' idle for "
        f"{int(_secs_ago)}s (limit {int(limit_s)}s) "
        f"— last activity: {_last_desc}")


def _run_agent_with_watchdog(
    agent, prompt: str, job: dict, job_id: str, job_name: str, task_id: str, cancel_event,
    worker_state: Optional[dict] = None,
) -> dict:
    """Run ``agent.run_conversation`` on a worker thread under the inactivity (not wall-clock)
    watchdog: default 600s, override HERMES_CRON_TIMEOUT, 0 = unlimited."""
    _cron_timeout = _cron_inactivity_seconds()
    _cron_inactivity_limit = _cron_timeout if _cron_timeout > 0 else None
    _POLL_INTERVAL = 5.0
    # Heartbeat the one-shot run_claim while alive: without it a long run looks like a dead owner
    # and gets re-dispatched / stale-removed out from under the live run.
    # Keep the one-shot run_claim fresh while the run is alive (#62002): the claim TTL is a dead-owner
    # detector, but without a heartbeat a run that legitimately outlives it (stream stall, laptop asleep
    # mid-run) is indistinguishable from a dead tick — another process re-dispatches it and get_due_jobs
    # stale-removes the job record out from under the live run. Refreshing the claim from this monitor keeps
    # "expired claim" meaning "owner died".
    _job_schedule = job.get("schedule")
    _is_oneshot = isinstance(_job_schedule, dict) and _job_schedule.get("kind") == "once"
    _run_claim = job.get("run_claim")
    _run_claim_owner = str(_run_claim.get("by") or "") if isinstance(_run_claim, dict) else ""
    _last_claim_heartbeat = time.monotonic()

    def _abort_if_fire_claim_lost() -> None:
        if cancel_event is None or not cancel_event.is_set():
            return
        reason = cancel_reason(cancel_event)
        if agent is not None and hasattr(agent, "interrupt"):
            agent.interrupt(f"Cron run stopped: {reason}")
        raise RuntimeError(f"Cron job '{job_name}' was stopped: {reason}")

    def _heartbeat_run_claim_if_due():
        nonlocal _last_claim_heartbeat
        if not _is_oneshot or not _run_claim_owner:
            return
        _mono = time.monotonic()
        if _mono - _last_claim_heartbeat < _RUN_CLAIM_HEARTBEAT_SECONDS:
            return
        _last_claim_heartbeat = _mono
        try:
            heartbeat_run_claim(job_id, expected_owner=_run_claim_owner)
        except Exception:
            logger.debug("Job '%s': run_claim heartbeat failed", job_name, exc_info=True)

    # Establish suspend accounting before the worker can stamp its first activity.
    _awake_idle = AwakeIdleMeter()
    _cron_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    # Carry scheduler-scoped ContextVar state (e.g. env passthrough) into the worker thread.
    _cron_context = contextvars.copy_context()
    _cron_future = _cron_pool.submit(
        _cron_context.run, agent.run_conversation, prompt, task_id=task_id)
    if worker_state is not None:
        worker_state["future"] = _cron_future
    _inactivity_timeout = False
    _watch_stop = threading.Event()

    def _idle_seconds() -> float:
        if not hasattr(agent, "get_activity_summary"):
            return 0.0
        try:
            _act = agent.get_activity_summary()
            return float(_act.get("seconds_since_activity", 0.0) or 0.0)
        except Exception:
            return 0.0

    def _watch_inactivity() -> None:
        nonlocal _inactivity_timeout
        if _cron_inactivity_limit is None:
            return
        if _inactivity_watchdog_loop(
            get_idle_seconds=_idle_seconds, limit_s=_cron_inactivity_limit, poll_s=_POLL_INTERVAL,
            stop=_watch_stop, future_done=_cron_future.done, meter=_awake_idle):
            _inactivity_timeout = True

    _watch_thread = threading.Thread(
        target=_watch_inactivity, name=f"cron-inactivity-{str(job_id)[:8]}", daemon=True)
    # Ledger progress stamps: the stale-claim sweep measures silence since the last stamp.
    _progress = ExecutionProgressStamper(
        str(job.get("execution_id") or ""), job_name, idle_seconds=_idle_seconds,
        every_seconds=_RUN_CLAIM_HEARTBEAT_SECONDS)
    try:
        if _cron_inactivity_limit is not None:
            # Separate daemon thread so a hung get_activity_summary can't stop the limit firing.
            # Daemon thread: kernel ``Event.wait`` timeout, independent of the ``run_job`` thread. A blocked
            # loop / hung ``get_activity_summary`` on this thread can no longer keep the 600s inactivity
            # limit from firing (#94285).
            _watch_thread.start()
        if _cron_inactivity_limit is None and not _is_oneshot and cancel_event is None:
            result = _cron_future.result()
        else:
            result = None
            while True:
                done, _ = concurrent.futures.wait({_cron_future}, timeout=_POLL_INTERVAL)
                if done:
                    _abort_if_fire_claim_lost()
                    result = _cron_future.result()
                    break
                if _inactivity_timeout:
                    break
                _abort_if_fire_claim_lost()
                _heartbeat_run_claim_if_due()
                _progress.tick()
    except Exception:
        _cron_pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        _watch_stop.set()
        _cron_pool.shutdown(wait=False, cancel_futures=True)

    if _inactivity_timeout:
        _raise_inactivity_timeout(agent, job_name, _cron_inactivity_limit)

    if not isinstance(result, dict):
        raise RuntimeError(
            f"agent.run_conversation returned {type(result).__name__} instead of dict: {result!r}"
        )
    return result


def _final_response_from_result(result: dict, job_id: str, job_name: str, AIAgent) -> str:
    """Deliverable final response from a ``run_conversation`` result. Raises RuntimeError on
    `failed=True`/`completed=False`: the error text may sit in `final_response` and would otherwise
    be delivered as the reply with the job marked ok."""
    # If the agent itself reported failure (e.g. all retries exhausted on API errors, model abort, mid-run
    # interrupt), do not silently mark the job as successful. run_agent populates
    # `failed=True`/`completed=False` on these paths and may put the error into `final_response`, which
    # would otherwise be delivered as if it were the agent's reply and the job's `last_status` set to "ok".
    # Raise so the except handler below builds the proper failure tuple. (issue #17855)
    turn_exit_reason = str(result.get("turn_exit_reason") or "")
    final_response_text = (result.get("final_response") or "").strip()
    max_iteration_summary = is_max_iteration_handoff(result)
    if result.get("failed") is True or (result.get("completed") is False and not max_iteration_summary):
        raise RuntimeError(result.get("error") or final_response_text or "agent reported failure")
    if max_iteration_summary:
        logger.warning(
            "Job '%s' reached the iteration limit but produced a final fallback response; "
            "delivering the response instead of failing the cron run",
            job_name)

    final_response = result.get("final_response", "") or ""
    # Repair model-mangled computer_use media paths before delivery (fail-open, as in gateway).
    if final_response:
        from gateway.media_repair import repair_explicit_computer_use_media_paths

        final_response = repair_explicit_computer_use_media_paths(
            final_response, result.get("messages", []))
    if final_response.strip() == "(No response generated)":
        final_response = ""
    # The "⚠️ No reply" turn-completion explainer would be delivered as a cron warning; detect it
    # via the same formatter and treat as empty so cron stays silent on abnormal empty turns.
    if final_response.strip() and turn_exit_reason:
        # Render every persistence-cause variant or cause-refined text slips through.
        _explainer_variants = []
        try:
            from persistence.core.errors import PERSISTENCE_ERROR_CAUSES as _causes
        except Exception:
            _causes = ("locked", "disk", "unknown")
        # The finalizer fills the model name into the explainer; render with the same name (and
        # the bare form) or the comparison below misses and the warning is delivered.
        _model = str(result.get("model") or "")
        for _cause in (None, *_causes):
            for _kwargs in ({"model": _model}, {}):
                try:
                    _variant = AIAgent._format_turn_completion_explanation(turn_exit_reason, _cause, **_kwargs)
                except TypeError:
                    try:
                        _variant = AIAgent._format_turn_completion_explanation(turn_exit_reason)
                    except Exception:
                        _variant = ""
                except Exception:
                    _variant = ""
                if _variant:
                    _explainer_variants.append(_variant.strip())
        if final_response.strip() in _explainer_variants:
            logger.info(
                "Job '%s': abnormal empty turn (%s) — suppressing explainer for cron delivery",
                job_id, turn_exit_reason)
            final_response = ""
    return final_response


def _finalize_cron_session(session_db, agent, job_id: str, job_name: str, cron_session_id: str,
                           workdir: Optional[str] = None) -> None:
    """Title, classify, end and release the cron session after the agent turn has returned. ``session_db`` is
    the run's storage interface handle; the row writes go through its repositories."""
    # Bound every DB op so storage failure cannot hold the dispatch guard.
    _session_db = _BoundedCronSessionDB(session_db, job_id)
    _sessions = _session_db.beside(getattr(session_db, "sessions", None))
    _lineage = _session_db.beside(getattr(session_db, "lineage", None))
    # Compression may have rotated the run onto a continuation: finalize that, not the stale cron
    # id. The stored lineage is authoritative; agent.session_id is only a fail-safe.
    _final_cron_session_id = cron_session_id
    try:
        _compression_tip = _lineage.tip(cron_session_id)
        if _compression_tip:
            _final_cron_session_id = _compression_tip
    except (Exception, KeyboardInterrupt) as e:
        with contextlib.suppress((Exception, KeyboardInterrupt)):
            _agent_session_id = getattr(agent, "session_id", None)
            # CLI (single-process) path: the approval contextvar is only bound during gateway/TUI turns and
            # HERMES_SESSION_KEY is not in the CLI environment, so the key resolves empty here. Since #64240
            # the CLI drains completions through a positive-ownership filter keyed on the durable
            # AIAgent.session_id — an empty session_key would fail closed and the CLI could never claim its
            # own completions, while a restored foreign event with an empty key could leak into any
            # unfiltered consumer (#64484). Stamp the parent's durable session id instead; compression
            # rotations are handled on the drain side via resolve_resume_session_id lineage resolution.
            if _agent_session_id:
                _final_cron_session_id = _agent_session_id
        logger.debug("Job '%s': failed to resolve cron compression tip: %s", job_id, e)
    # Title must persist BEFORE end_session()/close(). Run-time suffix keeps it unique against the
    # sessions.title index; the fallbacks below guarantee a non-blank title.
    try:
        # Title the cron session from the job (name -> id) and PERSIST it BEFORE end_session()/close() tear
        # the connection down, so the close can never run over an in-flight title write (#50536).
        _title_base = " ".join(job_name.split())[:60].strip() or f"cron {job_id}"
        _cron_title = f"{_title_base} · {safe_strftime(_hermes_now(), '%b %d %H:%M')}"
        if not _set_cron_session_title(_sessions, _final_cron_session_id, _cron_title):
            _set_cron_session_title(_sessions, _final_cron_session_id, f"cron {job_id}")
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': failed to set cron session title: %s", job_id, e)
        # Never leave the session untitled.
        # Try the next free title in the lineage, then a bare id-stamped title. See #50535.
        for _fallback in (
            getattr(_sessions, "next_title_in_lineage", lambda b: b)(f"cron {job_id}"),
            f"cron {job_id} {_final_cron_session_id[-6:]}"):
            try:
                if _set_cron_session_title(_sessions, _final_cron_session_id, _fallback):
                    break
            except (Exception, KeyboardInterrupt):
                continue
    # Book cron_complete only when the last row is a real assistant reply ([SILENT] counts). Only a
    # POSITIVELY recognized bad status downgrades (keep tuple in sync with
    # lifecycle_statuses); unknown values / probe failures fail OPEN.
    # Verified completion booking (#93820): the run may only be recorded as cron_complete when the session's
    # LAST message row is a real assistant reply — a plain answer or the [SILENT] sentinel (both are
    # assistant-text rows, so both classify as 'complete'). A turn that died after a tool call,
    # mid-API-wait, or without any assistant text leaves the last row as a tool result / pending call / user
    # prompt and must not surface as a healthy run. lifecycle_statuses is the existing cost-bounded
    # classifier for exactly this shape. Only a POSITIVELY recognized pathological status (see
    # SessionLifecycleStatus — keep the tuple below in sync when it grows) downgrades the booking: an unknown value (newer classifier shape, test doubles) keeps the
    # historical reason, and so does a failed probe — the booking itself is FAIL-OPEN on probe errors,
    # because classification is best-effort metadata and must not mislabel a healthy run.
    _end_reason = "cron_complete"
    try:
        _status = _sessions.lifecycle_statuses([_final_cron_session_id]).get(_final_cron_session_id)
        _lifecycle = _status.value if _status is not None else None
        if _lifecycle in ("interrupted", "error", "empty"):
            _end_reason = "cron_incomplete_no_output"
            logger.warning(
                "Job '%s': session ended without a final assistant "
                "message (lifecycle=%s) — booking run as %s",
                job_id, _lifecycle, _end_reason)
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': session lifecycle classification failed: %s", job_id, e)
    # Stamp the job's workdir on the row BEFORE end_session (title-write ordering, #50536): the
    # sidebar groups by cwd prefix and nothing else writes a cron row's cwd (#108205).
    if workdir:
        try:
            _sessions.update_cwd(_final_cron_session_id, workdir)
        except (Exception, KeyboardInterrupt) as e:
            logger.debug("Job '%s': failed to stamp workdir on session row: %s", job_id, e, exc_info=True)
    try:
        _sessions.end(_final_cron_session_id, _end_reason)
        # The scheduler owns cron-session finalization. AIAgent.close() also finalizes owned session rows by
        # default; once the run's handle is closed, that second end would reach the just-closed
        # store (#94736). The reason is durably booked, so disarm only the agent's
        # redundant row-finalization; its resource teardown still runs in _teardown_cron_agent.
        if agent is not None:
            agent._end_session_on_close = False
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': failed to end session: %s", job_id, e)
    try:
        _session_db.close()
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': failed to close SQLite session store: %s", job_id, e)


def _normalize_newlines(text: str) -> str:
    """CRLF/CR -> LF, matching what text-mode reads of the archive return."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _run_doc_header(
    job: dict, title: str, job_id: str, prompt: str, *, gate_line: str = "", ledger: str = "",
    prompt_stamp: str = "",
) -> str:
    """Header of the persisted run document (title, ids, schedule, prompt).

    ``ledger`` (the scheduler's fact-write read-back) goes ABOVE the prompt, not at the end. It was
    put there so context_from, which fed a downstream job the first 8000 chars of this file, could
    not truncate it away. Since the 2026-10-19 upstream merge context_from injects only the framed
    response body (cron/scheduler_prompt.py ``_archive_answer``), so the ledger no longer reaches a
    context_from consumer at all (no job uses context_from today). Its readers now open this file
    directly: the morning-briefing manifest lifts the ``Prose check`` line from it."""
    return (
        f"# Cron Job: {title}\n\n"
        f"**Job ID:** {job_id}\n"
        f"**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"**Schedule:** {job.get('schedule_display', 'N/A')}{gate_line}\n"
        f"{ledger}\n"
        f"{prompt_stamp}{_PROMPT_HEADING}{prompt}{_PROMPT_SEPARATOR}"
    )


_RunResult = tuple[bool, str, str, Optional[str]]


def _prepare_job_prompt(
    job: dict, job_id: str, job_name: str, extra_prompt: Optional[str], cancel_event,
) -> tuple[Optional[_RunResult], Optional[str]]:
    """Run every pre-agent gate and build the prompt. Returns ``(early_result, prompt)``: an early
    result short-circuits ``run_job`` (no_agent job, empty payload, monitor gate, wake gate,
    injection block, empty prompt); otherwise ``prompt`` is set."""
    # Fail closed on a corrupt config.yaml: defaults would let auto-detection bill a provider the
    # user never chose. no_agent jobs are exempt. Escape hatch: HERMES_IGNORE_USER_CONFIG=1.
    if not job.get("no_agent"):
        from hermes_cli.config import InvalidUserConfigError, require_parseable_user_config

        try:
            require_parseable_user_config()
        except InvalidUserConfigError as exc:
            logger.error("Job '%s': refusing to run — %s", job_id, exc)
            return (False, f"# Cron Job: {job_name}\n\nError: {exc}\n", "", str(exc)), None

    # no_agent short-circuits BEFORE importing run_agent / opening the store.
    if job.get("no_agent"):
        return _run_no_agent_job(job, job_id, job_name, cancel_event), None

    # Legacy / hand-edited job with nothing to run: pause it instead of waking the LLM every fire.
    from cron.jobs import EMPTY_PAYLOAD_ERROR, job_payload_is_empty

    if job_payload_is_empty(job):
        return _block_and_pause_job(job_id, job_name, EMPTY_PAYLOAD_ERROR), None

    _early, extra_prompt, monitor_context = _apply_monitor_gate(job, job_id, job_name, extra_prompt)
    if _early is not None:
        return _early, None

    # Wake-gate: run the pre-check script BEFORE building the prompt; its result is passed into
    # _build_job_prompt so the script runs only once.
    # NOTE: the SQLite session store used to be initialized here, BEFORE the wake-gate and prompt-validation
    # early returns below. Every gated run (``wakeAgent: false``, blocked prompt) opened state.db and
    # returned without reaching the finally that closes it, relying on GC to release the handle. Init now
    # happens inside the main try, right before the agent is constructed — after every early-return path
    # (#96290).
    prerun_script = None
    script_path = job.get("script")
    if script_path:
        prerun_script = _run_job_script_with_claim_heartbeat(
            job,
            script_path,
            workdir=_resolve_job_workdir(job, job_id),
            cancel_event=cancel_event,
        )
        _ran_ok, _script_output = prerun_script
        if _ran_ok and not _parse_wake_gate(_script_output):
            logger.info("Job '%s' (ID: %s): wakeAgent=false, skipping agent run", job_name, job_id)
            note_cron_skipped(job)
            silent_doc = (
                f"# Cron Job: {job_name}\n\n"
                f"**Job ID:** {job_id}\n"
                f"**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                "Script gate returned `wakeAgent=false` — agent skipped.\n"
            )
            return (True, silent_doc, SILENT_MARKER, None), None

    try:
        prompt = _build_job_prompt(
            job, prerun_script=prerun_script, extra_prompt=extra_prompt,
            runtime_data_prompt=monitor_context,
        )
    except Exception as block_exc:
        if not _is_cron_prompt_injection_block(block_exc):
            raise
        # Injection scanner tripped: refuse this tick and tell the operator WHY.
        logger.warning(
            "Job '%s' (ID: %s): blocked by prompt-injection scanner — %s", job_name, job_id, block_exc,
        )
        source = getattr(block_exc, "scanner_source", None) or _prompt_injection_block_sources(
            job, extra_prompt=extra_prompt, prerun_script=prerun_script,
            runtime_data_prompt=monitor_context,
        )
        blocked_doc = (
            f"# Cron Job: {job_name}\n\n"
            f"**Job ID:** {job_id}\n"
            f"**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"**Status:** BLOCKED\n\n"
            "The cron injection scanner blocked the assembled prompt before the agent ran.\n\n"
            f"**Scanner source:** {source}.\n"
            "No matched text is copied into this report; inspect the source component, and do not "
            "disable the scanner.\n\n"
            f"**Scanner result:** {block_exc}"
        )
        return (False, blocked_doc, "", f"{block_exc} (source: {source})"), None
    if prompt is None:
        logger.info("Job '%s': script produced no output, skipping AI call.", job_name)
        note_cron_skipped(job)
        return (True, "", SILENT_MARKER, None), None
    return None, prompt


_CRON_DELIVERY_VARS = (
    "HERMES_CRON_AUTO_DELIVER_PLATFORM",
    "HERMES_CRON_AUTO_DELIVER_CHAT_ID",
    "HERMES_CRON_AUTO_DELIVER_THREAD_ID")


class _CronRunScope:
    """Per-run ContextVar / tool-cwd scope for ``run_job`` (ContextVars, not os.environ, so
    parallel jobs don't clobber each other). Construct before the try, ``enter()`` as its first
    statement, ``exit()`` in the finally — every setter here has a matching reset there.

    HERMES_SESSION_* are deliberately NOT seeded from job["origin"]: it is delivery metadata, not
    a sender, and terminal/tts/skills/send_message tools would act as if the origin user were
    driving the agent. Delivery reads job["origin"] / HERMES_CRON_AUTO_DELIVER_* directly.
    """

    def __init__(self, job: dict, job_id: str, execution_id: Optional[str]):
        from gateway.session_context import set_session_vars, _VAR_MAP, CRON_FACT_STORE_READ_ONLY
        from tools.terminal_tool import record_session_cwd

        self._var_map = _VAR_MAP
        # Resolve workdir BEFORE set_session_vars so it owns the _SESSION_CWD set/clear.
        self.workdir = _resolve_job_workdir(job, job_id)
        self._ctx_tokens = set_session_vars(
            platform="",
            chat_id="",
            chat_name="",
            # Cron can't receive completions after its turn; async delegation output could
            # otherwise route to an unrelated chat via the ambient session key => inline delegation.
            # We clear the HERMES_SESSION_* routing keys just below, so an async delegation's completion
            # event carries session_key="" — _enrich_async_delegation_routing cannot resolve it and
            # _inject_watch_notification drops it ("no routing metadata"). And by the time a child finishes,
            # run_job has already shipped the job's final response via _deliver_result; there is no turn
            # left to re-enter. (Worse, get_current_session_key() can fall back to the ambient os.environ
            # HERMES_SESSION_KEY, which risks routing a cron subagent's output into an unrelated user chat.)
            # Declaring the channel stateless routes delegate_task to its existing inline/synchronous path,
            # so results return within the job's own turn. See declare_stateless_channel(). Upstream:
            # #53027, #63142.
            async_delivery=False,
            cwd=self.workdir or "",
        )
        for name in _CRON_DELIVERY_VARS:
            _VAR_MAP[name].set("")
        # Workdir binds to the per-run task id (tool-layer cwd authority) instead of mutating
        # global TERMINAL_CWD; _SESSION_CWD above remains the prompt/context-file authority.
        self.task_id = f"cron:{job_id}:{execution_id or job.get('execution_id') or uuid.uuid4().hex}"
        if self.workdir:
            record_session_cwd(self.task_id, self.workdir)
        self._cron_session_var = _VAR_MAP["HERMES_CRON_SESSION"]
        self._cron_session_token = None
        self._non_dispatcher_token = None
        # jobs.json ``fact_store_read_only``: a READ-ONLY line in the prompt alone did not hold (2026-10-08,
        # morning-briefing added a fact), so the memory provider refuses fact writes while this is bound.
        self._fact_ro_var = CRON_FACT_STORE_READ_ONLY
        self._fact_ro = bool(job.get("fact_store_read_only"))
        self._fact_ro_token = None
        self._spend_token = None

    def enter(self) -> None:
        # Scope cron approval policy; exit() RESETS via token (pinning "" would suppress the legacy
        # os.environ fallback used by standalone entrypoints/tests).
        self._cron_session_token = self._cron_session_var.set("1")
        # Mark NOT the kanban worker: a worker's cronjob(action="run") lands here with
        # HERMES_KANBAN_TASK in env, and an unrelated job could close the worker's task. Must be a
        # ContextVar, NOT an os.environ clear (env is shared with the worker heartbeat and
        # concurrent jobs); copy_context() carries it into the agent thread.
        self._non_dispatcher_token = enter_non_dispatcher_owned_context()
        if self._fact_ro:
            self._fact_ro_token = self._fact_ro_var.set(True)
        # Each run is its own MCP spend "chat" (its approval session key is "" for every job).
        from tools.mcp_tool_costs import bind_run
        self._spend_token = bind_run(self.task_id)

    def exit(self) -> None:
        from gateway.session_context import clear_session_vars
        from tools.terminal_tool import clear_session_cwd

        clear_session_cwd(self.task_id)
        clear_session_vars(self._ctx_tokens)  # also clears _SESSION_CWD
        if self._cron_session_token is not None:
            self._cron_session_var.reset(self._cron_session_token)
        if self._non_dispatcher_token is not None:
            exit_non_dispatcher_owned_context(self._non_dispatcher_token)
        if self._fact_ro_token is not None:
            self._fact_ro_var.reset(self._fact_ro_token)
        if self._spend_token is not None:
            from tools.mcp_tool_costs import unbind_run
            unbind_run(self._spend_token)
        for name in _CRON_DELIVERY_VARS:
            self._var_map[name].set("")


def _reload_dotenv_and_publish_delivery_target(job: dict) -> None:
    """Re-read .env for this run and publish the auto-deliver target into the session ContextVars."""
    # Reset the secret-source cache FIRST or a Bitwarden/BSM-backed secret is never re-resolved
    # (only the placeholder reloads -> 401s).
    from hermes_cli.env_loader import load_hermes_dotenv, reset_secret_source_cache
    from gateway.session_context import _VAR_MAP

    reset_secret_source_cache(_get_hermes_home())
    load_hermes_dotenv(hermes_home=_get_hermes_home())

    delivery_target = _resolve_delivery_target(job)
    if delivery_target:
        _VAR_MAP["HERMES_CRON_AUTO_DELIVER_PLATFORM"].set(delivery_target["platform"])
        _VAR_MAP["HERMES_CRON_AUTO_DELIVER_CHAT_ID"].set(str(delivery_target["chat_id"]))
        _VAR_MAP["HERMES_CRON_AUTO_DELIVER_THREAD_ID"].set(
            "" if delivery_target.get("thread_id") is None else str(delivery_target["thread_id"])
        )


@dataclass
class _CronAgentSetup:
    """Everything ``AIAgent(...)`` needs that is resolved from job + config (or a preflight block)."""
    blocked: Optional[_RunResult] = None
    model: str = ""
    runtime: dict = None
    prefill_messages: Any = None
    max_iterations: Any = None
    reasoning_config: Any = None
    fallback_model: Any = None
    credential_pool: Any = None
    fallback_notice: Optional[str] = None


def _resolve_cron_agent_setup(job: dict, job_id: str, job_name: str, jc) -> _CronAgentSetup:
    """Resolve model/runtime/reasoning/pool for the run, in the original gate order: exfil guard ->
    preflight (may block) -> runtime (+ fallback chain) -> credential pool -> MCP."""
    _cfg = jc.cfg
    setup = _CronAgentSetup(model=jc.model)
    setup.prefill_messages = _load_prefill_messages(_cfg, job_id)

    # resolve_turn_limit() honors none/unlimited (sys.maxsize) and explicit 0 / null.
    from hermes_cli.config import resolve_turn_limit as _resolve_turn_limit
    _mt = _cfg.get("agent", {}).get("max_turns")
    if _mt is None:
        _mt = _cfg.get("max_turns")
    setup.max_iterations = _resolve_turn_limit(_mt)

    # Runtime backstop (CWE-200/522): fail closed BEFORE resolution on a provider/base_url pair
    # that would ship a stored credential off-host; hand-written jobs bypass create-time checks.
    _guard_job_credential_exfil(job)

    setup.blocked = _preflight_or_block(job, job_id, job_name, _cfg)
    if setup.blocked is not None:
        return setup

    setup.runtime, setup.model = _resolve_job_runtime(job, job_id, jc)
    setup.fallback_notice = setup.runtime.pop("_fallback_notice", None)
    setup.reasoning_config = _resolve_job_reasoning_config(
        job, _cfg if isinstance(_cfg, dict) else {}, str(setup.model)
    )
    # Mid-run provider ladder: same rule as resolution above, so a pinned job cannot be swapped
    # onto the global chain by a 5xx/429 either.
    setup.fallback_model = _job_fallback_chain(job, _cfg)
    setup.credential_pool = _load_credential_pool(setup.runtime, job_id)
    # MCP servers must be registered before AIAgent is constructed.
    _init_cron_mcp_tools(job_id)
    # Only now can a requested MCP toolset be judged: its alias is process-global but its tools live
    # in this profile's registry overlay, and quiet_mode hides the empty resolution (#109050).
    if _cron_preflight_enabled(_cfg):
        _mcp_reason = _empty_requested_mcp_toolsets(job, _cfg)
        if _mcp_reason:
            setup.blocked = _blocked_config_result(job_id, job_name, _mcp_reason)
    return setup


def _construct_cron_agent(AIAgent, job: dict, _cfg: dict, setup: _CronAgentSetup, *, workdir, session_id, session_db, persistence=None):
    runtime = setup.runtime
    pr = _cfg.get("provider_routing") or {}
    return AIAgent(
        model=setup.model,
        api_key=runtime.get("api_key"),
        base_url=runtime.get("base_url"),
        provider=runtime.get("provider"),
        requested_provider=runtime.get("requested_provider"),
        api_mode=runtime.get("api_mode"),
        request_overrides=runtime.get("request_overrides"),
        acp_command=runtime.get("command"),
        acp_args=runtime.get("args"),
        max_iterations=setup.max_iterations,
        reasoning_config=setup.reasoning_config,
        prefill_messages=setup.prefill_messages,
        fallback_model=setup.fallback_model,
        credential_pool=setup.credential_pool,
        providers_allowed=pr.get("only"),
        providers_ignored=pr.get("ignore"),
        providers_order=pr.get("order"),
        provider_sort=pr.get("sort"),
        openrouter_min_coding_score=(_cfg.get("openrouter") or {}).get("min_coding_score"),
        enabled_toolsets=_resolve_cron_enabled_toolsets(job, _cfg),
        disabled_toolsets=_resolve_cron_disabled_toolsets(_cfg),
        quiet_mode=True,
        # Project context files only with a configured workdir; SOUL.md always.
        skip_context_files=not bool(workdir),
        load_soul_identity=True,
        # FORK DIVERGENCE (re-asserted at every upstream sync). Upstream ships skip_memory=False so
        # cron jobs "benefit from (and can update) the user's persistent memory". This fork keeps
        # True: here MEMORY.md is a RENDERED VIEW, rebuilt from category="memory-entry" facts by
        # scripts/render-memory-md.py, by contract "the only writer of the file" — five separate
        # raw-file-edit failure modes landed in two weeks before that contract. The memory TOOLSET
        # stays enabled (fact_store/fact_feedback are how cron writes); only the built-in
        # file-backed memory() is withheld, and the cron prompts tell the model to move on.
        skip_memory=True,
        skip_background_review=True,  # Cron has no human-in-the-loop need for skill/memory review forks (~30K tok/event)
        platform="cron",
        session_id=session_id,
        session_db=session_db, persistence=persistence,
    )


class _FireAudit:
    """One usage_audit.jsonl line per fire (created once the agent exists; fire id + start clock)."""

    def __init__(self, job: dict, job_id: str, model: str):
        self.job, self.job_id, self.model = job, job_id, model
        self.fire_id = uuid.uuid4().hex
        self.t_start = time.monotonic()

    def write(self, result: dict, error: Optional[str]) -> None:
        _write_usage_audit({
            "ts": _utcnow_iso_ms(),
            "job_id": self.job_id,
            "fire_id": self.fire_id,
            "prompt_tokens": result.get("prompt_tokens"),
            "completion_tokens": result.get("completion_tokens"),
            "total_tokens": result.get("total_tokens"),
            "response_silent": bool(result.get("response_silent")),
            "deliver_target": self.job.get("deliver"),
            "model": self.model or None,
            "duration_ms": int((time.monotonic() - self.t_start) * 1000),
            "error": error})



def _memory_md_snapshot() -> Optional[dict]:
    """Size + sha1 of the always-in-context MEMORY.md, or None if unreadable.

    Taken by ``run_job`` right after the session id is minted, and compared against a second
    snapshot at report time by ``_fact_write_ledger`` — the file's tripwire. MEMORY.md may only
    change when the render-memory job materializes it from the store's ``memory-entry`` facts;
    an agent-side edit showing up in any job's ledger line is a violation. Fail-soft.
    """
    try:
        import hashlib
        from hermes_constants import get_hermes_home  # in-function on purpose: tests re-point the constants module

        path = get_hermes_home() / "memories" / "MEMORY.md"
        if not path.exists():
            return None
        raw = path.read_bytes()
        return {"size": len(raw), "sha1": hashlib.sha1(raw).hexdigest()[:12]}
    except Exception:
        logger.debug("MEMORY.md snapshot unavailable", exc_info=True)
        return None


# Write verbs only. Descriptive verbs (retired, superseded, answered, closed, marked) name facts a
# report merely describes — the 10-04/10-05 replay flagged dream's "Retired entries: fids …" list and
# retrieval-audit's "fid 2401 superseded" as phantom writes — so they are not claims here.
_PROSE_CLAIM_VERBS = (
    r"stored|wrote|written|created|added|queued|re-?queued|promoted|demoted|removed|deleted|"
    r"merged|updated|boosted|bumped|enriched"
)
# Atomic: the two \s* can share one space two ways, so a failing line of "fid N, fid N, …" backtracked
# 2^n ways in the arrow rule (0.75 s at 20 items, more than 5 s at 24; 2026-11-27 review). A digit always
# follows the token, so it never has to give whitespace back.
_PROSE_FID_TOKEN = r"(?>(?:fids?|fact_ids?|facts?)\s*[=:#]?\s*)"
# an id list: "3323/3324", "871, 872, 893", "fid 893 and fid 892" — every number inside it is a claim
# (?!\d|-\d): a number that continues as a date ("2026-10-05") or a range ("4430-4438") is never an id,
# and neither are its leading digits: with (?!-\d) alone \d{1,6} backed off one digit, so the range was read
# as fid 443 and the date as fid 202 (2026-11-10 session-distill, cron review #269).
_PROSE_ID_LIST = r"\d{1,6}(?!\d|-\d)(?:\s*(?:[,/]|and|&)\s*(?>(?:fids?|fact_ids?|facts?)\s*[=:#]?\s*)?\d{1,6}(?!\d|-\d))*"
# a bare list (no fid token) must look like fids: 3+ digits, so "open-question 6 → 5" is a count, not a claim
_PROSE_BARE_LIST = r"\d{3,6}(?!\d|-\d)(?:\s*[,/]\s*\d{3,6}(?!\d|-\d))*"
# "stored fid=3325", "Demoted predecessor fid=3273", "removed fid 893 and fid 892": verb, a short digit-free
# gap, a fid token — "FACTS PROMOTED (2): fids 901, 902" included. (A 60-char gap matched "created facts …
# I noticed fid 626" on a real report; 25 chars does not.) "already stored as fid 1335" / "previously
# created fid N" point at an existing fact, not a write (2026-10-08 doc-paper-ingest), so not a claim; nor does
# "self-stored as fids 4413, 4414", which names the facts a distilled session wrote itself (2026-11-10, #269).
# The gap never crosses a double quote: '"… branches are removed" not stated by cited fids 3631'
# (2026-10-14 memory-verify) quoted a fact's wording, and the verb belongs to the quotation.
# A verb right after "in" describes facts ("Already well-captured in stored facts (fids 755, 817)",
# 2026-10-16 doc-paper-ingest), and a negation in the gap denies the write ("Lessons stored: None new —
# fid 3257", 2026-10-05 daily-review): neither is a claim (cron review #168).
# A verb right before a noun and "of" describes something derived from the fact: "promoted copy of fid
# 3464" (2026-10-18 consolidate, cron review #173) names what 3472 was copied FROM, and the only write
# to 3464 that night was another job's. Only derivation nouns count (2026-10-23 review): any other noun
# is the fact or part of it, so "bumped trust of fid 3464", "Bumped confidence of fid 3990", "Updated
# both of fids 3990 and 3991" and "Merged duplicates of fid 3990" stay claims.
# A negation right before the verb denies it like one in the gap: "no stored fact answers it; fid 3832
# confirms …" (2026-10-23 consolidate-synthesize, cron review #198) read 3832, not a write that night.
# A zero count as the first word after the verb denies it the same way: "**Open questions queued:** 0 new
# (fid 5656 covers the remaining gap …)" (2026-12-20 consolidate-synthesize, cron review #337; 5656 was
# daily-review's write that night). "05" and "0,5" are not a zero count ("0.5" never reaches a fid: the
# gap stops at a period), so "stored 05 papers as fid 3741" stays a claim. A verb whose object opens with
# a bare 0 ("bumped 0 → 1 on fid 3990") now reads as no write; a count named first ("bumped helpful 0 → 1
# on fid 3990") is still a claim.
# A negation denies the verb only as the first word after it ("stored:** None new — fid 3257",
# "removed nothing; fid 3631"): inside an aside it qualifies the write instead, so "Stored (no
# duplicate) fid 3990" and "Created, not merged, fid 3990" stay claims (2026-10-23 review).
# "against stored facts; fid 3832", "covered by stored fid 3832" and "originally created fid 3832" use
# the verb as an adjective for an existing fact, like "already"/"previously" (2026-10-23 review).
# The gap never crosses a reference phrase that names a fid: "Updated both to reference fid 3936" (2026-10-25
# consolidate-synthesize, cron review #215) updated 4005 and 4006, and 3936 is what they now point at.
# The ids BEFORE the phrase are the update's objects and stay claims, with or without a fid token:
# "Updated fid 3936 to reference fid 4005" and "Updated 3936 to reference fid 4005" both claim 3936.
_PROSE_DERIVED_NOUNS = r"(?:cop(?:y|ies)|versions?|summar(?:y|ies)|digests?|synthes[ie]s|paraphrases?|rewrites?|excerpts?)"
_PROSE_REFERENCE = r"(?<![\w-])(?:to\s+(?:reference|cite|point\s+(?:at|to))|referencing|citing|pointing\s+(?:at|to))\b"
# "queued as fid=5176", "queued under fid=5176", "tracked by fid=1161", "tracked to fid=1161": a fid written
# with an explicit separator and introduced by a cross-reference word ("as"/"by"/"under"/"with"/"to"/"at")
# is a POINTER to a fact that already exists, not a write this run made (2026-12-03 daily-review, cron
# review: 5176 was an open question an earlier run created, the same sentence opens "No new open questions",
# and the report's own fact table names only 5209/1208). Only the =/:/# token is a pointer; the plain form
# stays a claim — "The earlier paper is stored as fid 1335" (2026-10-08 doc-paper-ingest) and "queued under
# fid 5176" with no separator.
_PROSE_FID_POINTER = r"(?<![\w-])(?:as|by|under|with|to|at)\s+(?:fids?|fact_ids?|facts?)\s*[=:#]"
# "merged to main", "merged into pds": a verb followed by a branch name is a git merge, not a store write.
# "GRACE-Spline gapfill (merged to main, fid 4446)" (2026-11-06 consolidate-synthesize, cron review #260)
# repeated a fact's title and was read as the claim "merged 4446". "merged into fid 4446" stays a claim.
_PROSE_BRANCHES = r"(?:main|master|trunk|pds|dev|develop|upstream|origin)"
_PROSE_CLAIM_BEFORE = re.compile(
    rf"(?<!already[\s-])(?<!previously[\s-])(?<!originally[\s-])(?<!self-)(?<!\bin\s)(?<!\bby\s)(?<!\bagainst\s)"
    rf"(?<!\bno\s)(?<!\bnone\s)(?<!\bnot\s)(?<!\bnever\s)"
    rf"\b(?P<verb>{_PROSE_CLAIM_VERBS})\b"
    rf"(?!\s+{_PROSE_DERIVED_NOUNS}\s+of\b)"
    rf"(?!\s+(?:to|into|onto)\s+{_PROSE_BRANCHES}\b)"
    rf"(?![\s:*_—–-]*(?:(?:none|no|nothing|not|zero)\b|0(?![\w.,])))"
    rf"(?:(?!{_PROSE_REFERENCE}\s+(?:{_PROSE_FID_TOKEN})?\d)(?!{_PROSE_FID_POINTER})[^.\n\"“”]){{0,25}}?"
    rf"(?:{_PROSE_FID_TOKEN}(?P<ids>{_PROSE_ID_LIST})"
    rf"|(?<![\w./-])(?P<bare>\d{{3,6}}(?!\d|-\d)(?:\s*(?:[,/]|and|&)\s*\d{{3,6}}(?!\d|-\d))*)(?=\s+{_PROSE_REFERENCE}))",
    re.IGNORECASE)
# A clause whose subject denies any writes ("No lessons stored today — fid 1208", "None added — fid 4416",
# "No new questions queued — fid 1234") negates the verb (2026-11-18 review #276). The clause opens at
# a line start (with optional bullet) or after punctuation (; : . ! ? — – \n |) and starts with a negation
# (no, none, zero, never, not) followed by up to 3 words before the claim verb.
_PROSE_NEGATED_CLAUSE = re.compile(
    rf"(?:^[ \t]*(?:(?:[-*+]|\d{{1,2}}[.)])[ \t]+)?|[;:.!?—–\n|][ \t]*)"
    rf"\b(?:no|none|zero|never|not)\b"
    rf"(?:[ \t]+\w+){{0,3}}[ \t]+"
    rf"\b(?P<neg_verb>{_PROSE_CLAIM_VERBS})\b",
    re.IGNORECASE | re.MULTILINE)
# A clause whose subject is another session, named by its trace or session id, narrates that session's
# write: "corpus-build (3f2a9c1d7b04) recovered from the approval block and stored fact 3997" (2026-10-25
# weekly-trace-mining, cron review #215; fid 3997 was written on 10-23). Only the subject position
# counts: the id opens the clause (a line start, a bullet, or after ; : . ! ?) as "name (hexid)" or
# "trace|session hexid", and the clause ends at the next , ; : . ! ? dash (also a spaced "-"), arrow,
# parenthesis, pipe or quotation, or at a first-person word or "then"/"so".
# So "Checked corpus-build (3f2a9c1d7b04) and stored fact 4100", "corpus-build (3f2a9c1d7b04) failed and I stored fact 4100" and "trace 3f2a9c1d7b04: stored fact 4100" stay claims.
# A verb claim is dropped only when the whole match, verb to id, sits inside such a clause. A hex id
# is 12+ hex chars (a trace-archive prefix; short commit hashes are 8-10) with a letter and a digit, so
# no English word, commit hash or fid is one. Whether the fid existed before the
# run is no signal: "bumped fid 3316" (2026-10-06) named an old fact the run never touched.
_PROSE_HEX_ID = r"(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{12,64}\b"
_PROSE_OTHER_SESSION = re.compile(
    rf"(?:^[ \t]*(?:(?:[-*+]|\d{{1,2}}[.)])[ \t]+)?|[;:.!?][ \t]+)"
    rf"(?:[\w./-]+[ \t]+\({_PROSE_HEX_ID}\)|[Tt]race[ \t]+{_PROSE_HEX_ID}|[Ss]ession[ \t]+{_PROSE_HEX_ID})"
    r"(?:(?!\b(?:I|[Ww]e|[Mm]e|[Mm]y|[Oo]ur|[Tt]hen|[Ss]o)\b|[ \t]-[ \t])[^,;:.!?—–→>()|\"“”\n])*", re.MULTILINE)
# A subject that attributes the write to another session or run names that session's work, not this
# run's: "already resolved earlier by the session that created fid 5237" (2026-12-04 consolidate-synthesize,
# cron review; fid 5237 was created three hours before the run by an opencode session) was read as the
# claim "created 5237". The span starts at "session|run|job|pass that|which [adverb] <verb>" and ends at the
# same stops as the hex-id clause (a first-person word, "then", "so", punctuation), so "the run that created
# fid 5237 and I stored fid 5238" still claims 5238. A bare "created 5237" and "this run that created ..."
# stay claims. The wording cannot tell a third-person self-reference ("the run that created fid 5244" in
# the run's own report) from another run's write, so such a self-reference now passes unchecked.
_PROSE_ATTRIBUTED_SESSION = re.compile(
    rf"(?<!\bthis\s)\b(?:session|run|job|pass)[ \t]+(?:that|which)[ \t]+(?:(?:\w+ly|first|also)[ \t]+)?(?=(?:{_PROSE_CLAIM_VERBS})\b)"
    r"(?:(?!\b(?:I|[Ww]e|[Mm]e|[Mm]y|[Oo]ur|[Tt]hen|[Ss]o)\b|[ \t]-[ \t])[^,;:.!?—–→>()|\"“”\n])*", re.IGNORECASE)
# A double-quoted span on one line is a quotation of some other text (a fact, a note, a log line), so
# a claim verb inside it states nothing this run did. Emptied before every claim rule runs ("" stays,
# so a verb BEFORE the quotation still cannot reach a fid after it); capped at 300 chars and one line so
# a lone " (inches, a typo) cannot hide the rest of a report. The "named" test reads the original text.
_PROSE_QUOTED = re.compile(r"\"[^\"\n]{1,300}\"|“[^“”\n]{1,300}”")
# A bracketed fid marker names a fact as a TAG, not a write: dream-and-promote's own prompt defines
# "[promoted fid=N]" for the entry it writes into MEMORY.md, and its report read one back out of the
# file — "was in MEMORY.md with `[promoted fid=956]` marker but missing the promoted tag" (2026-12-02,
# cron review) — which the verb rule read as the claim "promoted 956"; that run wrote 5181/5182 and
# updated 968, 2829, 3179. Emptied like a quotation ("" still stops a verb's gap), and only a short
# single-line bracket carrying a fid token, so a markdown link's text and a plain [aside] are untouched.
_PROSE_BRACKET_TAG = re.compile(
    r"\[[^\[\]\n]{0,60}?\bfids?\s*[=:#]?\s*\d{1,6}[^\[\]\n]{0,40}?\]", re.IGNORECASE)
# A number right after a math operator is a value, not a fid: "N=128→0.361" (2026-10-14 memory-verify)
# quoted a degree sweep and was read as the claim "→ 128". Not < or >: the ">" of a "->" arrow, or a
# "> " blockquote, may stand right before a real id.
_PROSE_NOT_AFTER_OPERATOR = r"(?<![=≈~≤≥±×])(?<![=≈~≤≥±×]\s)"
# "Retired: 3275, 3276", "Designed: 3328": verb, colon, bare ids
_PROSE_CLAIM_COLON = re.compile(
    rf"\b(?P<verb>{_PROSE_CLAIM_VERBS})\s*:\s*(?P<ids>{_PROSE_BARE_LIST})(?![\d.])", re.IGNORECASE)
# What an arrow claim points AT: an id or a number (a merge, a promotion, a trust value) or a verdict,
# status or category word. "fid 3507 → <a project name>" (2026-10-10 dream) traced where an idea came from
# (cron review #166). A bare number (no fid token, no "trust") must look like an id — 3+ digits — or be a
# decimal, or the arrow is a measurement: "Flicker 194→2 / 249→2 pairs, max jump 6.5→1.9 dex"
# (2026-11-13 memory-verify, a frame-fix note) was read as the claim "→ 194". "fid 2015 → demoted" and
# "fid 3326 → 0.55" keep a fid token, so any number is still a claim there.
_PROSE_ARROW_TARGET = (
    rf"(?:{_PROSE_FID_TOKEN}|trust\s*[=:#]?\s*)\.?\d|\d{{3,6}}(?!\d|\.\d)|\.?\d*\.\d+"
    rf"|(?:{_PROSE_CLAIM_VERBS}|researched|confirmed|refuted|"
    r"partially[- ]confirmed|inconclusive|superseded|retired|parked|resolved|designed?|archived|invalidated|"
    r"attempted(?:-once)?|blocked-local|tagged|helpful|unhelpful|substituted|memory-entry|synthesis|lesson|"
    r"project|paper|activity|open-question|hypothesis|tool|general|outage|user_pref)\b"
    # "fid 5212 → project fid 4917" (2026-12-03 dream-and-promote, cron review) is a provenance chain read
    # inside a parenthesis: the arrow names the fact the hypothesis came FROM, and its target is a fid
    # REFERENCE — a category word plus "fid N". A category word with no fid after it still reads as a
    # promotion result ("promoted 3381 → memory-entry 3391"), which stays a claim.
    rf"(?!\s+(?:fids?|fact_ids?|facts?)\s*[=:#]?\s*\d)"
)
# "3274/3275/3276 → researched", "fid 3273 -> demoted": ids right before an arrow into a write's result
# (?<!\d,): "10,542→185" is a count with a thousands separator, not the id 542 (2026-11-13 memory-verify,
# a cell-jump measurement). The lookbehind guards the START of the bare list only, so "3381, 3391 → merged"
# still claims both ids, and a fid token is unaffected ("fid 3381, 3391 → merged").
_PROSE_CLAIM_AFTER = re.compile(
    rf"(?:{_PROSE_FID_TOKEN}(?P<ids>{_PROSE_ID_LIST})|(?<![\w./-])(?<!\d,){_PROSE_NOT_AFTER_OPERATOR}(?P<bare>{_PROSE_BARE_LIST}))\s*(?P<verb>→|->)"
    rf"(?=\s*(?:{_PROSE_ARROW_TARGET}))", re.IGNORECASE)
# "3371→3375→3377": three or more ids joined by arrows trace a lineage, not a write — the 10-07
# consolidate report named such a chain while judging it "not duplicates". Blanked before the arrow
# rule runs; two ids ("promoted 3381 → memory-entry 3391") stay a claim.
_PROSE_ID_CHAIN = re.compile(
    rf"(?<![\w./-])(?:{_PROSE_FID_TOKEN})?\d{{3,6}}(?:\s*(?:→|->)\s*(?:{_PROSE_FID_TOKEN})?\d{{3,6}}){{2,}}(?![\d.])", re.IGNORECASE)
# "the audit pair (fid 3523 → fid 3524)", "superseded pairs (3125→3126, 3156→3157)": id pairs a
# lineage word introduces name which fact superseded which (2026-10-11 consolidate, cron review #166).
# Blanked before the arrow rule runs, like a chain; a bare "fid 3517 → fid 3495" merge stays a claim.
# "The OpenCode timeout chain (4071→4013/4062) was already handled" (2026-10-26 consolidate, cron review
# #218) named one correction fact and the two it corrects: "chain" is a lineage word, and the right side
# of a pair may be a "/" list. A pair may end a sentence: only a decimal ("3126.5") stops it.
# A lineage word names a relationship between existing facts (supersession, pairing, chain) rather than
# a new store write (2026-10-11 review #166). "Resolved" alone is not one: a consolidate job reports its
# OWN merges under "Contradictions resolved this run", and while every resolv* form counted as lineage
# "Resolved: fid 4600 → fid 4601" passed with an empty ledger (2026-11-20 review). Only a resolution the
# line itself dates before this run is lineage: "already resolved earlier by fid 4827", "3 items resolved
# earlier by <session>" (2026-11-19 consolidate-synthesize, cron review #278), "previously resolved". The
# word ends at "resolved" in every form, so the 25-char gap of the pair rule below is measured from
# there, as it was before. A phrase that goes on to name this run is a claim: "resolved earlier this
# run", "already resolved (this run)", "already resolved in the current run", "already resolved tonight",
# "resolved above". "This week" or "this morning" is not this run, and "resolved earlier today by
# <session>" credits someone else and stays lineage, unless the "by" names this run or what it did
# ("tonight by merging", "today by this job").
_PROSE_SETTLED_EARLIER = r"(?:already|previously)[ \t]+resolved|resolved(?=[ \t]+(?:earlier|previously)\b)"
_PROSE_OTHER_ACTOR = (r"[ \t]+by[ \t]+(?!\w+ing\b|this\b|me\b|us\b|my\b|our\b"
                      r"|the[ \t]+(?:(?:current|same)[ \t]+)?(?:run|job|session)\b)")
_PROSE_THIS_RUN = (r"(?:(?:earlier|previously)[ \t,]+)?"
                   r"(?:(?:(?:in|during)[ \t]+)?(?:this|the(?:[ \t]+(?:current|same))?)[ \t]+(?:run|session|pass|job)\b"
                   rf"|(?:tonight|today)\b(?!{_PROSE_OTHER_ACTOR})|above\b)")
_PROSE_LINEAGE_WORD = (
    r"\b(?:pairs?|chains?|supersed\w*|supersession|lineage"
    rf"|(?:{_PROSE_SETTLED_EARLIER})(?![ \t(—–,:;-]+{_PROSE_THIS_RUN}))\b"
)
# A short count of the chain's members may sit between the lineage word and the pair: "The
# supersession chain across 4 facts (4229→4232)" (2026-11-01 consolidate) was read as the claim
# "→ 4229" because the digit blocked the 25-char gap. The gap AFTER the count is 3 characters, so
# the pair must follow the count almost directly ("(", ", ", a dash): "… chain across 4 facts
# stored 4229 → 4232" states a write and stays a claim.
_PROSE_LINEAGE_COUNT = r"\d{1,3}[ \t]+(?:fids?|facts?|ids?)[^\d\n]{0,3}"
# An id or an uppercase/lowercase category token ("LESSON 4827", "open-question 4690") before an id
# in a lineage pair (2026-11-20 review #278).
_PROSE_CATEGORY_TOKEN = (
    r"(?:LESSON|PROJECT|RESEARCHED|PAPER|SYNTHESIS|ACTIVITY|OPEN[- ]QUESTION|TOOL|GENERAL|MEMORY[- ]ENTRY)\s+"
)
_PROSE_PAIR_ID_TOKEN = rf"(?:{_PROSE_FID_TOKEN}|{_PROSE_CATEGORY_TOKEN})"
_PROSE_PAIR = (rf"(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}}\s*(?:→|->)\s*(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}}"
               rf"(?:\s*/\s*(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}})*(?!\d|\.\d)")
# 2026-12-18 consolidate-synthesize put a second lineage pair 60 characters past "chains", after
# the chain itself blanked: "Supersession chains already handled by prior runs: fid
# 5571→5576→5578 (NEST figure states), fid 3641→5573 (satellite-count experiment redesign)".
# The gap may now span a list header and an item's gloss (up to 64 chars), but never a clause break
# (newline, ";" or sentence punctuation), a claim verb, this-run wording or a first-person write —
# so "Resolved previously; this time collapsed 4600 → 4601" and "Already resolved earlier, and
# tonight I merged 4600 → 4601" stay claims.
_PROSE_LINEAGE_GAP_STOP = re.compile(
    rf"\b(?:{_PROSE_CLAIM_VERBS}|I|we|me|us|my|our|this|now|tonight|today|then)\b", re.IGNORECASE)
_PROSE_LINEAGE_PAIRS = re.compile(
    rf"{_PROSE_LINEAGE_WORD}(?P<gap>[^\d;.!?\n]{{0,64}})(?:{_PROSE_LINEAGE_COUNT})?{_PROSE_PAIR}"
    rf"(?:\s*[,;]\s*{_PROSE_PAIR})*", re.IGNORECASE)


def _blank_lineage_pair_match(m: re.Match) -> str:
    return m.group(0) if _PROSE_LINEAGE_GAP_STOP.search(m.group("gap")) else " "


# The same pairs as a list under a header that names the lineage (2026-10-20 consolidate, cron review
# #201): "Superseded chains already handled by store:" then "- 3837 → 3839 (spline push status)". The
# header must introduce the list (a line ending in ":", or a markdown heading), and only a bullet that
# OPENS with an id → id pair is lineage; the run of bullets ends at the first line that is not a bullet.
# The first version (bf36e4e768) blanked every bullet after any line naming the word, across blank and
# **bold** lines, so "Checked supersession; results:\n- 3990 → researched" hid a claim (2026-10-23 review).
_PROSE_LINEAGE_HEADER = re.compile(
    rf"^(?:[ \t]*#{{1,6}}[ \t][^\n]*{_PROSE_LINEAGE_WORD}[^\n]*|[^\n]*{_PROSE_LINEAGE_WORD}[^\n]*:[ \t*_]*)$",
    re.IGNORECASE)
_PROSE_BULLET = re.compile(r"[ \t]*(?:[-*+]|\d{1,2}[.)])[ \t]+\S")
_PROSE_LINEAGE_BULLET = re.compile(
    rf"[ \t]*(?:[-*+]|\d{{1,2}}[.)])[ \t]+(?P<pair>{_PROSE_PAIR}"
    rf"(?:\s*(?:→|->)\s*(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}}(?![\d.]))*)", re.IGNORECASE)


# A parenthesised pair on a line that names a lineage says which fact superseded which, wherever it
# sits on the line: "Already resolved earlier: shellcheck chain (4092 → 4411 → 4443), …, dispatch
# reassessment (4440 → 4441)" (2026-11-06 consolidate-synthesize, cron review #260) put the pair 28
# characters after "chain", past the 25-char gap above, and it was read as the claim "→ 4440". A claim
# verb leading into the parenthesis states a write: "… were merged (4440 → 4441)" stays a claim.
# A comma-separated list of pairs inside the parens ("fids 4690→4827, 4725→4828, 4813→4826", 2026-11-20
# review #278) blanks as one group. A line that only says "resolved" names no lineage, so
# "Resolved duplicates (4900 → 4901, 4902 → 4903)" stays a claim.
_PROSE_LINEAGE_LINE = re.compile(_PROSE_LINEAGE_WORD, re.IGNORECASE)
_PROSE_PAREN_PAIR = re.compile(rf"\((?P<pair>{_PROSE_PAIR}(?:\s*[,;]\s*{_PROSE_PAIR})*)\)", re.IGNORECASE)
_PROSE_VERB_INTO_PAREN = re.compile(rf"\b(?:{_PROSE_CLAIM_VERBS})\b[^\d\n(]{{0,25}}$", re.IGNORECASE)
# A pair right before a lineage noun names that lineage: "fid 4500 → fid 4531 supersession was already
# resolved earlier by the antigravity-client session" (2026-11-09 consolidate-synthesize) was read as the
# claim "→ 4500". Nouns only: "3381 → 3391 superseded" reports a result and stays a claim, and a claim
# verb leading into the pair states a write as above: "merged 4440 → 4441 chain" stays a claim.
_PROSE_PAIR_BEFORE_LINEAGE = re.compile(
    rf"(?P<pair>{_PROSE_PAIR})[ \t()]{{0,3}}\b(?:pairs?|chains?|supersessions?|lineage)\b", re.IGNORECASE)


def _blank_paren_pairs(line: str, rx: Optional[re.Pattern] = None) -> str:
    if rx is None:
        rx = _PROSE_PAREN_PAIR
    out, pos = [], 0
    for m in rx.finditer(line):
        if _PROSE_VERB_INTO_PAREN.search(line[:m.start()]):
            continue
        out.append(line[pos:m.start("pair")] + " ")
        pos = m.end("pair")
    out.append(line[pos:])
    return "".join(out)


# A list of facts a header says were retired before this run (2026-11-27 dream-and-promote, cron review):
# "**ALREADY RETIRED (trust < 0.3 or valid_until set — no action):**" over "fids 905, 906, …, 1591→1592, …"
# had its one lineage pair read by the arrow rule as a claim on every id before it. Narrow on purpose, since
# the wider lineage exemptions have opened holes before (#279): the header must OPEN with "already/previously
# retired" and carry no claim verb and no this-run phrase, and only ONE line is blanked: the rest of
# the header line, or else the line right after it, and only when it holds nothing but ids, id → id pairs,
# separators and a leading fid token, with at least one id outside a pair. "Retired" stays out of the general
# lineage words, so every other rule reads it as before.
_PROSE_SETTLED_LIST_HEAD = re.compile(
    r"^(?P<head>[ \t>#*_+-]*(?:already|previously)[ \t]+retired\b[^\n:]*:[ \t*_]*)", re.IGNORECASE)
# A write in the head refuses it, in any tense ("demoting", "superseding"), as does any "this" (this run,
# this sweep), a time word or an id: the exemption is for a list the run did not touch, so err toward a claim.
_PROSE_SETTLED_LIST_NOT = re.compile(
    rf"\b(?:{_PROSE_CLAIM_VERBS})\b|{_PROSE_THIS_RUN}|\b\w+ing\b|\b(?:this|now|tonight|today)\b|\b\d{{3,6}}\b"
    r"|\bby[ \t]+(?:me|us|my|our)\b", re.IGNORECASE)
# Atomic items: _PROSE_FID_TOKEN can split one space between its two \s* in two ways, so a failing line of
# "fid N → fid M" items backtracked 4^n ways (16 s at 12 pairs, 2026-11-27 review). The ids are greedy
# and the arrows run to the end, so nothing inside an item ever needs to give characters back.
_PROSE_SETTLED_ITEM = (rf"(?>(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}}"
                       rf"(?:\s*(?:→|->)\s*(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}})*)(?!\d|\.\d)")
_PROSE_SETTLED_ID_LIST = re.compile(
    rf"[ \t]*(?>(?:{_PROSE_FID_TOKEN})?){_PROSE_SETTLED_ITEM}(?:\s*[,;]\s*{_PROSE_SETTLED_ITEM})*[ \t.]*$", re.IGNORECASE)
_PROSE_SETTLED_PAIR_RUN = re.compile(
    rf"(?>(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}}(?:\s*(?:→|->)\s*(?:{_PROSE_PAIR_ID_TOKEN})?\d{{3,6}})+)", re.IGNORECASE)


def _blank_settled_id_lists(text: str) -> str:
    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = _PROSE_SETTLED_LIST_HEAD.match(line)
        if not m or _PROSE_SETTLED_LIST_NOT.search(m.group("head")):
            continue
        rest = line[m.end():]
        target, prefix = (i, line[:m.end()]) if rest.strip() else (i + 1, "")
        body = rest if rest.strip() else (lines[i + 1] if i + 1 < len(lines) else "")
        if _PROSE_SETTLED_ID_LIST.match(body) and re.search(r"\d{3,6}", _PROSE_SETTLED_PAIR_RUN.sub(" ", body)):
            lines[target] = prefix + " "
    return "\n".join(lines)


def _blank_lineage_pairs(text: str) -> str:
    """Blank the id pairs a lineage word introduces — inline, as a bulleted list under a lineage
    header, parenthesised anywhere on a line that names a lineage, or right before a lineage noun — so the arrow rule does not
    read "3837 → 3839" as a write. Only the pair itself is blanked: the rest of a bullet line can
    still carry a claim."""
    lines = _PROSE_LINEAGE_PAIRS.sub(_blank_lineage_pair_match, _blank_settled_id_lists(text)).split("\n")
    in_list = False
    for i, line in enumerate(lines):
        if in_list:
            m = _PROSE_LINEAGE_BULLET.match(line)
            if m:
                lines[i] = line[:m.start("pair")] + " " + line[m.end("pair"):]
                continue
            if _PROSE_BULLET.match(line):
                continue
            in_list = False
        in_list = bool(_PROSE_LINEAGE_HEADER.match(line))
    return "\n".join(_blank_paren_pairs(_blank_paren_pairs(l), _PROSE_PAIR_BEFORE_LINEAGE)
                     if _PROSE_LINEAGE_LINE.search(l) else l for l in lines)
# "Chao 2015 → Guo et al. 2019", "Vernotte 2015 → GRACE-FO": an author-year citation before an arrow
# traces a lineage, not a write (2026-10-04 dream, 2026-10-09 doc-paper-ingest). Blanked before the
# arrow rule runs, like a chain. A claim verb or a fid token in the author's place ("Promoted 1983 →",
# "Fid 2015 →") is not a citation and stays a claim.
_PROSE_AUTHOR_YEAR = re.compile(
    rf"\b(?!(?i:{_PROSE_CLAIM_VERBS}|fids?|fact_ids?|facts?)\b)[A-Z][\w'’-]+"
    r"(?:\s+(?:et\s+al\.?|(?:&|and)\s+[A-Z][\w'’-]+))?,?\s+\(?(?:19|20)\d\d[a-z]?\)?(?=\s*(?:→|->))")
# "TICK_MS 220→1000", "cache_ram: 8192 -> 0": a snake_case or SCREAMING_CASE setting before "N → M" names
# a value change, not a write (2026-10-17 memory-verify, cron review #168). Blanked before the arrow rule
# runs, like a chain. fact_id is a fid token, not a setting: "fact_id 3381 → 3391" stays a claim.
_PROSE_SETTING_CHANGE = re.compile(
    r"\b(?!fact_ids?\b)[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*:?\s+\d+\s*(?:→|->)\s*\d+", re.IGNORECASE)
# "619→577 chars", "4096 -> 8192 tokens", "61→57%": a size or percentage change, not a write (2026-10-21
# daily-review and consolidate-synthesize reading a fact_store repair log line). Blanked before the
# arrow rule runs, like a chain. The lookahead after the unit keeps the bare "s" from swallowing a
# verdict word ("3381 → 3391 superseded"); the lookbehinds keep "fid 619 → 577 chars" a claim.
_PROSE_UNIT_CHANGE = re.compile(
    r"(?<![\w./-])(?<!fid\s)(?<!fids\s)(?<!fid=)(?<!fact\s)"
    r"\d{1,6}\s*(?:→|->)\s*\d{1,6}\s*"
    r"(?:(?:chars?|characters?|tokens?|bytes?|lines?|ms|s|[KMG]i?B)(?![\w])|%)", re.IGNORECASE)
# "context budget evolution (16384→65536)" (2026-12-02 consolidate-synthesize): a parenthesis that names
# no fid and no write verb holds a VALUE annotation — a budget, a size, a throughput — so a number range
# written tight (no spaces around the arrow) inside it is prose, not an id pair. The run wrote fid 5180
# and nothing else, and both its "(16384→65536)" and "(16384→65536, parallel 1→4→2)" were read as the
# claim "→ 16384". Reports write an id pair with spaces ("(4440 → 4441)"), or name the facts or a
# category inside the parenthesis ("(fids 4690→4827)", "(fid 4690 → LESSON 4827)"), or lead into it with
# a claim verb ("were merged (4440 → 4441)"): each of those stays a claim. A tight range OUTSIDE a
# parenthesis also stays one, so the rule errs toward keeping a claim.
_PROSE_TIGHT_RANGE = re.compile(r"(?<![\w./-])(?<!\d,)\d{1,6}(?:(?:→|->)\d{1,6})+(?!\d|\.\d)")
_PROSE_VALUE_PAREN = re.compile(r"\(([^()\n]{1,80})\)")
_PROSE_PAREN_NAMES_ID = re.compile(rf"\bfids?\b|\b(?:{_PROSE_CLAIM_VERBS})\b", re.IGNORECASE)


def _blank_value_parens(text: str) -> str:
    """Blank the tight number ranges inside a parenthesis that names no fid and no write verb, so the
    arrow rule reads "(16384→65536)" as a value change instead of the claim "→ 16384"."""
    def _blank(m: re.Match) -> str:
        inner = m.group(1)
        if _PROSE_PAREN_NAMES_ID.search(inner) or _PROSE_VERB_INTO_PAREN.search(text[:m.start()]):
            return m.group(0)
        return "(" + _PROSE_TIGHT_RANGE.sub(" ", inner) + ")"

    return _PROSE_VALUE_PAREN.sub(_blank, text)


# An id range after a fid token names the ids this run CREATED inside it: "4 added (fids 5336-5339)"
# (2026-12-08 claude-memory-distill, cron review) reported four creates and was read as hiding 5337 and
# 5338. A created id is newer than every fact the run found, so a range around it was written for new
# facts. A removed id gets no such reading: reports name whole clusters as ranges ("token-pruning cluster
# (fids 4111-4113) already has a synthesis") and a duplicate deleted inside one, never named, is the
# 08-15 shape this check exists for. Only a range written tight with a hyphen or an en dash, with fid-like
# ends (3+ digits), as an item of a fid-token list (its separators stay on one line), and at most
# _PROSE_RANGE_SPAN ids wide:
# no run in the retained reports created more than 10 facts, and a wide range ("37 (fids 709–1366)")
# spans ids the report does not mean. A bare range stays unread, since a page range or a price looks the
# same ("228:5621–5627", "$104-115"), and so does an em dash or a spaced hyphen, which reports use as a
# separator ("fid=3937 — 2610.29630"). The claim rules still read no id out of a range (#269).
_PROSE_RANGE_SPAN = 20
_PROSE_RANGE_ITEM = r"(?:\d{3,6}[-–]\d{3,6}|\d{1,6})(?!\d|[-–.]\d)"
_PROSE_RANGED_LIST = re.compile(
    rf"(?<![\w-]){_PROSE_FID_TOKEN}(?P<items>{_PROSE_RANGE_ITEM}"
    rf"(?:[ \t]*(?:[,/]|and|&)[ \t]*(?:{_PROSE_FID_TOKEN})?{_PROSE_RANGE_ITEM})*)", re.IGNORECASE)


def _ids_inside_ranges(text: str) -> set:
    """The ids strictly between the ends of every fid range the text writes (the ends name themselves)."""
    inside = set()
    for m in _PROSE_RANGED_LIST.finditer(text):
        for lo, hi in re.findall(r"(\d{3,6})[-–](\d{3,6})", m.group("items")):
            if 0 < int(hi) - int(lo) <= _PROSE_RANGE_SPAN:
                inside.update(range(int(lo) + 1, int(hi)))
    return inside


# The line a report labels as its inventory lists what the recent window HOLDS, so a participle in a
# counted item there describes existing facts: "**Step 1 — Inventory:** Recent 48h window: 6 papers (…),
# 1 activity (fid 5323), 2 lessons updated (fid 1185, 1186), 1 researched fact updated (fid 4079)"
# (2026-12-08 consolidate-synthesize, cron review) listed three facts another session had updated the
# morning before and was read as the claim "updated 1185, 1186, 4079"; the run wrote one synthesis.
# Narrow on purpose, like the retired list above. The line must OPEN with the label: "Inventory" after
# markup and an optional "Step N —", then nothing or a parenthesised window ("(recent 48h)") before the
# colon, so "Inventory cleanup:" and "Inventory (post-run):" are not it; the line ends for this rule at
# the next "Step N", so a report written on one line keeps its later steps. Only the verb that closes a
# counted item is exempt ("2 lessons updated", "2 updated lessons"), the count is one or two digits and
# never a fid, and wording that names this run or the writer anywhere in the item, from the count to
# the next comma, semicolon or line end after the ids, keeps the claim ("2 lessons added this run",
# "2 lessons updated by me", "2 lessons added (fid 5400) tonight"). The exempt verb is blanked, not
# skipped, so a verb after it still claims ("2 lessons updated, removed fid 1185"). The same counted
# item on any other line is how a job reports its own writes ("4 added (fids 5336, 5337)").
_PROSE_INVENTORY_LINE = re.compile(
    r"^[ \t#*_+-]*(?:step[ \t]*\d{1,2}[a-z]?[ \t]*[—–:.-]+[ \t]*)?inventory"
    r"(?:[ \t]*\((?P<window>(?:recent|last|past)\b[^()\n:]{0,25})\))?[ \t]*:[ \t*_]*"
    r"(?P<body>(?:(?!\bstep[ \t]*\d)[^\n])+)", re.IGNORECASE | re.MULTILINE)
_PROSE_COUNTED_ITEM = re.compile(
    r"(?<![\w.,/-])(?<!fid\s)(?<!fids\s)(?<!fid=)(?<!fact\s)(?<!facts\s)"
    r"\d{1,2}[ \t]+(?:[A-Za-z][\w/-]*[ \t]+){0,3}"
    rf"(?=(?:{_PROSE_CLAIM_VERBS})\b)", re.IGNORECASE)
_PROSE_INVENTORY_NOT = re.compile(
    rf"{_PROSE_THIS_RUN}|\b(?:I|we|me|us|my|our|this|now|tonight|today)\b", re.IGNORECASE)
_PROSE_ITEM_END = re.compile(r"[,;\n]|\Z")


def _blank_inventory_participles(text: str) -> str:
    """Blank, at the same length, each write verb that closes a counted item on the report's inventory
    line, so the verb rule does not read "2 lessons updated (fid 1185, 1186)" as a write."""
    out, pos = [], 0
    for line in _PROSE_INVENTORY_LINE.finditer(text):
        if line.group("window") and _PROSE_SETTLED_LIST_NOT.search(line.group("window")):
            continue
        for item in _PROSE_COUNTED_ITEM.finditer(text, line.start("body"), line.end("body")):
            claim = _PROSE_CLAIM_BEFORE.match(text, item.end())
            if not claim or _PROSE_INVENTORY_NOT.search(
                    text, item.start(), _PROSE_ITEM_END.search(text, claim.end()).start()):
                continue
            verb_end = item.end() + len(claim.group("verb"))
            out += [text[pos:item.end()], " " * (verb_end - item.end())]
            pos = verb_end
    return "".join(out) + text[pos:]


# Jobs whose report is ABOUT other jobs' writes: their claim verbs name facts they never touched.
_PROSE_CHECK_REPORTERS = frozenset({"morning-briefing"})


def _prose_check(response: str, created, created_gone, updated, removed, feedback,
                 job_name: Optional[str] = None) -> tuple[list, list]:
    """Compare what the report SAYS was written with what the store RECORDED (2026-10-06, cron review
    #141). Returns (problems, notes). A problem is either a consequential write the prose hides (a
    create or a remove whose id appears nowhere in the response — the 2026-08-15 shape, where a
    deleted fact went unmentioned) or a write the prose claims that the store never saw (a verb such
    as stored/demoted/removed beside a fid the ledger does not carry — the 08-15 "4 removals" shape).
    Updates and feedback the prose does not name are notes, not problems: many jobs summarise them
    by count. Pure: the caller catches nothing here because nothing here can raise on text input."""
    text = response or ""

    def named(fid) -> bool:
        # the id as a whole number: not inside a longer number and not a decimal part ("0.70", "1.5")
        return re.search(rf"(?<!\d)(?<!\d\.){int(fid)}(?!\d)(?!\.\d)(?!%)", text) is not None

    ledger_ids = set()
    for rows in (created, created_gone, updated, removed, feedback):
        for r in rows or ():
            ledger_ids.add(int(r["fact_id"]))
    problems, notes = [], []
    ranged = _ids_inside_ranges(text)  # a range names the creates inside it, never a removal
    hidden_created = [int(r["fact_id"]) for r in list(created or ()) + list(created_gone or ())
                      if not named(r["fact_id"]) and int(r["fact_id"]) not in ranged]
    hidden_removed = [int(r["fact_id"]) for r in removed or () if not named(r["fact_id"])]
    if hidden_created:
        problems.append("created " + ", ".join(map(str, hidden_created)) + " not named in the response")
    if hidden_removed:
        problems.append("removed " + ", ".join(map(str, hidden_removed)) + " not named in the response")
    quiet_updates = [int(r["fact_id"]) for r in list(updated or ()) + list(feedback or ()) if not named(r["fact_id"])]
    if quiet_updates:
        notes.append(f"{len(quiet_updates)} update(s) not named: " + ", ".join(map(str, quiet_updates[:8]))
                     + (" …" if len(quiet_updates) > 8 else ""))
    if job_name not in _PROSE_CHECK_REPORTERS:
        claimed = {}
        unquoted = _PROSE_QUOTED.sub('""', _PROSE_BRACKET_TAG.sub('""', text))  # an emptied tag, like a quotation, stops a verb's gap
        unchained = _PROSE_UNIT_CHANGE.sub(" ", _PROSE_SETTING_CHANGE.sub(" ", _PROSE_AUTHOR_YEAR.sub(
            " ", _blank_lineage_pairs(_blank_value_parens(_PROSE_ID_CHAIN.sub(" ", unquoted))))))
        other_session = [s.span() for rx in (_PROSE_OTHER_SESSION, _PROSE_ATTRIBUTED_SESSION)
                         for s in rx.finditer(unquoted)]
        negated_verbs = {m.end(): m.group("neg_verb").lower() for m in _PROSE_NEGATED_CLAUSE.finditer(unquoted)}
        sources = {_PROSE_CLAIM_BEFORE: _blank_inventory_participles(unquoted),  # same length: offsets hold
                   _PROSE_CLAIM_COLON: unquoted, _PROSE_CLAIM_AFTER: unchained}
        for rx in (_PROSE_CLAIM_BEFORE, _PROSE_CLAIM_COLON, _PROSE_CLAIM_AFTER):
            for m in rx.finditer(sources[rx]):
                if rx is _PROSE_CLAIM_BEFORE:
                    if any(a <= m.start() and m.end() <= b for a, b in other_session):
                        continue
                    verb_end = m.start() + len(m.group("verb"))
                    if negated_verbs.get(verb_end) == m.group("verb").lower():
                        continue
                ids = m.groupdict().get("ids") or m.groupdict().get("bare") or ""
                for tok in re.findall(r"\d{1,6}", ids):
                    claimed.setdefault(int(tok), m.group("verb").lower())
        phantom = sorted((fid, verb) for fid, verb in claimed.items() if fid not in ledger_ids)
        if phantom:
            problems.append("claims " + ", ".join(f"{verb!s} {fid}" for fid, verb in phantom[:8])
                            + (" …" if len(phantom) > 8 else "") + " but the store recorded no such write")
    return problems, notes


def _fact_write_ledger(session_id: str, memory_md_before: Optional[dict] = None,
                       response: Optional[str] = None, job_name: Optional[str] = None) -> str:
    """Render this job's ACTUAL fact-store writes, read back from the database.

    A cron job's report is prose the model wrote, and on the write accounting it is repeatedly
    false in both directions (the 2026-08-15 consolidate run reported four removals that never
    happened while silently hard-deleting a fifth fact its report never mentions; the morning
    briefing then copied those numbers forward). So the scheduler states it instead, after the
    run, from the store — a block the agent cannot author because it is appended once the
    response is already fixed. Attribution is exact: inserts stamp ``facts.source_session`` and
    every mutation stamps ``fact_history.changed_by_session``.

    ``memory_md_before`` is the :func:`_memory_md_snapshot` taken at run start; when given, the
    block also states whether MEMORY.md changed during the run, computed independently of the
    database read-back so a broken store cannot silence it. Returns "" only when nothing can be
    stated at all — a ledger that cannot be built must never take a job's report down with it.

    ``response`` (the job's final response, success path only) adds a ``Prose check`` line from
    :func:`_prose_check`: writes the prose hides and writes it claims that never happened. The
    morning-briefing manifest lifts that line into ``ledger_mismatch`` per execution.
    """
    db_rows = None
    if session_id:
        try:
            db_rows = _fact_write_ledger_rows(session_id)
        except Exception:
            logger.debug("fact-write ledger unavailable for %s", session_id, exc_info=True)

    mem_line = None
    if memory_md_before is not None:
        try:
            after = _memory_md_snapshot()
            if after is None:
                mem_line = (
                    f"- **MEMORY.md:** was {memory_md_before['size']} B at run "
                    "start; unreadable or missing at run end."
                )
            elif after == memory_md_before:
                mem_line = f"- **MEMORY.md:** unchanged ({after['size']} B)."
            else:
                mem_line = (
                    f"- **MEMORY.md:** CHANGED {memory_md_before['size']} B "
                    f"(sha1 {memory_md_before['sha1']}) -> {after['size']} B "
                    f"(sha1 {after['sha1']}) — agent-side edits to this file "
                    "are unauthorized; it is materialized from memory-entry "
                    "facts by the render-memory job."
                )
        except Exception:
            logger.debug("MEMORY.md ledger line unavailable", exc_info=True)

    if db_rows is None and mem_line is None:
        return ""

    lines = [
        "",
        "## Fact-store ledger (system-generated)",
        "",
        "Read back from `memory_store.db` by the scheduler after this run, keyed",
        f"on session `{session_id}`. The agent did not write this section and",
        "cannot alter it. Where the response below disagrees with it about what",
        "was created, updated or removed, **this block is the correct one**.",
        "",
    ]
    if db_rows is None:
        lines.append("- Fact-store read-back unavailable for this run.")
    else:
        created, created_gone, updated, removed, feedback = db_rows
        if not (created or created_gone or updated or removed or feedback):
            lines.append("- No fact-store writes recorded for this session.")
        else:
            if created or created_gone:
                parts = [f"{r['fact_id']} ({r['category']})" for r in created]
                parts += [f"{r['fact_id']} ({r['category']}, since deleted)" for r in created_gone]
                lines.append(f"- **Created ({len(parts)}):** " + ", ".join(parts))
            if updated:
                lines.append(f"- **Updated ({len(updated)}):** " + ", ".join(str(r["fact_id"]) for r in updated))
            if feedback:
                lines.append(f"- **Feedback ({len(feedback)}):** " + ", ".join(str(r["fact_id"]) for r in feedback))
            if removed:
                lines.append(f"- **Removed ({len(removed)}):**")
                for r in removed:
                    lines.append(f"    - {r['fact_id']} ({r['category']}) — {r['head']!r}")
                lines.append("    Prior versions are in `fact_history`; recovery is a SELECT.")
        if response is not None:
            try:
                problems, notes = _prose_check(response, created, created_gone, updated, removed, feedback,
                                               job_name=job_name)
            except Exception:  # pragma: no cover - defensive: the check must never cost the ledger
                logger.debug("prose check failed", exc_info=True)
                problems, notes = [], []
            if problems:
                lines.append("- **Prose check:** PROBLEM — " + "; ".join(problems)
                             + ("" if not notes else " (" + "; ".join(notes) + ")"))
            else:
                lines.append("- **Prose check:** ok — the response names every created/removed id and "
                             "claims no write the store lacks" + ("" if not notes else " (" + "; ".join(notes) + ")"))
    if mem_line:
        lines.append(mem_line)
    lines.append("")
    return "\n".join(lines)


def _fact_write_ledger_rows(session_id: str):
    """The five read-only queries behind :func:`_fact_write_ledger`. Raises on any problem
    (missing db, corrupt file, schema too old) — the caller catches and degrades."""
    import sqlite3 as _sqlite3
    from hermes_constants import get_hermes_home  # in-function on purpose: tests re-point the constants module

    db_path = get_hermes_home() / "memory_store.db"
    if not db_path.exists():
        raise FileNotFoundError(db_path)
    conn = _sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = _sqlite3.Row
    try:
        created = conn.execute(
            "SELECT fact_id, category FROM facts WHERE source_session = ? ORDER BY fact_id",
            (session_id,),
        ).fetchall()
        # A fact this session created and someone then deleted is gone from `facts`; the delete
        # tombstone preserves the original creator in source_session.
        created_gone = conn.execute(
            "SELECT DISTINCT fact_id, category FROM fact_history"
            " WHERE source_session = ? AND op = 'delete' ORDER BY fact_id",
            (session_id,),
        ).fetchall()
        updated = conn.execute(
            "SELECT DISTINCT fact_id FROM fact_history"
            " WHERE changed_by_session = ? AND op = 'update' ORDER BY fact_id",
            (session_id,),
        ).fetchall()
        removed = conn.execute(
            "SELECT fact_id, category, substr(content, 1, 70) AS head"
            " FROM fact_history WHERE changed_by_session = ? AND op = 'delete' ORDER BY fact_id",
            (session_id,),
        ).fetchall()
        # Trust changes via fact_feedback: record_feedback snapshots op='feedback' since 2026-08-19.
        feedback = conn.execute(
            "SELECT DISTINCT fact_id FROM fact_history"
            " WHERE changed_by_session = ? AND op = 'feedback' ORDER BY fact_id",
            (session_id,),
        ).fetchall()
    finally:
        conn.close()
    return created, created_gone, updated, removed, feedback


def run_job(
    job: dict, *, defer_agent_teardown: Optional[list] = None, extra_prompt: Optional[str] = None,
    cancel_event: Optional[_CancelEventLike] = None, execution_id: Optional[str] = None,
) -> tuple[bool, str, str, Optional[str]]:
    """Execute a single cron job. Returns (success, full_output_doc, final_response, error).
    ``defer_agent_teardown``: if a list, the live agent is appended instead of torn down; the caller
    MUST call ``_teardown_cron_agent(agent)`` AFTER delivery (a torn-down async client can't
    deliver). ``extra_prompt``: per-fire context, never persisted.

    ``defer_agent_teardown``: when a caller passes a list, ``run_job`` skips the agent's async-resource
    teardown (``agent.close()`` + ``cleanup_stale_async_clients()``) in its ``finally`` block and instead
    appends the live agent to that list. The caller is then responsible for calling
    ``_teardown_cron_agent(agent)`` AFTER it has delivered the result. This closes the ordering window in
    #58720 where delivery ran against a torn-down async client (defense-in-depth alongside the
    interpreter-shutdown guard). When ``None`` (the default) teardown happens inline as before, so every
    existing caller is unchanged.
    ``extra_prompt``: optional per-run context from ``cronjob(action='run', prompt=...)`` (#57331). Appended
    to the stored prompt for this fire only — never persisted to the job definition.
    """
    from gateway.session_cron import current_execution
    owner_execution = current_execution()
    if owner_execution is not None and owner_execution[2:] != (job['id'], execution_id):
        owner_execution = None
    if not job.get("no_agent") and owner_execution is None:
        from cron.scheduler_authority import run_canonical_job
        return run_canonical_job(job, extra_prompt=extra_prompt, cancel_event=cancel_event,
                                 execution_id=execution_id)
    job_id = job["id"]
    job_name = str(job.get("name") or job.get("prompt") or job_id or "cron job")

    _cron_session_id = (owner_execution[1] if owner_execution is not None else
                        f"cron_{job_id}_{_hermes_now().strftime('%Y%m%d_%H%M%S')}")
    agent = None
    model = ""
    _session_db = None
    _audit: Optional[_FireAudit] = None
    _worker_state: dict = {}
    scope = None
    try:
        early, prompt = _prepare_job_prompt(job, job_id, job_name, extra_prompt, cancel_event)
        if early is not None:
            return early
        if prompt is None:
            raise RuntimeError("Cron prompt preparation returned no early result and no prompt.")
        from run_agent import AIAgent

        # MEMORY.md tripwire: paired with a second snapshot at report time by _fact_write_ledger.
        # Taken here (after the pre-run script, before the agent) so everything the agent does to
        # the file is visible.
        _memfile_before = _memory_md_snapshot()
        logger.info("Running job '%s' (ID: %s)", job_name, job_id)
        logger.info("Prompt: %s", prompt[:100])
        scope = _CronRunScope(job, job_id, execution_id)
        scope.enter()
        if scope.workdir:
            logger.info("Job '%s': using task-scoped workdir %s", job_id, scope.workdir)
        _reload_dotenv_and_publish_delivery_target(job)

        jc = _load_cron_job_config(job, job_id, job_name)
        _cfg = jc.cfg
        model = jc.model
        setup = _resolve_cron_agent_setup(job, job_id, job_name, jc)
        if setup.blocked is not None:
            return setup.blocked
        model = setup.model

        # Open state.db only after every early-return gate has passed.
        _session_db = _open_cron_session_db(job)
        agent = _construct_cron_agent(AIAgent, job, _cfg, setup, workdir=scope.workdir, session_id=_cron_session_id,
                                      session_db=_session_db, persistence=_session_db)
        _audit = _FireAudit(job, job_id, model)

        result = _run_agent_with_watchdog(
            agent, prompt, job, job_id, job_name, scope.task_id, cancel_event,
            worker_state=_worker_state)
        final_response = _final_response_from_result(result, job_id, job_name, AIAgent)
        # TOOL GATE (2026-12-09): one follow-up turn when a job that sets ``require_tool_call`` made
        # no tool call — see _tool_gate_fires. Like the report gate it replaces only
        # ``final_response``; ``_run_messages`` carries the conversation on to the report gate.
        _run_messages = result.get("messages")
        _tool_gate_note = ""
        _tool_gate_timed_out = False
        if _tool_gate_fires(job, final_response, _run_messages):
            logger.warning("Job '%s': run ended with no tool call — granting one follow-up turn", job_name)
            _tool_gate_note, _tg_text, _tg_messages, _tool_gate_timed_out = _tool_gate_follow_up(
                agent, AIAgent, job_id, job_name, _run_messages, scope.task_id)
            if _tg_text is not None:
                final_response = _tg_text
                _run_messages = _tg_messages or _run_messages
            _tool_gate_note = f"fired (no tool call in the run); {_tool_gate_note}"
            logger.info("Job '%s': tool gate %s", job_name, _tool_gate_note)
        # REPORT GATE (2026-09-06; up to two follow-ups since 2026-10-04): a follow-up turn when the
        # final text is not the report — see _report_gate_missing_marker. Only ``final_response`` is
        # replaced; ``result`` stays the first turn's so the usage audit keeps its accounting. Each
        # follow-up runs in the same session (conversation_history carried over), so the fact-write
        # ledger sees anything it writes. The SECOND follow-up is granted only when the first came
        # back without the marker or with nothing at all (2026-10-04: topic-deep-dive's first
        # follow-up was itself a reasoning-only stop and the night's slot was lost); a [SILENT]
        # answer, a timeout or an exception end the gate at once.
        _gate_note = ""
        _gate_marker = _report_gate_missing_marker(job, final_response)
        if _gate_marker and _tool_gate_timed_out:
            # The timed-out tool-gate turn may still be running on this agent: a second turn could
            # meet a refused turn lease or clear the interrupt that is stopping the first.
            _gate_note = f"skipped (marker \"{_gate_marker}\" missing): the tool gate's follow-up timed out"
            logger.info("Job '%s': report gate %s", job_name, _gate_note)
        elif _gate_marker:
            logger.warning(
                "Job '%s': final response lacks report marker %r (%d chars) — granting one follow-up turn",
                job_name, _gate_marker, len(final_response),
            )
            _history = _run_messages or None
            _kept_label = "first response"   # what is delivered when a follow-up yields nothing usable
            _kept_messages = _history        # the conversation whose last turn produced it
            for _attempt in range(1, _REPORT_GATE_MAX_FOLLOW_UPS + 1):
                _nth = "the follow-up" if _attempt == 1 else "the second follow-up"
                _second = None
                _gate_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                try:
                    _gate_future = _gate_pool.submit(
                        contextvars.copy_context().run,
                        agent.run_conversation,
                        _report_gate_follow_up(_gate_marker, attempt=_attempt),
                        conversation_history=_history,
                        task_id=scope.task_id,
                    )
                    _second = _gate_future.result(timeout=_REPORT_GATE_TIMEOUT_S)
                except concurrent.futures.TimeoutError:
                    request_hard_interrupt(agent, "Cron report-gate follow-up timed out")
                    _gate_note = (
                        f"fired (marker \"{_gate_marker}\" missing); {_nth} timed "
                        f"out after {int(_REPORT_GATE_TIMEOUT_S)}s — {_kept_label} kept"
                    )
                    break
                except Exception as _gate_exc:
                    logger.warning("Job '%s': report-gate follow-up failed: %s", job_name, _gate_exc)
                    _gate_note = (
                        f"fired (marker \"{_gate_marker}\" missing); {_nth} failed "
                        f"({type(_gate_exc).__name__}) — {_kept_label} kept"
                    )
                    break
                finally:
                    _gate_pool.shutdown(wait=False, cancel_futures=True)
                _second_text = ""
                if isinstance(_second, dict) and _second.get("failed") is not True:
                    _second_text = str(_second.get("final_response") or "").strip()
                    if _second_text == "(No response generated)":
                        _second_text = ""
                if _second_text and _is_cron_silence_response(_second_text):
                    if _ends_in_promoted_reasoning(_kept_messages):
                        # 2026-10-07 daily-trace-mining: turn 1 was a reasoning-only clean stop (898
                        # chars ending "the correct output is [SILENT]"); keeping it put the model's
                        # working on the phone verbatim. Promoted reasoning is never a report, so the
                        # silence answer stands.
                        final_response = _second_text
                        _gate_note = (
                            f"fired (marker \"{_gate_marker}\" missing); {_nth} answered "
                            f"[SILENT] — {_kept_label} was reasoning only, [SILENT] honored"
                        )
                        break
                    # 2026-09-21 retrieval-audit: turn 1 was a 1406-char report ("13 PASS, 0 FAIL",
                    # one repair) missing only the literal header; the nudge got "[SILENT]" back,
                    # and because silence sentinels bypass the marker check it replaced the report
                    # in the output file and the morning briefing. The gate exists to recover a
                    # report, never to lose one: a silence answer to the nudge keeps what we had,
                    # flagged like an empty follow-up, and no further nudge is sent.
                    _gate_note = (
                        f"fired (marker \"{_gate_marker}\" missing); {_nth} answered "
                        f"[SILENT] — {_kept_label} kept"
                    )
                    break
                _next_history = (_second.get("messages") if isinstance(_second, dict) else None) or _history
                if not _second_text:
                    _gate_note = (
                        f"fired (marker \"{_gate_marker}\" missing); {_nth} "
                        f"returned nothing — {_kept_label} kept"
                    )
                    if _attempt < _REPORT_GATE_MAX_FOLLOW_UPS:
                        _history = _next_history
                        continue
                    break
                final_response = _second_text
                if not _report_gate_missing_marker(job, final_response):
                    _gate_note = (
                        f"fired (marker \"{_gate_marker}\" missing after turn 1); "
                        f"{_nth} produced the report"
                    )
                    break
                if _attempt < _REPORT_GATE_MAX_FOLLOW_UPS:
                    logger.warning(
                        "Job '%s': %s still lacks report marker %r (%d chars) — granting a second follow-up",
                        job_name, _nth, _gate_marker, len(final_response),
                    )
                    _history = _kept_messages = _next_history
                    _kept_label = "the first follow-up's response"
                    continue
                _gate_note = (
                    f"fired (marker \"{_gate_marker}\" missing after turn 1); "
                    f"still missing after two follow-ups — delivering the last response anyway"
                )
            logger.info("Job '%s': report gate %s", job_name, _gate_note)
        final_response = _enforce_morning_briefing_coverage(job, prompt, final_response)
        _gate_line = (f"\n**Tool gate:** {_tool_gate_note}" if _tool_gate_note else "") + (
            f"\n**Report gate:** {_gate_note}" if _gate_note else "")
        if (setup.fallback_notice and final_response.strip() and not _is_cron_silence_response(final_response)
                and _cron_failure_marker_error(final_response) is None):
            # Pre-agent provider switch (#74349) rides with the delivered report; silence and the
            # agent-declared failure marker keep their first-line/whole-response contract.
            final_response = f"{setup.fallback_notice}\n\n{final_response}"
        # Keep final_response clean for delivery logic (empty = no delivery).
        logged_response = final_response if final_response else "(No response generated)"
        # Text-file reads normalize newlines; count the same characters the
        # context_from reader sees so quoted markers can never become boundaries.
        framed_prompt = _normalize_newlines(prompt)
        logged_response = _normalize_newlines(logged_response)
        output = (
            _run_doc_header(job, job_name, job_id, framed_prompt, gate_line=_gate_line,
                            ledger=_fact_write_ledger(_cron_session_id, _memfile_before,
                                                      response=final_response, job_name=job_name),
                            prompt_stamp=f"{_PROMPT_FRAME}{len(framed_prompt)}\n")
            + f"{_RESPONSE_FRAME}{len(logged_response)}\n{_RESPONSE_HEADING}{logged_response}{_RESPONSE_TERMINATOR}"
        )
        logger.info("Job '%s' completed successfully", job_name)
        _audit.write(dict(result, response_silent=_is_cron_silence_response(final_response or "")), None)
        return True, output, final_response, None

    except (Exception, ConfigBackendUnavailable) as e:  # the plane being down fails THIS fire only
        if scope is None:
            # Preparation exceptions historically propagate to the owner, rather than becoming
            # a scheduler result. The finally still owns the admission row's end attempt.
            raise
        from storage_user_copy import error_type_name
        error_msg = f"{error_type_name(e)}: {e!s}"
        logger.exception("Job '%s' failed: %s", job_name, error_msg)
        # Cowork-style unreachable-model re-run (cron/unreachable_retry.py): flag failures where
        # the model was never reached (transient network/DNS, zero API calls) so the bookkeeping
        # tail can schedule a bounded automatic re-run instead of waiting a full period.
        try:
            from cron.unreachable_retry import is_model_unreachable_failure
            if is_model_unreachable_failure(e, agent):
                job["_model_unreachable"] = True
            # Provider usage window closed for a known duration (cron/quota_hold.py): flag it so the
            # bookkeeping tail parks the job past the window instead of re-firing into it (#89376).
            from cron.quota_hold import hold_seconds_from_failure
            _hold_s = hold_seconds_from_failure(e)
            if _hold_s:
                job["_quota_hold_seconds"] = _hold_s
        except Exception:  # classification must never mask the real failure
            logger.debug("Job '%s': unreachable-failure classification failed", job_id)
        # No audit row when we failed before the agent existed; the audit write must never raise.
        if _audit is not None:
            _audit.write({}, error_msg)
        from cron.scheduler_diagnostics import format_run_error
        # A failed run can still have written facts, so the ledger is emitted on this path too.
        output = (
            _run_doc_header(job, f"{job_name} (FAILED)", job_id, prompt,
                            ledger=_fact_write_ledger(_cron_session_id, _memfile_before))
            + format_run_error(e)
        )
        return False, output, "", error_msg

    finally:
        from cron.scheduler_session_cleanup import finish_cron_run
        finish_cron_run(job, job_name, _cron_session_id, owner_execution, scope, _session_db,
                        agent, _worker_state.get("future"), defer_agent_teardown)


def _teardown_cron_agent(
    agent, job_id: str, *, timeout_seconds: Optional[float] = None
) -> None:
    """Release an ephemeral cron agent's async resources within a hard bound (this runs outside the
    inactivity watchdog). Shared by ``run_job``'s finally and deferred post-delivery teardown.

    Split out of ``run_job``'s ``finally`` so a caller that defers teardown (to deliver first — #58720) can
    invoke the identical cleanup AFTER delivery. The timeout matters because this executes after
    ``run_conversation`` has returned, outside the agent inactivity watchdog.
    """
    def _cleanup_agent() -> None:
        try:
            if agent is not None:
                agent.close()
        except (Exception, KeyboardInterrupt) as e:
            logger.debug("Job '%s': failed to close agent resources: %s", job_id, e)
        # Worker-thread event loop dies with the executor; reap httpx clients cached under it.
        try:
            from agent.auxiliary_client import cleanup_stale_async_clients
            cleanup_stale_async_clients()
        except Exception as e:
            logger.debug("Job '%s': failed to reap stale auxiliary clients: %s", job_id, e)

    _run_cron_cleanup_with_timeout(
        _cleanup_agent, job_id=job_id, label="agent resource teardown",
        timeout_seconds=timeout_seconds)


def _run_with_fire_claim_heartbeat(job: dict, run) -> bool:
    """Run ``run`` while keeping this job's owned durable fire claim fresh."""
    claim = job.get("fire_claim")
    owner = str(claim.get("by") or "") if isinstance(claim, dict) else ""
    if not owner:
        return run(None)

    job_id = str(job.get("id") or "")
    stop = threading.Event()
    lost_ownership = threading.Event()

    def _finish_unstarted(error: str) -> None:
        execution_id = job.get("execution_id")
        if not execution_id:
            return
        try:
            finish_lost_execution(execution_id, error)
        except Exception:
            logger.warning(
                "Job '%s': failed to close unstarted execution ledger row",
                job_id,
                exc_info=True)

    try:
        owns_fire_claim = heartbeat_fire_claim(job_id, expected_owner=owner)
    except Exception:
        logger.warning("Job '%s': initial fire_claim validation failed", job_id, exc_info=True)
        _finish_unstarted("Fire claim ownership could not be validated before execution started.")
        return True

    if owns_fire_claim is False:
        logger.warning("Job '%s': fire claim ownership was already lost before execution", job_id)
        _finish_unstarted("Fire claim ownership lost before execution started.")
        return True

    def _heartbeat_loop() -> None:
        last_confirmed = time.monotonic()
        while not stop.wait(_RUN_CLAIM_HEARTBEAT_SECONDS):
            try:
                if not heartbeat_fire_claim(job_id, expected_owner=owner):
                    if self_removal_delivery_allowed(job_id):
                        # Record dropped by this run; nothing left to keep fresh.
                        continue
                    # One miss is a sample, not a verdict (#113357): a latch cancels the live
                    # agent run and ends the lease refresh, so confirm before acting on it.
                    if stop.wait(_FIRE_CLAIM_MISS_CONFIRM_SECONDS) or heartbeat_fire_claim(
                            job_id, expected_owner=owner):
                        last_confirmed = time.monotonic()
                        continue
                    lost_ownership.set()
                    logger.warning(
                        "Job '%s': fire claim ownership lost; interrupting stale run",
                        job_id)
                    return
                last_confirmed = time.monotonic()
            except Exception:
                logger.debug("Job '%s': fire_claim heartbeat failed", job_id, exc_info=True)
                if (
                    time.monotonic() - last_confirmed
                    >= _FIRE_CLAIM_HEARTBEAT_GRACE_SECONDS
                ):
                    lost_ownership.set()
                    logger.warning(
                        "Job '%s': fire_claim could not be renewed within %.1fs; "
                        "interrupting uncertain run",
                        job_id,
                        _FIRE_CLAIM_HEARTBEAT_GRACE_SECONDS)
                    return

    heartbeat_thread = _start_heartbeat_thread(
        _heartbeat_loop, "cron-fire-claim-heartbeat",
        lambda: logger.warning(
            "Job '%s': could not start fire_claim heartbeat", job_id, exc_info=True))
    if heartbeat_thread is None:
        _finish_unstarted("Fire claim heartbeat could not be started; execution was not run.")
        return True

    try:
        return run(lost_ownership)
    finally:
        stop.set()
        heartbeat_thread.join(timeout=1.0)


def run_one_job(
    job: dict, *, adapters=None, loop=None, verbose: bool = False,
    extra_prompt: Optional[str] = None, cancel_event: Optional[_CancelEventLike] = None,
) -> bool:
    """Run ONE due job end-to-end: execute → save output → deliver → mark. Shared by the built-in
    ticker and external providers' ``fire_due``; does NOT decide due-ness or acquire the initial
    claim (callers use the store CAS) but keeps it alive. True if processed (a job failure is
    recorded via ``mark_job_run``), False only if processing raised. ``cancel_event``: optional
    transport-level cancel (dashboard drain)."""
    # Every gateway path (built-in scheduler, external providers, and direct
    # API fires) crosses this seam.  Ensure the detached worker has a durable
    # attempt to adopt before any launch can occur.
    if not job.get("execution_id"):
        execution = create_execution(
            job["id"], source="direct", scheduled_instant=job.get("_scheduled_instant"))
        job["execution_id"] = execution["id"]

    execution_id = str(job["execution_id"])
    note_cron_execution(job)
    external_owner = os.environ.get("_HERMES_CRON_EXTERNAL_WORKER") == execution_id
    if not external_owner:
        try:
            handed_off = _launch_external_cron_worker(job)
        except Exception as handoff_error:
            # Arbitrary waiter errors must not claim dispatch failure or resend
            # a worker's notice. A recovered unknown execution is different:
            # its worker never committed a terminal outcome.
            post_handoff = isinstance(handoff_error, _ExternalWorkerPostHandoffError)
            stage = "failed after handoff" if post_handoff else "dispatch failed"
            error = f"Restart-safe cron worker {stage}: {handoff_error}"
            if post_handoff:
                from cron.scheduler_worker_failure import record_unknown_worker_outcome

                if record_unknown_worker_outcome(job, error=str(handoff_error), adapters=adapters, loop=loop):
                    return True
            logger.error("Job '%s': %s", job["id"], error)
            claim = job.get("fire_claim")
            owner = str(claim.get("by") or "") if isinstance(claim, dict) else ""
            delivery_error = delivery_outcome = None
            try:
                # A pre-handoff dispatch failure is a job failure like any other: it
                # must open an incident and leave through the job's failure lane
                # (#123401). Without this the outage is silent — no cron_incidents
                # row, no ping — while executions.db keeps piling up failed rows.
                if not post_handoff:
                    # Returns before _run_one_job_body / record_unknown_worker_outcome install the scope; get_secret fails closed without one under multiplex.
                    with _fire_secret_scope():
                        delivery_error, delivery_outcome = _deliver_crash_failure(
                            job, error, adapters=adapters, loop=loop)
                from cron.unreachable_retry import is_retry_run
                mark_job_run(
                    job["id"],
                    False,
                    error,
                    delivery_error=delivery_error,
                    **({"expected_fire_owner": owner} if owner else {}),
                    # A ladder re-run's occurrence already counted toward repeat.
                    **({"ladder_rung": True} if is_retry_run(job) else {}),
                )
            finally:
                finish_execution(
                    execution_id, success=False, error=error,
                    delivery_outcome=delivery_outcome)
            return True
        if handed_off:
            from cron.scheduler_worker_failure import record_unknown_worker_outcome

            record_unknown_worker_outcome(job, adapters=adapters, loop=loop)
            return True
    if extra_prompt is None:
        # Gateway-forwarded manual run stamps its prompt on the job via trigger_job; the fire that
        # consumes the manual occurrence picks it up here. Single-fire: mark_job_run clears it.
        _stamped = job.get("manual_run_prompt")
        if _stamped and job.get("manual_run_at"):
            extra_prompt = str(_stamped)
    claim = job.get("fire_claim")
    fire_owner = str(claim.get("by") or "") if isinstance(claim, dict) else ""
    execution_token = object()
    profile_home = _get_hermes_home().resolve()
    _fire_key = _inflight_key(job["id"])
    with _running_lock:
        _running_fire_owners.setdefault(_fire_key, {})[execution_token] = (
            fire_owner or None, profile_home)
    try:
        with self_removal_delivery_scope(job["id"]):
            return _run_with_fire_claim_heartbeat(
                job,
                lambda lost_ownership: _run_one_job_body(
                    job,
                    adapters=adapters,
                    loop=loop,
                    verbose=verbose,
                    extra_prompt=extra_prompt,
                    claim_lost=lost_ownership,
                    transport_cancel=cancel_event,
                    execution_token=execution_token))
    finally:
        with _running_lock:
            executions = _running_fire_owners.get(_fire_key)
            if executions is not None:
                executions.pop(execution_token, None)
                if not executions:
                    _running_fire_owners.pop(_fire_key, None)


_OWNERSHIP_LOST_INTERRUPTED = "Interrupted by shutdown before terminal completion."


def _record_fire_ownership_lost(
    job: dict, fire_owner: Optional[str], execution_id: str,
) -> None:
    """Bookkeeping after fire-claim ownership loss. A transport-level cancel (dashboard drain) is
    not a real loss — we still own the claim, so record the interruption via the owner-fenced
    terminal write instead of leaving fire_claim/last_status stale; otherwise discard.
    An interrupted ladder re-run re-ran an occurrence that already counted, so its terminal
    write must not spend another repeat slot (same as every other terminal path)."""
    from cron.unreachable_retry import is_retry_run
    job_id = job["id"]
    if fire_owner is not None and heartbeat_fire_claim(job_id, expected_owner=fire_owner):
        mark_job_run(
            job_id, False, _OWNERSHIP_LOST_INTERRUPTED, expected_fire_owner=fire_owner,
            **({"ladder_rung": True} if is_retry_run(job) else {}),
        )
        finish_execution(execution_id, success=False, error=_OWNERSHIP_LOST_INTERRUPTED)
    else:
        finish_lost_execution(
            execution_id, "Fire claim ownership lost; stale result was discarded.")


def _compose_run_delivery(
    job: dict, *, success: bool, error, final_response: str, output_file,
    agent_declared: bool = False,
) -> tuple[str, bool, bool, bool, Optional[str]]:
    """Text to deliver for a finished run. Returns ``(deliver_content, blocked_config,
    silent_alert, incident_acked, failure_incident_id)``; ``silent_alert``: an alert-once marker
    says the operator was already told, deliver nothing. ``agent_declared``: *error* is the
    agent's own ``[CRON_FAILURE]`` evidence, delivered verbatim."""
    err = str(error) if error else ""
    # Failed jobs always deliver, except blocked-config runs, which alert exactly ONCE.
    blocked_config_silent = BLOCKED_CONFIG_SILENT_MARKER in err
    blocked_config = blocked_config_silent or BLOCKED_CONFIG_MARKER in err
    incident_acked = False
    failure_incident_id = None
    if blocked_config and not success:
        # Bypass the generic failure summarizer (its auth/timeout heuristics would mislabel this).
        _pf_text = re.sub(r"\[blocked_config[^\]]*\]\s*", "", err).strip()
        from cron.scheduler_failure_copy import blocked_config_notice
        deliver_content = blocked_config_notice(job.get("name") or job["id"], _pf_text)
    elif success:
        deliver_content = _strip_report_preamble(job, final_response)
        _resolve_incidents_for_recovered_job(job)
    else:
        # Record the job+error signature once; withhold the per-run ping while the operator
        # already acked it (closed) or was already told (alerted, inside the reminder cooldown).
        # Best-effort: a ledger failure never breaks delivery.
        incident_acked, failure_incident_id = _upsert_incident_for_failure(
            job, error or "", output_file=output_file
        )
        if incident_acked:
            deliver_content = ""
        elif agent_declared:
            # The agent already diagnosed the failure in prose; the summarizer's substring
            # heuristics would re-diagnose it ("timed out" -> blame the model service, "401" ->
            # "sign in again") and attach the wrong remediation. Deliver the evidence as-is.
            from cron.scheduler_failure_copy import generic_failure_notice
            deliver_content = generic_failure_notice(
                job.get("name") or job["id"], job["id"], err.strip().rstrip("."),
            ) + _failure_streak_nudge(job)
        else:
            from cron.quota_hold import hold_notice
            deliver_content = (
                _summarize_cron_failure_for_delivery(job, error) + _failure_streak_nudge(job)
                # The one alert on entering a provider-window hold says so (#89376).
                + hold_notice(job, job.get("_quota_hold_seconds"))
            )
    return deliver_content, blocked_config, blocked_config_silent, incident_acked, failure_incident_id


class _FireClaimLostDuringSideEffect(Exception):
    """Raised inside a side-effect fence when the durable fire claim is no longer ours."""


class _FireOwnership:
    """Fire-claim ownership checks for one run (``owner`` is None when the job carries no claim)."""

    def __init__(
        self, job: dict, claim_lost: Optional[_CancelEventLike] = None,
        transport_cancel: Optional[_CancelEventLike] = None,
        operator_cancel: Optional[_CancelEventLike] = None,
    ):
        self.job = job
        # Two handles: the heartbeat's raw ``lost_ownership`` event and the caller's transport
        # ``cancel_event``. A sampled miss latches on the raw one only — the combined view's
        # ``set()`` would propagate into the transport event this run does not own (#105861).
        self.claim_lost = claim_lost
        self.transport_cancel = transport_cancel
        self.operator_cancel = operator_cancel
        # ``operator_cancel`` (``hermes cron cancel``) is a THIRD source, deliberately not folded
        # into ``transport_cancel``: only a transport cancel counts as claim loss for bookkeeping,
        # while an operator cancel is a real outcome this run records itself.
        # What ``run_job`` receives as its ``cancel_event``: any source cancels the run.
        self.cancel_event: Optional[_CancelEventLike] = (
            _CombinedCancelEvent(claim_lost, transport_cancel, operator_cancel)
            if claim_lost is not None or transport_cancel is not None or operator_cancel is not None
            else None)
        claim = job.get("fire_claim")
        self.owner = str(claim.get("by") or "") if isinstance(claim, dict) else None

    def transport_cancelled(self) -> bool:
        return self.transport_cancel is not None and self.transport_cancel.is_set()

    def operator_cancelled(self) -> bool:
        return self.operator_cancel is not None and self.operator_cancel.is_set()

    def side_effect_fence(self):
        if self.owner is None:
            return contextlib.nullcontext(True)
        return fire_claim_fence(self.job["id"], expected_owner=self.owner)

    def lost(self) -> bool:
        if self.transport_cancelled():
            return True
        if self.owner is None:
            return False
        if self_removal_delivery_allowed(self.job["id"]):
            # The run deleted its own record; there is no claim left to re-resolve.
            return False
        # The heartbeat's latched miss is one sample, not the verdict (#113357): the store is
        # re-checked here, and a claim that still validates keeps the run's real outcome. The
        # owner-fenced mark_job_run / fire_claim_fence remain the authority for side effects.
        latched = self.claim_lost is not None and self.claim_lost.is_set()
        try:
            if heartbeat_fire_claim(self.job["id"], expected_owner=self.owner):
                return False
        except Exception:
            logger.debug(
                "Job '%s': fire_claim ownership validation failed", self.job["id"], exc_info=True)
            # Unreachable store after a latched miss stays fail-closed; a first miss is best-effort.
            return latched
        if self.claim_lost is not None:
            self.claim_lost.set()
        return True


@dataclass
class _RunDelivery:
    """Mutable outcome of the save/compose/deliver phase, read back by the bookkeeping tail."""
    job: dict
    success: bool
    error: Optional[str]
    delivery_attempted: bool = False
    delivery_error: Optional[str] = None
    should_deliver: bool = False
    unresolved_origin: bool = False
    blocked_config: bool = False
    # True when ``error`` is the agent's own ``[CRON_FAILURE]`` evidence rather than a runtime
    # error string, so composition must not run it through the provider-error heuristics.
    agent_declared: bool = False
    incident_acked: bool = False
    failure_incident_id: Optional[str] = None
    side_effect_ownership_lost: bool = False


def _save_compose_deliver(
    d: _RunDelivery, fence: _FireOwnership, final_response: str, output: str, *,
    adapters, loop, verbose: bool, execution_token,
) -> None:
    """Save output, compose the notice and deliver it (both side effects run under the fire-claim
    fence; a lost claim raises ``_FireClaimLostDuringSideEffect`` for the caller)."""
    job = d.job
    with fence.side_effect_fence() as owns_output:
        if not owns_output:
            raise _FireClaimLostDuringSideEffect
        # remove_job() already deleted this job's output dir; saving would re-create an orphan.
        output_file = (
            None if self_removal_delivery_allowed(job["id"])
            else save_job_output(job["id"], output))
    if verbose and output_file is not None:
        logger.info("Output saved to: %s", output_file)

    # A shutdown-killed tool subprocess can leave a plausible final_response from truncated
    # output; force the honest "interrupted" failure path. Peek-only (consumed later).
    if d.success and _is_interrupted(job["id"], execution_token):
        d.success = False
        d.error = (
            "Interrupted by gateway shutdown before the run finished "
            "(tool subprocess was killed mid-flight)."
        )

    (
        deliver_content, d.blocked_config, _silent_alert, d.incident_acked, d.failure_incident_id,
    ) = _compose_run_delivery(
        job, success=d.success, error=d.error, final_response=final_response,
        output_file=output_file, agent_declared=d.agent_declared)
    # Whitespace-only == empty: skip delivery; the guard below marks it a soft failure.
    d.should_deliver = bool(deliver_content.strip()) and not _silent_alert
    if d.should_deliver and not d.success and job.get("_model_unreachable"):
        # The model was never reached and a bounded automatic re-run will be scheduled
        # (cron/unreachable_retry.py): hold the failure notice — the re-run either
        # delivers the real result or, once the ladder is exhausted, the next failure
        # alerts normally. Mirrors Cowork's silent 5/15/30-minute re-runs.
        from cron.unreachable_retry import will_retry
        if will_retry(job):
            d.should_deliver = False
            logger.info(
                "Job '%s': suppressing failure notice — automatic re-run pending", job["id"])
    # Not a substring check: bare "SILENT"/"NO_REPLY" or a report quoting "[SILENT]" must
    # not be swallowed; bracketed-prefix / trailing-line tolerance is kept.
    if d.should_deliver and d.success and _is_cron_silence_response(deliver_content):
        # Cron silence suppression — see _is_cron_silence_response. Replaces the old `SILENT_MARKER in
        # ...upper()` substring check, which both leaked bracketless near-markers ("SILENT" / "NO_REPLY")
        # and wrongly swallowed a real report that merely quoted "[SILENT]" mid-sentence (#51438, #46917).
        logger.info("Job '%s': agent returned %s — skipping delivery", job["id"], SILENT_MARKER)
        d.should_deliver = False

    if d.should_deliver and fence.lost():
        d.should_deliver = False
        logger.warning("Job '%s': skipping delivery after fire claim ownership loss", job["id"])

    if not d.should_deliver:
        return
    # The lane the notice is (or would be) routed through: failure_deliver on a failure (NS-788).
    lane = _normalize_deliver_value(_delivery_lane_value(job, for_failure=not d.success))
    d.unresolved_origin = lane == "origin" and not _resolve_delivery_targets(
        job, for_failure=not d.success)
    execution_id = job.get('execution_id')
    if execution_id and not job.get('no_agent'):
        from cron.delivery_queue import enqueue
        # Nothing to send: an origin-less job is ``not_configured``, and ``local``/``none`` are an
        # explicit no-delivery choice — never a queued "delivery". A queued ``none`` run resolved zero
        # targets, so the drain booked the row "delivered" and the ledger copied that, over-crediting
        # every file-only LLM job (2026-11-13: arxiv-research-scan, daily-trace-mining). ``none`` is
        # already what the classifier records for these runs; this stops the enqueue from overriding it.
        if d.unresolved_origin or lane in ("local", "none"):
            return
        queued_job = dict(job)
        if d.failure_incident_id:
            queued_job["_failure_incident_id"] = d.failure_incident_id
        # The queue row IS the send: publish it under the same fence as a direct send, so a claim
        # stolen after the lost() sample above cannot leave this stale fire's notice queued.
        with fence.side_effect_fence() as owns_delivery:
            if not owns_delivery:
                raise _FireClaimLostDuringSideEffect
            queued = enqueue(execution_id, queued_job, deliver_content, for_failure=not d.success)
            # The queue owns this send even if subsequent bookkeeping fails.
            d.delivery_attempted = True
        job['last_delivery_queued'] = {'canonical': {'status': queued['status'], 'execution_id': execution_id}}
        return
    try:
        with fence.side_effect_fence() as owns_delivery:
            if not owns_delivery:
                raise _FireClaimLostDuringSideEffect
            d.delivery_attempted = True
            d.delivery_error = _deliver_result(
                job,
                deliver_content,
                adapters=adapters,
                loop=loop,
                # Failure summaries (and drift/blocked-config alerts composed into deliver_content
                # on the failure path) honor the job's failure_deliver override (NS-788).
                for_failure=not d.success,
            )
    except Exception as de:
        if isinstance(de, _FireClaimLostDuringSideEffect):
            raise
        d.delivery_error = str(de)
        logger.error("Delivery failed for job %s: %s", job["id"], de)


def _deliver_crash_failure(
    job: dict, err_text: str, *, adapters, loop,
) -> tuple[Optional[str], str]:
    """Failure notice for a run that raised out of run_job. Returns (delivery_error, outcome)."""
    normalized_deliver = _normalize_deliver_value(_delivery_lane_value(job, for_failure=True))
    # Same ack gate as the normal failure delivery: acked signatures stay silent here too.
    incident_acked, failure_incident_id = _upsert_incident_for_failure(job, err_text)
    if incident_acked:
        return None, "suppressed_acked"
    delivery_error = None
    try:
        delivery_error = _deliver_result(
            job,
            # Same text as the normal failure delivery: this run also counts toward
            # failure_streak, so the nudge must leave through here too.
            _summarize_cron_failure_for_delivery(job, err_text) + _failure_streak_nudge(job),
            adapters=adapters,
            loop=loop,
            for_failure=True,
        )
    except Exception as delivery_exc:
        delivery_error = str(delivery_exc)
        logger.error("Delivery failed for job %s: %s", job["id"], delivery_exc)
    unresolved_origin = bool(
        not delivery_error
        and normalized_deliver == "origin"
        and not _resolve_delivery_targets(job, for_failure=True)
    )
    delivery_outcome = _classify_delivery_outcome(
        delivery_error=delivery_error, should_deliver=True, unresolved_origin=unresolved_origin,
        normalized_deliver=normalized_deliver, incident_acked=False, success=False,
        delivery_queued=job.get("last_delivery_queued"),
        notification_suppressed=bool(job.get("_notification_all_targets_suppressed")))
    if delivery_outcome in ("delivered", "not_configured"):
        _mark_incident_alerted(failure_incident_id)
    return delivery_error, delivery_outcome



def _install_fire_secret_scope() -> tuple[contextvars.Token, Optional[contextvars.Token]]:
    """Install the firing profile's secret scope for the span ``_run_one_job_body`` runs, delivery
    included, and return the tokens ``_reset_fire_secret_scope`` needs.

    Hydrate the profile's external secret sources BEFORE freezing the scope — the order
    gateway/run.py and the external cron worker already use: ``build_profile_secret_scope`` only
    READS the per-home source map, so a scope frozen first would carry no vault-backed value.

    For a fire routed to a profile other than the process's own (``routed_profile_fire`` on the
    fire's home — every entry point: ticker, dashboard Run now, CLI) also run under multiplex semantics — for
    exactly this span and no wider. The desktop backend ticks every local profile from a process
    that is not a multiplexer, so nothing else isolates that fire; and switching the context on
    here rather than at the tick means no read is ever fail-closed without a scope to read — the
    restart-safe handoff in ``run_one_job`` runs before this and keeps today's semantics (#107692).
    """
    from agent.secret_scope import set_multiplex_context, set_secret_scope
    from cron.scheduler_provider import routed_profile_fire
    from hermes_cli.env_loader import hydrate_profile_secret_sources
    from tui_gateway.launch_profile_policy import owner_secret_scope

    home = Path(_get_hermes_home())
    hydrate_profile_secret_sources(home)
    scope_token = set_secret_scope(owner_secret_scope(home), profile_home=str(home))
    context_token = set_multiplex_context(True) if routed_profile_fire() else None
    return scope_token, context_token


def _reset_fire_secret_scope(tokens: tuple[contextvars.Token, Optional[contextvars.Token]]) -> None:
    """Undo ``_install_fire_secret_scope`` — the context first, so multiplex semantics never
    outlive the scope they depend on."""
    from agent.secret_scope import reset_multiplex_context, reset_secret_scope

    scope_token, context_token = tokens
    if context_token is not None:
        reset_multiplex_context(context_token)
    reset_secret_scope(scope_token)


@contextlib.contextmanager
def _fire_secret_scope():
    """``_install_fire_secret_scope`` for the ``with`` block, reset on the way out."""
    tokens = _install_fire_secret_scope()
    try:
        yield
    finally:
        _reset_fire_secret_scope(tokens)


def _start_owned_run(job: dict, execution_id: str) -> Optional[contextvars.Token]:
    """Win the run's ``claimed`` → ``running`` CAS and bind its cron identity; ``None`` when the run
    lost ownership first. A restart-safe worker already won it by adopting the row."""
    if os.environ.get("_HERMES_CRON_EXTERNAL_WORKER") == execution_id:
        record = get_execution(execution_id)
    elif (record := mark_execution_running(execution_id)) is None:
        return None
    return enter_cron_execution(job, execution_id, record or {})


def _apply_agent_failure_marker(job: dict, success: bool, error, final_response):
    """An agent can finish its own turn after a delegated child has failed. Let it explicitly
    declare that semantic failure so the existing failure path updates status, streaks, ledger,
    and notification routing instead of recording a false healthy result.

    Returns ``(success, error, agent_declared)``."""
    if success and not job.get("no_agent"):
        marker_error = _cron_failure_marker_error(final_response)
        if marker_error is not None:
            return False, marker_error, True
    return success, error, False


def _run_one_job_body(
    job: dict, *, adapters=None, loop=None, verbose: bool = False,
    extra_prompt: Optional[str] = None, claim_lost: Optional[_CancelEventLike] = None,
    transport_cancel: Optional[_CancelEventLike] = None,
    execution_token: Optional[object] = None,
) -> bool:
    execution_id = job.get("execution_id")
    if not execution_id:
        execution_id = create_execution(
            job["id"], source="direct", scheduled_instant=job.get("_scheduled_instant"))["id"]
    job = dict(job, execution_id=execution_id)
    # The execution id is resolved BEFORE the fence so ``hermes cron cancel`` can join the same
    # cancel seam: the marker it writes is polled by whichever process owns this attempt.
    fence = _FireOwnership(job, claim_lost, transport_cancel, CancelRequest(execution_id))
    fire_owner = fence.owner
    _side_effect_fence = fence.side_effect_fence
    _fire_claim_ownership_lost = fence.lost

    delivery_attempted = False
    delivery_error = None

    _fire_scope_tokens = None
    _terminal_scope_token = None
    _identity_token = None
    try:
        # get_secret() fails closed outside a scope; the ticker thread has none. Delivery adapters
        # resolve credentials, so the scope must span delivery too (reset in the outer finally) —
        # including the crash notice in the except below when claim_dispatch or
        # mark_execution_running raises, so install it before either.
        _fire_scope_tokens = _install_fire_secret_scope()
        # Commit a finite one-shot's dispatch BEFORE its side effect so a tick dying mid-run cannot
        # re-fire it forever on restart. No-op for recurring/infinite jobs (at-most-times).
        # This lives here in the shared body so BOTH the built-in ticker and the external provider (Chronos
        # fire_due) get at-most-times semantics. See #38758.
        if not claim_dispatch(job["id"]):
            logger.info(
                "Job '%s': one-shot dispatch limit reached — skipping",
                job.get("name", job["id"]))
            finish_execution(
                execution_id, success=False,
                error="Dispatch claim rejected; execution was not started.")
            return True  # not an error — already handled/removed

        # Claimed durably before dispatch; becomes running only right before the actual run.
        # Detached workers transition to running while adopting; in-process paths must win the
        # claimed->running CAS here before any user script or agent side effect may begin.
        # The identity plugins read via ctx.current_cron_execution() is bound only on that win.
        _identity_token = _start_owned_run(job, execution_id)
        if _identity_token is None:
            logger.warning("Cron job %s lost execution ownership before start; skipping", job["id"])
            return True

        # Bind the firing profile's COMPLETE terminal policy for this fire — agent build, run, delivery
        # and bookkeeping (gateway/run.py _profile_runtime_scope does the same per turn) — else the
        # ticker reads process-global TERMINAL_* env another profile pinned (#68559, #98581). A
        # malformed policy installs a refusal scope: terminal execution raises instead.
        from tools.terminal_scope import (
            install_profile_terminal_scope)

        _terminal_scope_token = install_profile_terminal_scope(_get_hermes_home())
        # Defer agent teardown until AFTER delivery: closing first races the live send against a
        # torn-down async client (#58720). run_job hands the agent back via this list instead.
        _deferred_agents: list = []

        def _teardown_deferred() -> None:
            # run_job's finally still hands back the agent when it raises; tear it down here so a failed run
            # never leaks its async resources (#10200), then re-raise into the outer handler. BaseException
            # (not just Exception) so a KeyboardInterrupt/SystemExit mid-run still triggers teardown before
            # propagating.
            # Tear down the deferred agent(s) now that save + delivery have run (or raised). Must happen on
            # every path so cron agents never leak their subprocesses/clients (#10200).
            for _deferred_agent in _deferred_agents:
                _teardown_cron_agent(_deferred_agent, job["id"])

        _run_kwargs = {
            "defer_agent_teardown": _deferred_agents,
            "extra_prompt": extra_prompt,
            "execution_id": execution_id}
        if fence.cancel_event is not None:
            _run_kwargs["cancel_event"] = fence.cancel_event
        outcome = _run_job_unless_cancelled(
            run_job, job, _run_kwargs, _teardown_deferred, fence, execution_id, fire_owner)
        if outcome is None:  # an operator cancel stopped it and is already booked
            return True
        success, output, final_response, error = outcome

        if _fire_claim_ownership_lost():
            _teardown_deferred()
            _record_fire_ownership_lost(job, fire_owner, execution_id)
            return True

        success, error, agent_declared = _apply_agent_failure_marker(job, success, error, final_response)

        # Agent is still live through delivery; wrap ALL of save/compose/deliver in try/finally so a
        # raise anywhere still tears the deferred agent down.
        d = _RunDelivery(job=job, success=success, error=error, agent_declared=agent_declared)
        try:
            _save_compose_deliver(
                d, fence, final_response, output, adapters=adapters, loop=loop, verbose=verbose,
                execution_token=execution_token)
        except _FireClaimLostDuringSideEffect:
            d.side_effect_ownership_lost = True
        finally:
            delivery_attempted, delivery_error = d.delivery_attempted, d.delivery_error
            # Every path must tear down deferred agent(s) so they never leak subprocesses/clients.
            _teardown_deferred()

        if d.side_effect_ownership_lost:
            # The claim died inside a side-effect fence: the side effect did NOT complete.
            _record_fire_ownership_lost(job, fire_owner, execution_id)
            return True

        from cron.scheduler_bookkeeping import fail_empty_response
        fail_empty_response(d, final_response)

        if _fire_claim_ownership_lost():
            # #105861: the claim check is one sample; a miss AFTER a completed delivery must not
            # overwrite the delivered run's terminal status — ok, or a failure whose notice already
            # left with its real error — so fall through to finish_completed_run, whose owner-fenced
            # mark_job_run is authoritative either way. An explicit transport cancel stays fail-closed.
            transport_cancelled = fence.transport_cancelled()
            if d.delivery_attempted and not d.delivery_error and not transport_cancelled:
                logger.warning(
                    "Job '%s': fire claim ownership lost after completed delivery; "
                    "recording the delivered run's terminal status",
                    job["id"])
            else:
                if transport_cancelled:
                    logger.warning(
                        "Job '%s': transport cancellation arrived before terminal completion; "
                        "recording the interrupted run",
                        job["id"])
                _record_fire_ownership_lost(job, fire_owner, execution_id)
                return True

        if _consume_interrupted_flag(job["id"], execution_token):
            from cron.scheduler_bookkeeping import finish_interrupted_run
            finish_interrupted_run(job, execution_id, delivery_error)
            return True

        from cron.scheduler_bookkeeping import finish_completed_run
        return finish_completed_run(d, fire_owner, execution_id)

    except BaseException as e:
        from cron.scheduler_authority import CronExecutionUnknown
        if isinstance(e, CronExecutionUnknown):
            from cron.executions import give_up_execution
            from cron.jobs_error_text import sanitize_persisted_error
            from cron.scheduler_authority import pause_for_unknown
            # One sanitized string for both stores: _lift_pause matches the pause by its reason.
            reason = sanitize_persisted_error(str(e)) or "unverified admission"
            pause_for_unknown(job["id"], execution_id, reason)
            give_up_execution(execution_id, reason=reason)
            logger.error("Cron %s paused with unverified admission: %s", job["id"], e)
            return False
        # BaseException, not Exception: CancelledError/KeyboardInterrupt/SystemExit propagate here.
        # Without mark_job_run(False) a finite one-shot is wedged: claim_dispatch consumed
        # repeat.completed but last_run_at is never written. Record first, then re-raise
        # non-Exception. Owner fencing still applies.
        # BaseException, not Exception (#73973): the inner run_job handler re-raises CancelledError /
        # KeyboardInterrupt / SystemExit after agent teardown, and none of those are Exception subclasses.
        # If they escape without mark_job_run(False), a finite one-shot is left wedged — claim_dispatch()
        # already consumed repeat.completed, but last_run_at is never written, so the job sits in state
        # "scheduled" until the run-claim TTL expires and the dispatch-limit guard removes it with no output
        # and no error. Owner fencing still applies: a stale worker must not record over a replacement claim
        # owner.
        _err_text = str(e) or type(e).__name__
        # A config backend outage (a SystemExit by design) fails this fire, never the ticker.
        contained = isinstance(e, (Exception, ConfigBackendUnavailable))
        logger.error(
            "Error processing job %s: %s",
            job["id"],
            _err_text,
            exc_info=(type(e), e, e.__traceback__))
        delivery_outcome = "suppressed"
        # Owner fencing: a stale worker whose claim was taken over (or transport-cancelled) must not
        # send a failure alert on top of the replacement run's; fall through to fenced bookkeeping.
        if (
            contained
            and not delivery_attempted
            and not isinstance(e, _FireClaimLostDuringSideEffect)
            and not _fire_claim_ownership_lost()
        ):
            delivery_error, delivery_outcome = _deliver_crash_failure(
                job, _err_text, adapters=adapters, loop=loop)
        try:
            if (
                not _consume_interrupted_flag(job["id"], execution_token)
                and not self_removal_delivery_allowed(job["id"])  # no record left to mark
            ):
                mark_kwargs = {}
                if fire_owner is not None:
                    mark_kwargs["expected_fire_owner"] = fire_owner
                if contained:
                    mark_kwargs["delivery_error"] = delivery_error
                from cron.unreachable_retry import is_retry_run
                if is_retry_run(job):
                    # A crashed ladder re-run: its occurrence already counted toward repeat.
                    mark_kwargs["ladder_rung"] = True
                mark_job_run(job["id"], False, _err_text, **mark_kwargs)
        except Exception as record_err:
            # Never let bookkeeping mask the original interruption.
            logger.error("Failed to record interrupted run for job %s: %s", job["id"], record_err)
        try:
            finish_execution(
                execution_id, success=False, error=_err_text, delivery_outcome=delivery_outcome)
        except Exception as record_err:
            logger.error("Failed to finish execution record for job %s: %s", job["id"], record_err)
        if not contained:
            raise
        return False
    finally:
        # Function-level on purpose: must scope delivery, deferred teardown, claim-loss handling and
        # bookkeeping — not just run_job. Do not move into the run block's finally.
        # The attempt is over either way, so its cancel marker goes with it — an unread marker
        # would otherwise sit in the cancels dir until the TTL prune.
        clear_cancel(execution_id)
        exit_cron_execution(_identity_token)
        if _fire_scope_tokens is not None:
            _reset_fire_secret_scope(_fire_scope_tokens)
        if _terminal_scope_token is not None:
            from tools.terminal_scope import reset_terminal_scope

            reset_terminal_scope(_terminal_scope_token)


def _wait_for_external_cron_worker_body(
    process: subprocess.Popen,
    *,
    execution_id: str,
    stderr_path: Optional[Path] = None,
) -> bool:
    """Preserve ``run_one_job``'s synchronous contract after handoff.

    The worker owns the durable execution and survives this gateway process.
    The caller nevertheless waits while it remains alive so manual/background
    callers do not release their in-process guard or report stale job state.
    A gateway replacement may kill this waiter; it does not kill the scoped
    worker or change its ledger ownership.
    """
    def _is_terminal() -> bool:
        current = get_execution(execution_id)
        return bool(current and current.get("status") in _TERMINAL_STATES)

    # The worker commits its terminal row before its process exits, so exit is
    # the correct wakeup.  Each ledger read opens a connection and re-runs
    # schema init; polling it at 50ms for an hours-long agent run is ~72k
    # opens/hour of pure contention with the worker's own writes.
    while True:
        try:
            returncode = process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            if not _is_terminal():
                continue
            # Recovery can win between the timeout and this ledger read. If
            # the worker has since exited, consume its diagnostics below before
            # cleanup; only a still-live terminal worker needs background reaping.
            returncode = process.poll()
            if returncode is None:
                from cron.scheduler_detached_worker import reap_terminal_worker_in_background

                reap_terminal_worker_in_background(process)
                return True
        # The worker can commit its terminal row and exit between the first
        # read and wait(). Re-read the exact attempt before declaring that
        # it died without terminalizing.
        current = get_execution(execution_id)
        if current and current.get("status") in FIRER_FINISHED_STATES:
            return True
        # If the adopted worker died without terminalizing, its owner is
        # now provably gone. Recover to ``unknown`` rather than routing the
        # exception through the pre-handoff dispatch-failure path, which
        # would falsely assert that no side effect could have happened.
        #
        # Record the cause THIS waiter observed instead of letting the blanket
        # sweep stamp "Scheduler restarted ...", and then RAISE: the sweep leaves
        # the row terminal, so returning success here made run_one_job skip
        # mark_job_run entirely and the job's fire claim outlived its lost
        # execution, refusing the next manual fire with "Job is already being
        # fired" (#128509). Raising routes the existing post-handoff bookkeeping
        # instead: retire the claim and report the uncertain run, not a pre-dispatch failure.
        from cron.scheduler_worker_failure import external_worker_exited_reason

        reason = external_worker_exited_reason(returncode)
        if not terminalize_dead_owner(execution_id, reason=reason):
            recover_interrupted_executions()
            # A concurrent sweep may have won the unknown transition. Still
            # surface this waiter's exit code and stderr instead of discarding them.
            current = get_execution(execution_id)
            if current and current.get("status") in FIRER_FINISHED_STATES:
                return True
        stderr_tail = ""
        if stderr_path is not None:
            from cron.scheduler_diagnostics import external_worker_stderr_tail

            stderr_tail = external_worker_stderr_tail(stderr_path)
        raise RuntimeError(f"{reason}{stderr_tail}")


class _ExternalWorkerPostHandoffError(RuntimeError):
    """The waiter failed after the worker was spawned and may own the execution."""


def _wait_for_external_cron_worker(
    process: subprocess.Popen,
    *,
    execution_id: str,
    job_id: Optional[str] = None,
    handoff_files: tuple[Path, ...] = (),
    stderr_path: Optional[Path] = None,
) -> bool:
    try:
        return _wait_for_external_cron_worker_body(
            process, execution_id=execution_id, stderr_path=stderr_path
        )
    except Exception as wait_error:
        raise _ExternalWorkerPostHandoffError(str(wait_error)) from wait_error
    finally:
        if job_id is not None:
            _key = _inflight_key(job_id)
            with _running_lock:
                _restart_safe_waiter_job_ids.discard(_key)
                _scope_isolated_job_ids.discard(_key)
        # The execution is terminal or its worker is dead: nobody will read a
        # payload or acknowledgement left behind by a late/unread handoff.
        for stale in handoff_files:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass


def _launch_external_cron_worker(job: dict) -> bool:
    """Launch *job* outside the managed gateway process when required.

    Returns ``False`` outside a managed systemd gateway (in-process path).  In
    managed topology the job always goes to an external worker with the #101940
    ownership handoff: in a transient user scope, or — when no user D-Bus
    session exists and ``cron.require_restart_safe_scope`` is false — as a
    direct subprocess (process separation kept, cgroup isolation lost).

    A fire routed to a profile other than the process's own is multiplexed at THIS boundary too.
    ``run_one_job`` switches the context on in ``_install_fire_secret_scope``, which runs AFTER
    this handoff, so a routed desktop fire on the managed path serialized ``multiplex_active=False``
    and built the worker environment with the launch profile's residue and no scrub (review on
    f5f88d5058). Enable it for exactly this span; the worker then re-establishes it from the payload.
    """
    execution_id = str(job["execution_id"])
    job_id = str(job["id"])
    handoff_dir = _get_hermes_home() / "cron" / "external-workers"
    payload_path = handoff_dir / f"{execution_id}.json"
    ack_path = handoff_dir / f"{execution_id}.ready"
    # Captured so a worker that dies before its acknowledgement can name the cause (#112729).
    stderr_path = handoff_dir / f"{execution_id}.stderr"
    command = [
        sys.executable,
        "-m",
        "cron.scheduler",
        "--external-worker-file",
        str(payload_path),
        "--ack-file",
        str(ack_path),
    ]

    from agent.secret_scope import is_multiplex_active
    from cron.scheduler_provider import routed_profile_fire
    from tools.environments.local import build_subprocess_env, strip_launch_profile_env
    from tools.process_registry import (
        restart_safe_gateway_child_argv,
        scoped_spawn_lost_user_bus,
        systemd_user_bus_env,
    )

    # A fire routed to another profile is multiplexed at this handoff even when the process flag is
    # off (the desktop ticker is not a multiplexer): the payload says so, and the worker env is built
    # under that context so the scrub and the launch-residue strip both apply. The context is set
    # for exactly the env build; nothing else here reads it.
    multiplex_active = is_multiplex_active() or routed_profile_fire()
    try:
        require_restart_safe_scope = bool(
            (load_config_readonly().get("cron") or {}).get("require_restart_safe_scope", False)
        )
    except Exception:
        require_restart_safe_scope = False
    dispatch = restart_safe_gateway_child_argv(
        command,
        unit_suffix=f"cron-{job_id}-exec-{execution_id}",
        require_restart_safe_scope=require_restart_safe_scope,
    )
    if dispatch.mode == "in_process":
        return False

    if mark_execution_handoff_pending(execution_id) is None:
        raise RuntimeError(
            "cron execution claim changed before external worker handoff"
        )

    _ensure_cron_dir(handoff_dir)
    try:
        handoff_dir.chmod(0o700)
    except OSError:
        pass
    fd = os.open(payload_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as payload_file:
            json.dump(
                {
                    "job": job,
                    "profile_home": str(_get_hermes_home().resolve()),
                    "multiplex_active": multiplex_active,
                },
                payload_file,
            )
            payload_file.flush()
            os.fsync(payload_file.fileno())
    except BaseException:
        payload_path.unlink(missing_ok=True)
        raise

    profile_home = _get_hermes_home().resolve()
    # Same hydrate -> scope -> (routed) multiplex-context install the in-process fire uses, for exactly
    # the env build; the helper's reset order keeps the context from outliving its scope.
    with _fire_secret_scope():
        # No restore_managed_env here: the worker re-runs load_hermes_dotenv -> _apply_managed_env at
        # import, and strip_launch_profile_env leaves managed keys in place.
        worker_env = strip_launch_profile_env(build_subprocess_env(
            scrub_secrets=multiplex_active,
            inherit_profile_home=True,
            extra={"HERMES_HOME": str(profile_home)},
        ))
    worker_env = systemd_user_bus_env(worker_env)
    # Unattended worker: the gateway sets HERMES_EXEC_ASK at startup (interactive launches set
    # the other two), and an inherited presence var makes every env-fallback consumer in the
    # child (`_is_interactive_cli`, sudo prompting, `check_cronjob_requirements`) believe a
    # human is present to answer (#110932).
    for _presence_var in (
        "HERMES_INTERACTIVE",
        "HERMES_GATEWAY_SESSION",
        "HERMES_EXEC_ASK",
    ):
        worker_env.pop(_presence_var, None)
    # `-m cron.scheduler` has no hermes_cli.main bootstrap; pin this checkout explicitly
    # (PYTHONSAFEPATH / stale editable mapping, #112729), hand the child the committed
    # dependency generation (#122222), and mark it so its own entry runs the PM dependency
    # boot. See cron/scheduler_worker_env.py and cron/worker_bootstrap.py.
    from cron.scheduler_worker_env import pin_hermes_tree_on_pythonpath
    repo_root = Path(project_root_str())
    worker_env = pin_hermes_tree_on_pythonpath(worker_env, repo_root)
    worker_env[WORKER_MARKER] = "1"
    try:
        stderr_fd = os.open(stderr_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            process = subprocess.Popen(
                dispatch.argv,
                cwd=str(repo_root),
                env=worker_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr_fd,
                # detached-spawn: ok — restart-safe cron worker, must survive a gateway restart (#101940)
                start_new_session=True,
                creationflags=windows_hide_flags(),
            )
        finally:
            os.close(stderr_fd)
    except BaseException:
        payload_path.unlink(missing_ok=True)
        stderr_path.unlink(missing_ok=True)
        raise

    with _running_lock:
        _restart_safe_waiter_job_ids.add(_inflight_key(job_id))

    # Same window the dead-owner recovery ledger grants a pending handoff: a cold
    # worker start (imports + secret hydration) measures ~10-12s in the field, and
    # a dispatch deadline shorter than the adoption grace made the two guards
    # around one handoff disagree.
    deadline = time.monotonic() + HANDOFF_ADOPTION_GRACE_SECONDS
    while time.monotonic() < deadline:
        if ack_path.exists():
            try:
                acknowledgement = json.loads(ack_path.read_text(encoding="utf-8-sig"))
            except Exception:
                logger.exception(
                    "Cron external worker %s published an unreadable acknowledgement; "
                    "treating handoff as ownership-uncertain",
                    execution_id,
                )
                return _wait_for_external_cron_worker(
                    process,
                    execution_id=execution_id,
                    job_id=job_id,
                    handoff_files=(payload_path, stderr_path),
                    stderr_path=stderr_path,
                )
            finally:
                ack_path.unlink(missing_ok=True)
            if (
                not isinstance(acknowledgement, dict)
                or acknowledgement.get("execution_id") != execution_id
            ):
                logger.error(
                    "Cron external worker acknowledgement mismatch for %s; "
                    "treating handoff as ownership-uncertain",
                    execution_id,
                )
                return _wait_for_external_cron_worker(
                    process,
                    execution_id=execution_id,
                    job_id=job_id,
                    handoff_files=(payload_path, stderr_path),
                    stderr_path=stderr_path,
                )
            logger.info(
                "Cron job '%s' handed to restart-safe worker pid=%s execution=%s dispatch=%s",
                job_id,
                acknowledgement.get("pid"),
                execution_id,
                dispatch.mode,
            )
            _record_external_cron_worker(
                job_id,
                acknowledgement.get("pid") or process.pid,
                scope_isolated=dispatch.mode == "scoped",
            )
            return _wait_for_external_cron_worker(
                process,
                execution_id=execution_id,
                job_id=job_id,
                handoff_files=(payload_path, stderr_path),
                stderr_path=stderr_path,
            )
        returncode = process.poll()
        if returncode is not None:
            with _running_lock:
                _restart_safe_waiter_job_ids.discard(_inflight_key(job_id))
            payload_path.unlink(missing_ok=True)
            from cron.scheduler_diagnostics import external_worker_stderr_tail
            stderr_tail = external_worker_stderr_tail(stderr_path)
            stderr_path.unlink(missing_ok=True)
            if dispatch.mode == "scoped" and scoped_spawn_lost_user_bus(worker_env):
                # systemd-run itself failed before any worker ran, so the captured stderr
                # holds nothing useful: name the cause, not the exit code.
                raise RuntimeError(
                    "restart-safe systemd scope could not be created: the user D-Bus session at "
                    f"/run/user/{os.getuid()}/bus disappeared after the gateway started. On a "  # windows-footgun: ok — scoped dispatch exists only on Linux
                    "system-level service install, run `sudo loginctl enable-linger <gateway-user>`; "
                    "the next fire dispatches without scope isolation."
                )
            raise RuntimeError(
                f"cron external worker exited before ownership acknowledgement "
                f"(exit {returncode}){stderr_tail}"
            )
        time.sleep(0.05)

    # The child may have adopted the durable row just before publishing its
    # acknowledgement.  Never fall back to in-process execution on an uncertain
    # handoff: that could duplicate side effects.  The execution owner/dead-owner
    # recovery ledger remains the authority.
    logger.warning(
        "Cron external worker for job '%s' did not acknowledge within %.0fs; "
        "leaving the durable execution claim untouched",
        job_id,
        HANDOFF_ADOPTION_GRACE_SECONDS,
    )
    return _wait_for_external_cron_worker(
        process,
        execution_id=execution_id,
        job_id=job_id,
        handoff_files=(payload_path, ack_path, stderr_path),
        stderr_path=stderr_path,
    )


def _run_external_worker_payload(payload_path: Path, ack_path: Path) -> bool:
    """Adopt and execute one gateway-dispatched cron payload.

    The execution row is created by the gateway before spawn, then transferred
    here before the ready acknowledgement is published.  No side effect runs
    unless that durable ownership transfer succeeds.
    """
    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8-sig"))
        job = payload["job"]
        profile_home = Path(payload["profile_home"]).resolve()
        execution_id = str(job["execution_id"])
    except Exception:
        logger.exception("Cron external worker could not load payload %s", payload_path)
        return False
    finally:
        try:
            payload_path.unlink(missing_ok=True)
        except OSError:
            pass

    from agent.secret_scope import (
        build_profile_secret_scope,
        is_multiplex_active,
        reset_secret_scope,
        set_multiplex_active,
        set_secret_scope,
    )
    from cron.executions import adopt_claimed_execution
    from hermes_cli.env_loader import hydrate_profile_secret_sources
    from hermes_constants import (
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    previous_multiplex = is_multiplex_active()
    home_token = secret_token = None
    try:
        home_token = set_hermes_home_override(profile_home)
        multiplex_active = bool(payload.get("multiplex_active", False))
        set_multiplex_active(multiplex_active)
        # Plugin secret sources (``ctx.register_secret_source()``) only exist after plugin
        # discovery; this process starts with the builtin registry alone, so hydrating without it
        # silently dropped every plugin-sourced credential (#121929). Runs under the home override
        # so a multiplexed worker loads the OWNING profile's plugins, not the launch profile's.
        from hermes_cli.plugins import discover_plugins

        discover_plugins()
        hydrate_profile_secret_sources(profile_home)
        secret_token = set_secret_scope(build_profile_secret_scope(profile_home), profile_home=str(profile_home))
        # This process never ran gateway startup, so the OWNING profile's ``hooks:`` block (shell
        # hooks + ``hooks.outbound``) was never registered and cron sessions silently lost it
        # (#131764). Same helper the gateway uses per profile; it must run inside the secret scope
        # because ``secret_env`` targets resolve through ``get_secret`` (raises unscoped under multiplex).
        from gateway.run_startup import GatewayStartupMixin

        GatewayStartupMixin._register_config_hooks(
            "Cron external worker: config hook registration failed", level=logging.WARNING)
        with use_cron_store(profile_home):
            if adopt_claimed_execution(execution_id) is None:
                logger.error(
                    "Cron external worker refused execution %s: durable ownership "
                    "could not be established",
                    execution_id,
                )
                return False
            try:
                ack_path.parent.mkdir(parents=True, exist_ok=True)
                # Publish via write-to-temp + atomic rename. Writing ack_path in place
                # (the old approach) let O_CREAT make the empty file visible to the
                # scheduler's exists()-then-read polling loop before the JSON body was
                # written, occasionally handing it a 0-byte file and a JSONDecodeError.
                # os.replace() is a single atomic syscall on the same filesystem, so
                # readers only ever see the file fully absent or fully written.
                ack_tmp_path = ack_path.with_name(f"{ack_path.name}.tmp{os.getpid()}")
                fd = os.open(ack_tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as ack_file:
                        json.dump({"pid": os.getpid(), "execution_id": execution_id}, ack_file)
                        ack_file.flush()
                        os.fsync(ack_file.fileno())
                    os.replace(ack_tmp_path, ack_path)
                except BaseException:
                    ack_tmp_path.unlink(missing_ok=True)
                    raise
            except Exception:
                logger.exception(
                    "Cron external worker could not publish ready acknowledgement for %s",
                    execution_id,
                )
                return False
            old_external_execution = os.environ.get("_HERMES_CRON_EXTERNAL_WORKER")
            os.environ["_HERMES_CRON_EXTERNAL_WORKER"] = execution_id
            try:
                completed = run_one_job(job, adapters=None, loop=None, verbose=False)
                # Successful return: the worker recorded its outcome. If it raises,
                # retain fd 2's pathname until the waiter consumes the traceback.
                with contextlib.suppress(OSError):
                    ack_path.with_suffix(".stderr").unlink(missing_ok=True)
                return completed
            finally:
                if old_external_execution is None:
                    os.environ.pop("_HERMES_CRON_EXTERNAL_WORKER", None)
                else:
                    os.environ["_HERMES_CRON_EXTERNAL_WORKER"] = old_external_execution
    finally:
        if secret_token is not None:
            reset_secret_scope(secret_token)
        set_multiplex_active(previous_multiplex)
        if home_token is not None:
            reset_hermes_home_override(home_token)


def _notify_provider_jobs_changed() -> None:
    """Best-effort: tell the active scheduler provider the job set changed. Call AFTER a successful
    store mutation so an external provider can re-provision/cancel the one-shot; no-op for the
    built-in. Kept out of cron/jobs.py (import cycle). Never raises."""
    try:
        from cron.scheduler_provider import resolve_cron_scheduler
        resolve_cron_scheduler().on_jobs_changed()
    except Exception as e:
        logger.debug("on_jobs_changed notify failed: %s", e)


class CronSchedulerRegistrationError(RuntimeError):
    """A job was persisted but its first external trigger was not registered."""

    def __init__(self, job: dict, cause: Exception) -> None:
        self.job = job
        self.cause = cause
        super().__init__(
            f"Cron job '{job['id']}' was saved, but its first scheduler "
            f"registration failed ({type(cause).__name__}). Do not create a "
            "duplicate. Pause/resume or update the job to retry registration."
        )

    def user_message(self) -> str:
        """Human-facing variant for chat/CLI surfaces (no exception class name)."""
        label = self.job.get("name") or self.job["id"]
        return (
            f"Saved cron job '{label}', but couldn't register it with the "
            "external scheduler yet. The job is kept — don't re-create it; "
            "pause/resume or edit it (e.g. via /cron) to retry registration."
        )

    def to_dict(self) -> dict:
        """Return the public partial-failure contract without provider details."""
        return {
            "error": str(self),
            "job_id": self.job["id"],
            "job_saved": True,
            "scheduler_registered": False,
            "retry_create": False}


def create_job_with_scheduler_registration(**kwargs) -> dict:
    """Persist one job and register its first trigger with the active provider."""
    from cron.jobs import create_job
    from cron.scheduler_provider import resolve_cron_scheduler

    job = create_job(**kwargs)
    if not job.get("enabled", True):
        return job
    try:
        resolve_cron_scheduler().register_job(job)
    except Exception as exc:
        raise CronSchedulerRegistrationError(job, exc) from exc
    return job


# Dead-owner reap is throttled (opens the executions ledger). Tests may reset
# _last_dead_owner_reap_at to {} to force a reap next tick.
# Dead-owner claim reclaim throttle (#86721): recover_interrupted_executions opens the executions ledger, so
# the per-tick reap is rate-limited rather than run on every idle 60s cycle.
# The throttle is keyed by profile home: under multiplex_profiles the ticker
# ticks every profile each cycle, and a process-global slot would let the
# first profile starve all the others.
_DEAD_OWNER_REAP_INTERVAL_SECONDS = 300.0
_last_dead_owner_reap_at: dict[str, float] = {}

# Worktree prune throttle: the cron tick is the only reliably periodic process on gateway boxes.
_WORKTREE_MAINTENANCE_INTERVAL_SECONDS = 6 * 3600.0
_last_worktree_maintenance_at: Optional[dict] = None  # profile home -> monotonic stamp
_worktree_maintenance_lock = threading.Lock()


def _worktree_maintenance_repos() -> list[str]:
    """Repos whose ``.worktrees/`` to keep pruned: the hermes checkout, job workdir repo roots and
    every repo this profile created a worktree in (``worktree_registry``), filtered to those that
    actually have a ``.worktrees/`` dir."""
    repos: set = set()

    with contextlib.suppress(Exception):
        from hermes_cli.worktree_registry import registered_repos
        repos.update(registered_repos())

    # Hermes source checkout (git installs only; wheel installs have no .git).
    with contextlib.suppress(Exception):
        install_root = Path(project_root_str())
        if (install_root / ".git").exists():
            repos.add(str(install_root))

    with contextlib.suppress(Exception):
        from cron.jobs import load_jobs

        for job in load_jobs():
            workdir = str(job.get("workdir") or "").strip()
            if not workdir or not Path(workdir).is_dir():
                continue
            try:
                probe = subprocess.run(
                    ["git", "rev-parse", "--show-toplevel"],
                    capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=5, cwd=workdir, check=False)
                if probe.returncode == 0 and probe.stdout.strip():
                    repos.add(probe.stdout.strip())
            except Exception:
                continue

    return [r for r in sorted(repos) if (Path(r) / ".worktrees").is_dir()]


def _maybe_run_worktree_maintenance() -> None:
    """Throttled worktree prune from the cron tick, on a daemon thread so the tick never waits on
    git. Same pruner as ``hermes -w`` startup (idle dirty/unpushed trees archived before removal,
    live trees untouched). Discovery is throttled per profile home, the prune once per repo across
    served profiles, and ``cron.scheduler_worktree_maintenance`` runs one sweep at a time per
    process. Runs in a copy of the caller's context (profile-home override); never raises."""
    global _last_worktree_maintenance_at
    import contextvars

    from hermes_constants import get_hermes_home

    home = str(get_hermes_home())
    now = time.monotonic()
    with _worktree_maintenance_lock:
        stamps = _last_worktree_maintenance_at or {}
        last = stamps.get(home)
        if last is not None and now - last < _WORKTREE_MAINTENANCE_INTERVAL_SECONDS:
            return
        _last_worktree_maintenance_at = {**stamps, home: now}

    def _run() -> None:
        from cron.scheduler_worktree_maintenance import run_sweep

        run_sweep(_worktree_maintenance_repos,
                  interval_seconds=_WORKTREE_MAINTENANCE_INTERVAL_SECONDS)

    threading.Thread(target=contextvars.copy_context().run, args=(_run,), name="cron-worktree-prune",
                     daemon=True).start()


def _acquire_tick_lock(lock_file):
    """Open + non-blocking lock the tick file (fcntl / msvcrt). Returns the fd, or None on genuine
    contention. A real OSError (esp. EMFILE/ENFILE) must NOT pass as contention — the scheduler
    would look healthy while no job runs — so it is re-raised for the ticker to record a FAILED
    tick."""
    lock_fd = None
    try:
        # Cross-platform file locking: fcntl on Unix, msvcrt on Windows. Only genuine lock contention
        # (another ticker holds the lock) skips the tick silently. A real OSError — most importantly
        # EMFILE/ENFILE from fd exhaustion — must NOT be swallowed as "another instance holds the lock":
        # that previously made the scheduler appear healthy (tick returned 0, heartbeat recorded success)
        # while no job ever ran again (#87644).
        lock_fd = open(lock_file, "w", encoding="utf-8")
        if fcntl:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif msvcrt:
            msvcrt.locking(lock_fd.fileno(), msvcrt.LK_NBLCK, 1)
        return lock_fd
    except OSError as exc:
        if lock_fd is not None:
            with contextlib.suppress(OSError):
                lock_fd.close()
            if _is_lock_contention_errno(exc):
                logger.info("Tick skipped — another instance holds the lock")
                return None
        if _is_fd_exhaustion(exc):
            # fd reclamation is the ticker loop's job (scheduler_provider.py); here would double it.
            logger.error(
                "Cron tick could not acquire tick lock: %s — scheduler will "
                "attempt fd reclamation and retry with backoff",
                exc)
        elif exc.errno not in store_health.UNWRITABLE_ERRNOS:  # those degrade the store (tick caller)
            logger.error("Cron tick could not acquire tick lock: %s", exc)
        raise


def _release_tick_lock(lock_fd) -> None:
    if fcntl:
        with contextlib.suppress((OSError, IOError)):
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
    elif msvcrt:
        with contextlib.suppress((OSError, IOError)):
            msvcrt.locking(lock_fd.fileno(), msvcrt.LK_UNLCK, 1)
    lock_fd.close()


def _maybe_reap_dead_owners() -> None:
    """Dead-owner reclaim: a run that died mid-flight would leave its row 'claimed' forever. Rows
    whose owner process is proved gone are released (_owner_is_live), as are rows whose live owner
    holds a claim older than the derived stale bound (the process is not killed). Throttled."""
    # Dead-owner claim reclaim (#86721): execution rows carry their owner pid + process start time, but
    # recovery previously ran only at scheduler STARTUP. A one-shot `hermes cron run` that claimed a job and
    # died mid-run (its runner thread lived in the exiting CLI process) left the row 'claimed' forever while
    # the long-lived gateway ticker kept running — blocking every future run of that job. Reap provably-dead
    # owners periodically so stale claims auto-clear without a gateway restart. Throttled so idle 60s ticks
    # don't pay a ledger connection every cycle (#33612).
    _reap_key = hermes_home_key(_get_hermes_home())
    _reap_now = time.monotonic()
    _last_reap = _last_dead_owner_reap_at.get(_reap_key)
    if (
        _last_reap is not None
        and _reap_now - _last_reap < _DEAD_OWNER_REAP_INTERVAL_SECONDS
    ):
        return
    _last_dead_owner_reap_at[_reap_key] = _reap_now
    try:
        from cron.executions import recover_interrupted_executions

        _reclaimed = recover_interrupted_executions()
        if _reclaimed:
            logger.warning(
                "Reclaimed %d cron execution(s) whose owner process died "
                "before reaching a terminal state (marked unknown)",
                _reclaimed)
    except Exception as _reap_exc:
        logger.debug("Dead-owner execution reclaim failed: %s", _reap_exc)


def _sweep_stale_inflight_for_tick(due_jobs: list) -> None:
    """Bound the in-flight set BEFORE the dedup guard so a leaked claim is force-released now
    rather than eating every later fire until restart. Skipped when nothing is in flight."""
    _local_home = hermes_home_key(_get_hermes_home())
    if not any(key[0] == _local_home for key in _running_job_ids):
        return
    _sweep_jobs = due_jobs
    with contextlib.suppress(Exception):
        _inflight_ids = {key[1] for key in _running_job_ids if key[0] == _local_home}
        _due_ids = {j.get("id") for j in due_jobs if isinstance(j, dict)}
        if not _inflight_ids <= _due_ids:
            from cron.jobs import load_jobs as _load_all_jobs

            _sweep_jobs = _load_all_jobs()
    try:
        sweep_stale_inflight(_sweep_jobs)
    except Exception as e:
        logger.warning("Stale in-flight sweep failed: %s", e)


def _resolve_max_parallel_workers() -> Optional[int]:
    """Max workers: env > config.yaml > unbounded (HERMES_CRON_MAX_PARALLEL=1 restores serial)."""
    try:
        _env_par = cron_env_setting("HERMES_CRON_MAX_PARALLEL").strip()
        if _env_par:
            return int(_env_par) or None
    except (ValueError, TypeError):
        logger.warning("Invalid HERMES_CRON_MAX_PARALLEL value; defaulting to unbounded")
    with contextlib.suppress(Exception):
        _ucfg = load_config() or {}
        _cfg_par = (_ucfg.get("cron", {}) if isinstance(_ucfg, dict) else {}).get("max_parallel_jobs")
        if _cfg_par is not None:
            return int(_cfg_par) or None
    return None


def _sweep_mcp_orphans() -> None:
    """Reap MCP stdio orphans (only PIDs flagged by tools.mcp_tool._run_stdio's finally block);
    run AFTER jobs finish so live sessions are never touched."""
    try:
        from tools.mcp_tool_lifecycle import _kill_orphaned_mcp_children
        _kill_orphaned_mcp_children()
    except Exception as _e:
        logger.debug("Post-tick MCP orphan cleanup failed: %s", _e)


def _process_due_job(job: dict, adapters, loop, verbose: bool) -> bool:
    """Run one due job via the shared ``run_one_job`` body."""
    # Claim only when the worker actually starts, so a queued lease can't expire first.
    try:
        claimed = claim_job_for_fire(job["id"], return_job=True)
    except OSError as exc:
        store_health.note_unwritable(exc, f"skipped job '{job.get('name') or job['id']}'", "claim", [job])
        settle_unstarted_execution(
            job["execution_id"], job["id"], f"Cron store unwritable; not started: {exc}")
        return False
    except BaseException as exc:  # settle first, then surface the real error
        settle_unstarted_execution(
            job["execution_id"], job["id"], f"Fire claim failed: {type(exc).__name__}: {exc}")
        raise
    if not claimed:
        finish_execution(
            job["execution_id"], success=False, error="Fire claim lost; execution was not started.")
        return True
    # CAS returns the persisted record; bool fallback only for older test doubles.
    claimed_job = dict(claimed) if isinstance(claimed, dict) else dict(job)
    claimed_job["execution_id"] = job["execution_id"]
    claimed_job["_scheduled_instant"] = job.get("_scheduled_instant")
    return run_one_job(claimed_job, adapters=adapters, loop=loop, verbose=verbose)


def _submit_with_guard(job: dict, pool: concurrent.futures.ThreadPoolExecutor, process_job):
    """Submit with the in-flight dedup guard; None if a prior tick's run is still in flight.
    Running-set membership is released in the worker's finally."""
    job_id = job["id"]
    job_label = job.get("name", job_id)

    def _clear_run_claim_best_effort() -> None:
        """Best-effort claim cleanup on dispatch-failure paths. Only one-shots carry a run_claim;
        clear_run_claim takes _jobs_lock + full load/save and can raise on degraded paths
        (shutdown, EMFILE) — a claim expiring at TTL beats crashing the tick.

        Only one-shot jobs carry a ``run_claim`` (stamped by get_due_jobs, #59229), so recurring jobs skip
        the call entirely — clear_run_claim acquires _jobs_lock (blocking cross-process flock) and does a
        full load_jobs read, and the dispatch-failure paths fire exactly when the process can least afford N
        pointless lock/read round-trips (interpreter shutdown, EMFILE).  clear_run_claim itself does
        load_jobs/save_jobs file I/O; on those degraded paths it can raise, and these early-exits exist
        precisely to skip cleanly — a stale claim expiring at the TTL is a better outcome than crashing the
        tick (#86522).
        """
        _schedule = job.get("schedule")
        if not (isinstance(_schedule, dict) and _schedule.get("kind") == "once"):
            return
        try:
            clear_run_claim(job_id)
        except Exception as claim_err:
            logger.warning(
                "Could not clear run_claim for job '%s' after dispatch "
                "failure: %s (claim will expire at TTL)",
                job_label, claim_err)

    def _not_dispatched_shutdown() -> None:
        logger.warning("Job '%s' not dispatched — interpreter is shutting down", job_label)

    # During interpreter shutdown pool.submit raises; skip — the job fires on the next tick.
    # If the interpreter is finalizing (gateway SIGTERM / restart / OOM), scheduling any new delivery is
    # futile — asyncio.run and a fresh ThreadPoolExecutor both raise "cannot schedule new futures after
    # interpreter shutdown". Skip gracefully with a warning rather than emitting an ERROR traceback on every
    # restart-race (#58720, #55924).
    # A tick can race gateway teardown: once the interpreter is finalizing, ``pool.submit`` raises "cannot
    # schedule new futures after interpreter shutdown" and crashes the tick. Skip cleanly — the job stays
    # due and will fire on the next healthy tick (#58720, #55924).
    if _interpreter_shutting_down():
        _not_dispatched_shutdown()
        _clear_run_claim_best_effort()
        return None
    registration_owner = object()
    if not try_register_running_job(job_id, owner=registration_owner):
        logger.info("Job '%s' already running — skipping", job_label)
        return None
    # The home the claim was registered under. The pool worker's ``finally`` runs OUTSIDE
    # ``ctx.run``, where the per-profile cron scope is not bound, so releasing without it would
    # discard the LAUNCH home's key and leak every secondary profile's claim.
    _claim_home = _get_hermes_home()
    # Record the attempt before dispatch; recovery marks abandoned rows unknown (no retry).
    execution = None
    try:
        execution = create_execution(
            job_id, source="builtin", scheduled_instant=job.get("_scheduled_instant"))
        dispatched_job = dict(job, execution_id=execution["id"])
        note_cron_execution(dispatched_job)
        _ctx = contextvars.copy_context()
    except Exception as execution_err:
        # Release the claim so the next tick retries instead of wedging "already running".
        release_running_job(job_id, home=_claim_home, owner=registration_owner)
        _clear_run_claim_best_effort()
        if execution is not None:  # the receipt was persisted; a later step failed
            settle_unstarted_execution(execution["id"], job_id, (
                f"Dispatch preparation failed: {type(execution_err).__name__}: {execution_err}"))
        logger.exception("Job '%s' not dispatched: %s failed: %s", job_label,
                         "execution creation" if execution is None else "dispatch preparation",
                         execution_err)
        return None

    def _run_and_release(j=dispatched_job, ctx=_ctx, home=_claim_home):
        try:
            return ctx.run(process_job, j)
        finally:
            release_running_job(j["id"], home=home, owner=registration_owner)

    try:
        fut = pool.submit(_run_and_release)
    except Exception as submit_err:
        release_running_job(job_id, home=_claim_home, owner=registration_owner)
        _clear_run_claim_best_effort()
        finish_execution(
            execution["id"], success=False, error=f"Executor dispatch failed: {submit_err}")
        if isinstance(submit_err, RuntimeError) and _interpreter_shutting_down(submit_err):
            _not_dispatched_shutdown()
        else:
            logger.error("Job '%s' not dispatched: %s", job_label, submit_err)
        return None

    with _running_lock:
        _submit_key = _inflight_key(job_id, _claim_home)
        if _running_registration_owners.get(_submit_key) is registration_owner:
            _running_futures[_submit_key] = fut
    return fut


def _sweep_mcp_orphans_when_all_done(futures: list) -> None:
    """Async (gateway ticker) mode: sweep via a done-callback after the LAST job completes; sweep
    inline when nothing was dispatched (all skipped / no due jobs)."""
    if not futures:
        _sweep_mcp_orphans()
        return
    _remaining = [len(futures)]

    def _on_done(_f: concurrent.futures.Future) -> None:
        _remaining[0] -= 1
        with contextlib.suppress(Exception):
            _exc = _f.exception()
            if _exc is not None:
                logger.error(
                    "Cron job future failed in async mode: %s", _exc,
                    exc_info=(type(_exc), _exc, _exc.__traceback__))
        if _remaining[0] <= 0:
            _sweep_mcp_orphans()

    for _f in futures:
        _f.add_done_callback(_on_done)


from cron.scheduler_tick import tick


# ---------------------------------------------------------------------------
# Split modules. Imported at the bottom (import cycle: they late-bind ``cron.scheduler`` as
# ``_sched``). Only names this module itself calls; everything else lives in the split module.
# ---------------------------------------------------------------------------
from cron.scheduler_delivery import (
    _deliver_result, _delivery_lane_value, _normalize_deliver_value, _resolve_delivery_target,
    _resolve_delivery_targets,
)
from cron.scheduler_script import (
    _get_session_db_timeout, _run_job_script_with_claim_heartbeat, _start_heartbeat_thread,
)
from cron.scheduler_prompt import (
    _PROMPT_FRAME, _PROMPT_HEADING, _PROMPT_SEPARATOR, _RESPONSE_FRAME, _RESPONSE_HEADING,
    _RESPONSE_TERMINATOR, _block_and_pause_job, _build_job_prompt, _guard_job_credential_exfil,
    _job_doc_header, _parse_wake_gate,
)
from cron.scheduler_preflight import (
    BLOCKED_CONFIG_MARKER, BLOCKED_CONFIG_SILENT_MARKER, _cron_preflight_enabled,
    _empty_requested_mcp_toolsets, _is_transient_provider_resolve_error, _preflight_job_config,
)


# `python -m cron.scheduler` entry: MUST stay below the split-module imports so the worker /
# tick paths see every name they need.
if __name__ == "__main__":
    if "--external-worker-file" in sys.argv:
        finish_worker_boot()  # may relaunch: before the payload is read and the ack published
        import argparse

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--external-worker-file", type=Path, required=True)
        parser.add_argument("--ack-file", type=Path, required=True)
        args = parser.parse_args()
        # The gateway spawns this worker with stdout on DEVNULL and stderr on a
        # capture file it only reads back if we die before the ack; without a
        # log handler every adoption/ack failure below would otherwise be
        # invisible to the persistent log.
        try:
            from hermes_logging import setup_logging

            setup_logging(hermes_home=_get_hermes_home(), mode="cron")
        except Exception:
            pass
        raise SystemExit(
            0 if _run_external_worker_payload(args.external_worker_file, args.ack_file) else 1
        )
    from hermes_agent.compat import install as _install_compat

    _install_compat()
    tick(verbose=True, headless=True)
