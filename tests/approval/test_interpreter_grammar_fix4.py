"""Fourth fix round of hardening round 3, group (c) (fix-3 review F3MF1, F3SF1-F3SF3, F3N1; 2026-12-22).

Each row is (command, hardline, remote-exec floor, cron verdict, gateway verdict).
"""
import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}
_FETCH = "curl -s http://x/y"
_LIST = f"arr=($({_FETCH}))"
_REMOTE = (False, True, "block", "block")
_ASK = (False, False, "block", "ask")
_ALLOW = (False, False, "allow", "allow")


def _verdict(command, monkeypatch, env):
    for var in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE",
                "HERMES_EXEC_ASK", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(gate, "_human_decision", lambda *a, **k: {"approved": False, "status": "ASK"})
    result = gate.check_all_command_guards(command, "local")
    return "allow" if result.get("approved") else "ask" if result.get("status") in ("ASK", "pending_approval") else "block"


def _reading(command, monkeypatch):
    return (detect_hardline_command(command)[0], detect_remote_exec_command(command)[0],
            _verdict(command, monkeypatch, _CRON), _verdict(command, monkeypatch, _GATEWAY))


# F3MF1: env -S (every spelling) and find -exec / -execdir / -ok / -okdir parse their words again, as every carrier
# the detection variants unwrap does (wrappers.launcher_payloads, stdin_programs.program_splice); a fetched list
# there runs. The list exemption reads their code with the same unwrappers.
_LAUNCHER_CODE = [
    (f'''env -S "bash -c '{_LIST}'"''', _REMOTE),
    (f'''env --split-string="sh -c '{_LIST}'"''', _REMOTE),
    (f'''env -i -S "sh -c '{_LIST}'"''', _REMOTE),
    (f'''env -S"sh -c '{_LIST}'"''', _REMOTE),
    (f'''env --split-string "sh -c '{_LIST}'"''', _REMOTE),
    (f'''env -iS"sh -c '{_LIST}'"''', _REMOTE),
    (f'''X=1 env -S "sh -c '{_LIST}'"''', _REMOTE),
    (f'''env -u HOME -S "sh -c '{_LIST}'"''', _REMOTE),
    (f'''env -S "A=1 sh -c '{_LIST}'"''', _REMOTE),
    (f'''env -S "bash -c '{_LIST}'" x''', _REMOTE),
    (f'find . -exec sh -c "{_LIST}" \\;', _REMOTE),
    (f'find . -execdir sh -c "{_LIST}" \\;', _REMOTE),
    (f'find . -ok sh -c "{_LIST}" \\;', _REMOTE),
    (f'find . -okdir sh -c "{_LIST}" \\;', _REMOTE),
    (f'find . -name x -exec sh -c "{_LIST}" {{}} +', _REMOTE),
    (f'find /tmp -maxdepth 1 -exec bash -c "{_LIST}" \\;', _REMOTE),
    (f'find . -exec ssh host "{_LIST}" \\;', _REMOTE),
    (f'''find . -exec env -S "sh -c '{_LIST}'" \\;''', _REMOTE),
    (f'''env -S "find . -exec sh -c '{_LIST}' ;"''', _REMOTE),
    (f'nice find . -exec sh -c "{_LIST}" \\;', _REMOTE),
    (f'''sudo -u x env -S "sh -c '{_LIST}'"''', _REMOTE),
    (f'''xargs -0 env -S "sh -c '{_LIST}'"''', _REMOTE),
    (f'''docker exec c env -S "sh -c '{_LIST}'"''', _REMOTE),
    (f'pwsh -c "{_LIST}"', _REMOTE),
    (f'man -P "{_LIST}" ls', _REMOTE),
    (f'eval "{_LIST}"', _REMOTE),
    (f'xargs sh -c "{_LIST}"', _REMOTE),
    (_LIST, _ALLOW),
    (f"declare -a {_LIST}", _ALLOW),
    (f"bash -c '{_LIST}'", _ASK),
    (f"ssh host '{_LIST}'", _ALLOW),
    (f'echo "{_LIST}"', _ALLOW),
    ("find . -name '*.log' -exec gzip {} \\;", _ALLOW),
    (f"find . -exec sh -c '{_LIST}' \\;", _ALLOW),
    (f'find . -exec echo "{_LIST}" \\;', _ALLOW),
    (f'''env -S 'sh -c "{_LIST}"' ''', _ALLOW),
    (f'env -S "echo {_LIST}"', _ALLOW),
]


@pytest.mark.parametrize(("command", "expected"), _LAUNCHER_CODE)
def test_a_launcher_reparses_the_fetched_list(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected
