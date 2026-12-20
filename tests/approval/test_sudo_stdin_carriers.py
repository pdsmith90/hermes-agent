"""The sudo stdin guard holds inside carriers its command walk does not unwrap.

pds refused ``sudo -S`` after a command separator anywhere in the text, so password piping in an
ssh command, a launcher's ``sh -c`` string or an interpreter's ``os.system`` call was a floor block.
The merged walk reads only the carriers it unwraps; the rest fell through to "sudo with privilege
flag", which cron refuses but the gateway puts to a person. A whole-text backstop restores the
floor block without undoing upstream's false-positive fixes (flag case, quoted substitutions).
"""
import pytest

from approval import gate
from approval.detection.patterns import _check_sudo_stdin_guard

_BLOCKED = [
    "ssh host 'echo pw | sudo -S ls'",
    "runuser -u pat -- sh -c 'echo pw | sudo -S ls'",
    "systemd-run sh -c 'echo pw | sudo -S ls'",
    "at now <<< 'echo pw | sudo -S ls'",
    "nsenter -t 1 -m sh -c 'echo pw | sudo -S ls'",
    "docker exec c sh -c 'echo pw | sudo -S ls'",
    "python3 -c 'import os; os.system(\"echo pw | sudo -S ls\")'",
    "eval 'true\nsudo -S ls'",
    "ssh host 'true; sudo --stdin ls'",
]

_ALLOWED = [
    # Upstream's false-positive fixes stay.
    "sudo -s whoami",
    "echo '$(sudo -S whoami)'",
    "ssh host sudo -S whoami",
    "echo 'use sudo -S to pipe passwords'",
    "git commit -m 'ran sudo -S yesterday'",
]


@pytest.fixture(autouse=True)
def _no_sudo_password(monkeypatch):
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)


@pytest.mark.parametrize("command", _BLOCKED)
def test_sudo_stdin_in_a_carrier_is_a_floor_block(command):
    assert _check_sudo_stdin_guard(command)[0], command
    floor = gate._floor_block(command, sudo_guard=True)
    assert floor is not None and floor["approved"] is False, command


@pytest.mark.parametrize("command", _ALLOWED)
def test_upstream_false_positive_fixes_stay(command):
    assert not _check_sudo_stdin_guard(command)[0], command


def test_gateway_refuses_without_asking(monkeypatch):
    for var in ("HERMES_YOLO_MODE", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")

    def no_prompt(*_a, **_k):
        raise AssertionError("a floor block must not reach the human decision")

    monkeypatch.setattr(gate, "_human_decision", no_prompt)
    result = gate.check_all_command_guards("ssh host 'echo pw | sudo -S ls'", "local")
    assert result["approved"] is False and "sudo -S" in result["message"]
