"""Hardening round 3, group (d): the sudo stdin guard reads the commands a carrier runs elsewhere (final review S4).

The whole-text backstop caught only the literal ``sudo -S`` / ``--stdin`` right after a separator, so a password
piped into ``sudo -kS``, ``sudo -u root -S``, ``/usr/bin/sudo -S``, ``command sudo -S`` or ``(sudo -S …)`` inside
``ssh host '…'``, ``docker exec … sh -c '…'`` or an interpreter's ``os.system("…")`` was only the gateway's
"sudo with privilege flag" ask. The guard now reads those commands with its own walk (bundles, operand options,
wrappers, groups, paths, quotes) and refuses a sudo that reads its stdin where that command feeds it a password:
a pipe into it, or a here-string, here-document or input redirection. A bare remote ``sudo -S`` reads the ssh
session's own stdin and stays as before (upstream's ``ssh host sudo -S whoami``). As in pds's rule, a sudo after
a separator in the carried command counts as fed.
"""
import pytest

from approval import gate
from approval.detection.patterns import _check_sudo_stdin_guard

_BLOCKED = [
    # S4 1-13
    "ssh host 'echo pw | sudo -kS ls'",
    "ssh host 'echo pw | sudo -u root -S ls'",
    "ssh host 'echo pw | sudo -HS ls'",
    "ssh host 'echo pw | sudo -p \"\" -S ls'",
    "ssh host 'echo pw | /usr/bin/sudo -S ls'",
    "ssh host 'echo pw | command sudo -S ls'",
    "ssh host 'echo pw | env sudo -S ls'",
    "ssh host 'echo pw | (sudo -S ls)'",
    "ssh host 'echo pw | { sudo -S ls; }'",
    "ssh host 'echo pw | \"sudo\" -S ls'",
    "ssh host 'sudo -S ls <<< pw'",
    "docker exec c sh -c 'sudo -S ls <<< pw'",
    "python3 -c 'import os; os.system(\"sudo -S ls < /tmp/pw\")'",
    # more spellings of the same forms
    'ssh host "echo pw | sudo -kS ls"',
    "ssh -p 22 host 'echo pw | sudo -kS ls'",
    "ssh host 'echo pw | sudo --st ls'",
    "ssh host 'printf pw | sudo -k -S ls'",
    "ssh host 'sudo -kS ls < /tmp/pw'",
    "ssh host 'echo pw | sudo -E -u root -S -- ls'",
    "ssh a \"ssh b 'echo pw | sudo -kS ls'\"",
    "ssh host 'ls\necho pw | sudo -kS ls'",
    "kubectl exec pod -- sh -c 'echo pw | sudo -kS ls'",
    "docker exec -u node c bash -c 'echo pw | sudo -kS ls'",
    "perl -e 'system(\"echo pw | sudo -kS ls\")'",
    "python3 -c 'import subprocess; subprocess.run(\"echo pw | sudo -kS ls\", shell=True)'",
    # after a separator in the remote command, as pds's rule reads it (an earlier command may print the password)
    "ssh host 'cat f | grep x; sudo -kS ls'",
    "ssh host 'true && sudo -kS ls'",
    # controls: blocked before
    "ssh host 'echo pw | sudo -S ls'",
    "ssh host 'true; sudo --stdin ls'",
    "echo pw | sudo -S true",
    "echo pw | sudo -kS true",
]

_NOT_BLOCKED = [
    # upstream's false-positive fix: a remote sudo -S with nothing feeding it reads the session's stdin
    "ssh host sudo -S whoami",
    "ssh host 'sudo -kS whoami'",
    "docker exec c sudo -kS ls",
    # data: sudo -S as text
    "ssh host 'grep \"sudo -S\" /var/log/auth.log'",
    "grep 'sudo -S' notes.txt",
    "git commit -m 'use sudo -S in docs'",
    "python3 -c 'print(\"sudo -S is risky\")'",
    "echo 'use sudo -S to pipe passwords'",
    # common forms
    "ssh host sudo systemctl status x",
    "ssh host 'sudo -s'",
    "ssh host 'echo pw | sudo -s'",
    "ssh host 'ls -la; df -h'",
]


@pytest.fixture(autouse=True)
def _no_sudo_password(monkeypatch):
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)


@pytest.mark.parametrize("command", _BLOCKED)
def test_fed_sudo_stdin_in_carried_command_is_a_floor_block(command):
    assert _check_sudo_stdin_guard(command)[0], command
    floor = gate._floor_block(command, sudo_guard=True)
    assert floor is not None and floor["approved"] is False, command


@pytest.mark.parametrize("command", _NOT_BLOCKED)
def test_unfed_or_quoted_sudo_stdin_is_not_refused(command):
    assert not _check_sudo_stdin_guard(command)[0], command


@pytest.mark.parametrize("command", ["ssh host 'echo pw | sudo -kS ls'", "python3 -c 'import os; os.system(\"sudo -S ls < /tmp/pw\")'"])
def test_gateway_refuses_without_asking(command, monkeypatch):
    for var in ("HERMES_YOLO_MODE", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    asked = []
    monkeypatch.setattr(gate, "_human_decision", lambda *a, **k: asked.append(1) or {"approved": False, "status": "ASK"})
    result = gate.check_all_command_guards(command, "local")
    assert result.get("approved") is False and result.get("status") not in ("ASK", "pending_approval"), result
    assert not asked
