"""A line break inside eval code (or another carried string) separates commands.

The detection variants mask quoted line breaks so prose in a quoted argument is not read as a
command. eval code and the string a peeled wrapper's shell runs are code, not prose: there a line
break starts a new command, so each line gets the verdict it gets alone. Before this fix the
eval payload was read flattened, and upstream's sudo-listing exemption then read
``eval 'sudo -l<LF>reboot'`` as the listing ``sudo -l reboot``.
"""
import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command

_LF = "\n"

_BLOCKED = [
    f"eval 'sudo -l{_LF}reboot'",
    f"eval 'sudo -l{_LF}poweroff'",
    f"eval 'sudo -l{_LF}shutdown -h now'",
    f"eval 'sudo -l{_LF}init 0'",
    f"eval 'sudo --list{_LF}reboot'",
    f"eval 'sudo -n -l{_LF}reboot'",
    "eval $'sudo -l\\nreboot'",
    f"eval 'echo x{_LF}reboot'",
    f'eval "echo x{_LF}reboot"',
    f"eval 'true{_LF}rm -rf /'",
    f"eval eval 'echo x{_LF}reboot'",
    f"x=$(eval 'echo x{_LF}reboot')",
    f"nice eval 'echo x{_LF}reboot'",
    f"su -c \"eval 'echo x{_LF}reboot'\"",
    # A peeled wrapper's shell string is code too.
    f"xargs sh -c 'echo x{_LF}reboot'",
    f"xargs sh -c 'sudo -l{_LF}reboot'",
]

_ALLOWED = [
    # A listing alone runs nothing (upstream's false-positive fix stays).
    "sudo -l reboot",
    "eval 'sudo -l reboot'",
    # A backslash-newline continues the line: this is the listing `sudo -l reboot`.
    f"eval 'sudo -l \\{_LF}reboot'",
    # A quoted line break in data is still data.
    f"eval 'echo \"a{_LF}reboot\"'",
    f"git commit -m 'msg{_LF}reboot'",
    f"echo 'a{_LF}reboot'",
]


@pytest.mark.parametrize("command", _BLOCKED)
def test_each_eval_line_is_its_own_command(command):
    assert detect_hardline_command(command)[0], command
    floor = gate._floor_block(command, sudo_guard=True)
    assert floor is not None and floor.get("hardline"), command


@pytest.mark.parametrize("command", _ALLOWED)
def test_listing_and_quoted_data_stay_allowed(command):
    assert not detect_hardline_command(command)[0], command


@pytest.mark.parametrize("platform_env", [
    {"HERMES_CRON_SESSION": "1"},
    {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"},
])
def test_gate_refuses_without_asking(monkeypatch, platform_env):
    for var in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE",
                "HERMES_EXEC_ASK", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(var, raising=False)
    for var, value in platform_env.items():
        monkeypatch.setenv(var, value)

    def no_prompt(*_a, **_k):
        raise AssertionError("a floor block must not reach the human decision")

    monkeypatch.setattr(gate, "_human_decision", no_prompt)
    result = gate.check_all_command_guards(f"eval 'sudo -l{_LF}reboot'", "local")
    assert result["approved"] is False and result.get("hardline")
