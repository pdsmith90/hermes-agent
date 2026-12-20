"""git's global options dropped for ``approvals.deny`` matching (fork; moved here from the deny
variant walk when upstream split it into :mod:`approval.detection.deny_projection`).

git's global options (git.c handle_options) stand between `git` and its subcommand, so
`git -C ~/repo checkout main` met no `*git checkout*` deny rule (2026-11-27 cron review: the 11-26
experiment-design prompts send cron into project repos with `git -C`). The deny variants carry a copy
with them dropped. Only git's own flags and value options count, so `grep -n -e git -e checkout f` is
not read as git, and an option that takes the next word consumes it, so `git -C checkout status` (a
repo named "checkout") stays `git status`. A quoted subcommand is dequoted (`git -C r 'checkout'`). An
inline alias (`-c alias.co=checkout co`) adds an expanded copy; the plain one is always kept, since git
ignores an alias named after a builtin (`-c alias.checkout=log checkout` runs checkout).
"""

import re

_GIT_OPTIONS_WITH_ARG = r"(?:-C|-c|--git-dir|--work-tree|--namespace|--config-env|--super-prefix|--shallow-file|--attr-source)"
_GIT_FLAGS = (r"(?:-p|-P|--paginate|--no-pager|--bare|--no-replace-objects|--no-lazy-fetch|--no-optional-locks"
              r"|--no-advice|--(?:literal|glob|noglob|icase)-pathspecs|--exec-path(?:=\S+)?"
              r"|--(?:git-dir|work-tree|namespace|config-env|super-prefix|shallow-file|attr-source)=\S+)(?=\s|$)")
_GIT_OPTION_VALUE = r"(?:[^\s'\"]*'[^']*'\S*|[^\s'\"]*\"[^\"]*\"\S*|\S+)"
_GIT_GLOBAL_OPTIONS_RE = re.compile(
    rf"\bgit(?P<opts>(?>\s+(?:{_GIT_OPTIONS_WITH_ARG}\s+{_GIT_OPTION_VALUE}|{_GIT_FLAGS}))+)"
    r"(?P<sp>\s+)(?P<sub>(?:[^\s;&|()<>'\"]|'[^']*'|\"[^\"]*\")*)")
_GIT_INLINE_ALIAS_RE = re.compile(rf"(?:^|\s)-c\s+(?P<value>{_GIT_OPTION_VALUE})")


def _git_projection(m: re.Match, expand_aliases: bool) -> str:
    sub = m.group("sub").replace("'", "").replace('"', "")
    if expand_aliases:
        aliases = {}
        for a in _GIT_INLINE_ALIAS_RE.finditer(m.group("opts")):
            key, eq, value = a.group("value").replace("'", "").replace('"', "").partition("=")
            if eq and key.lower().startswith("alias."):
                aliases[key[len("alias."):].lower()] = value
        sub = aliases.get(sub.lower(), sub)
    return "git" + m.group("sp") + sub


def git_global_options_dropped(command: str, *, anchored: bool = False) -> tuple[str, ...]:
    """The command with git's global options removed after every `git` word, plain and with inline
    aliases expanded (empty when there are none). ``anchored``: only a `git` at the very start counts."""
    out = []
    for expand in (False, True):
        if anchored:
            m = _GIT_GLOBAL_OPTIONS_RE.match(command)
            projected = command if m is None else _git_projection(m, expand) + command[m.end():]
        else:
            projected = _GIT_GLOBAL_OPTIONS_RE.sub(lambda m: _git_projection(m, expand), command)
        if projected != command:
            out.append(projected)
    return tuple(dict.fromkeys(out))


def with_git_global_options_dropped(variants):
    """Each variant, followed by its copies with git's global options dropped."""
    for variant in variants:
        yield variant
        yield from git_global_options_dropped(variant)
