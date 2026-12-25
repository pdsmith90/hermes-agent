"""The case the pattern pass reads a detection variant in.

Moved verbatim from :mod:`approval.detection.patterns` (size ratchet); see `_iter_dangerous_descriptions` there.
The lowered variant's original text stays known (fix round 3 of group (d), FD2MF6 and FD2L1): bash's program and
variable names are case-sensitive, and on a case-sensitive file system ``CAT`` or ``WC`` is whatever program someone
put in PATH, so a reader that trusts a name reads it in the case the command spells it.

The lowered text stays a plain ``str``: CPython's specialised indexing works on the exact type only, and a subclass
made every scanner of the pattern pass about a quarter slower. The original is kept beside it instead, for the most
recent lowerings, keyed by the lowered object's identity (the entry holds the object, so its id is not reused).
"""

import re
import threading

_KEPT = 256
_ORIGINALS: dict[int, tuple[str, str]] = {}
_LOCK = threading.Lock()


def original_case(text: str) -> str | None:
    """The text *text* was lowered from, offset for offset, or None: when *text* is no recent result of
    :func:`_lower_preserving_flags` (a slice, an evicted or a foreign text), or when lowering changed a length
    (``İ``), so that no offset of *text* names the same character in it. None gives no exemption (fail closed)."""
    entry = _ORIGINALS.get(id(text))
    if entry is None or entry[0] is not text or len(entry[1]) != len(text):
        return None
    return entry[1]


_STRIPPED: dict[int, str] = {}


def skip_closed_list(variant: str) -> str:
    """*variant*, kept as a detection variant whose structure the closed list of group (d) must not read; the fetch
    reading reads every variant. Two kinds (fix round 1): the deobfuscated variant takes the quotes out of what the
    command-word walker reads as a command word, and there a ``$(…)`` the walker takes for a word loses the quotes
    of its body, so ``jq '.a | .b'`` reads as a pipe (CLMF5); the whitespace-squeezed variant joins every line, so a
    heredoc body reads as words of its owner's line (CLMF7). Kept by identity, for the most recent ones."""
    return _keep(_STRIPPED, variant)


def skips_closed_list(text: str) -> bool:
    """Whether *text*, or the variant it was lowered from, is a recent :func:`skip_closed_list` variant. False for
    any other text, and for one evicted (the closed list then reads it: fail closed)."""
    text = original_case(text) or text
    return _STRIPPED.get(id(text)) is text


_UNMARKED: dict[int, str] = {}


def starts_unmarked(variant: str) -> str:
    """*variant*, kept as a detection variant into which no command-start marker was written (each source's first
    variant): every line break in it is the command's own. The variants that mark command starts write ``$((`` as
    ``$(⏎(``; in this one ``$(⏎(`` is a command substitution whose body opens a subshell, as bash reads it (fix
    round 1, CLMF1). Kept by identity, for the most recent ones."""
    return _keep(_UNMARKED, variant)


def is_unmarked(text: str) -> bool:
    """Whether *text*, or the variant it was lowered from, is a recent :func:`starts_unmarked` variant."""
    text = original_case(text) or text
    return _UNMARKED.get(id(text)) is text


def _keep(registry: dict[int, str], variant: str) -> str:
    if variant:
        with _LOCK:
            registry.pop(id(variant), None)
            registry[id(variant)] = variant
            while len(registry) > _KEPT:
                del registry[next(iter(registry))]
    return variant


def _lower_preserving_flags(command: str) -> str:
    """Lowercase a detection variant for the pattern pass while keeping dash-prefixed tokens
    byte-for-byte, so case-dependent flags keep their distinction. All dangerous patterns are
    compiled case-insensitively, so preserved flag case is invisible to them except where a
    pattern explicitly scopes a case-sensitive group. Non-flag tokens (command words, quoted
    prose, paths) are lowercased exactly as before; separators and whitespace are untouched.
    *command* is kept as the result's original (:func:`original_case`)."""
    lowered = ''.join(t if t.startswith('-') else t.lower() for t in re.split(r'(\s+)', command))
    with _LOCK:
        _ORIGINALS.pop(id(lowered), None)
        _ORIGINALS[id(lowered)] = (lowered, command)
        while len(_ORIGINALS) > _KEPT:
            del _ORIGINALS[next(iter(_ORIGINALS))]
    return lowered
