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
_SOURCES: dict[int, tuple[str, tuple[str, ...]]] = {}
_LOCK = threading.Lock()


def original_case(text: str) -> str | None:
    """The text *text* was lowered from, offset for offset, or None: when *text* is no recent result of
    :func:`_lower_preserving_flags` (a slice, an evicted or a foreign text), or when lowering changed a length
    (``İ``), so that no offset of *text* names the same character in it. None gives no exemption (fail closed)."""
    entry = _ORIGINALS.get(id(text))
    if entry is None or entry[0] is not text or len(entry[1]) != len(text):
        return None
    return entry[1]


def note_source(variant: str, command: str) -> str:
    """Keep *command* as one of the texts *variant* is a detection variant of (decision 82, 2026-12-23), and return
    *variant*: the numeric fetch reading reads the command as bash reads it, not the variant (whose line breaks and
    lowering are no bash)."""
    with _LOCK:
        entry = _SOURCES.pop(id(variant), None)
        sources = entry[1] if entry is not None and entry[0] is variant else ()
        _SOURCES[id(variant)] = (variant, sources if command in sources else (*sources, command))
        while len(_SOURCES) > _KEPT:
            del _SOURCES[next(iter(_SOURCES))]
    return variant


def variant_sources(text: str) -> tuple[str, ...]:
    """The commands the lowered variant *text* was read from (:func:`note_source`), or none: a slice, an evicted or
    a foreign text gives no exemption (fail closed). A length change in lowering (``İ``) loses nothing here."""
    entry = _ORIGINALS.get(id(text))
    if entry is None or entry[0] is not text:
        return ()
    found = _SOURCES.get(id(entry[1]))
    return found[1] if found is not None and found[0] is entry[1] else ()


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
