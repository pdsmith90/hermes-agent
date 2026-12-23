"""The case the pattern pass reads a detection variant in.

Moved verbatim from :mod:`approval.detection.patterns` (size ratchet); see `_iter_dangerous_descriptions` there.
The lowered variant keeps its original text (fix round 3 of group (d), FD2MF6 and FD2L1): bash's program and
variable names are case-sensitive, and on a case-sensitive file system ``CAT`` or ``WC`` is whatever program someone
put in PATH, so a reader that trusts a name reads it in the case the command spells it.
"""

import re


class LoweredVariant(str):
    """A lower-cased detection variant; ``original`` is the text it was lowered from."""

    original: str

    def __new__(cls, lowered: str, original: str) -> "LoweredVariant":
        text = super().__new__(cls, lowered)
        text.original = original
        return text


def original_case(text: str) -> str | None:
    """The text *text* was lowered from, offset for offset, or None when lowering changed a length (``İ``): then no
    offset of *text* names the same character in it. A text that was never lowered is its own original."""
    original = getattr(text, "original", text)
    return original if len(original) == len(text) else None


def _lower_preserving_flags(command: str) -> str:
    """Lowercase a detection variant for the pattern pass while keeping dash-prefixed tokens
    byte-for-byte, so case-dependent flags keep their distinction. All dangerous patterns are
    compiled case-insensitively, so preserved flag case is invisible to them except where a
    pattern explicitly scopes a case-sensitive group. Non-flag tokens (command words, quoted
    prose, paths) are lowercased exactly as before; separators and whitespace are untouched.
    The result keeps *command* as its ``original`` (:class:`LoweredVariant`)."""
    lowered = ''.join(t if t.startswith('-') else t.lower() for t in re.split(r'(\s+)', command))
    return LoweredVariant(lowered, command)
