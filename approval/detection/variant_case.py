"""The case the pattern pass reads a detection variant in.

Moved verbatim from :mod:`approval.detection.patterns` (size ratchet); see `_iter_dangerous_descriptions` there.
"""

import re


def _lower_preserving_flags(command: str) -> str:
    """Lowercase a detection variant for the pattern pass while keeping dash-prefixed tokens
    byte-for-byte, so case-dependent flags keep their distinction. All dangerous patterns are
    compiled case-insensitively, so preserved flag case is invisible to them except where a
    pattern explicitly scopes a case-sensitive group. Non-flag tokens (command words, quoted
    prose, paths) are lowercased exactly as before; separators and whitespace are untouched."""
    return ''.join(t if t.startswith('-') else t.lower() for t in re.split(r'(\s+)', command))
