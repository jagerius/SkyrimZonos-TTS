r"""Text preparation in front of the ZONOS3 engine (E2.T3.M2).

The Skyrim mod decorates lines with ``[kategoria-wartość]`` prosody/emotion
bracket tags (higgs3 README:97). ZONOS3 has no vocabulary for them and would
speak the brackets aloud, so :func:`prepare_text` strips them with the exact
higgs3 wrapper shape — ``re.sub(r"\[[^\]\n]{0,60}\]", "", t)`` — plus a
collapse of the whitespace the removal leaves behind. The 60-char content cap
deliberately keeps long bracketed prose (stage directions) intact, and the
``[^\\]\n]`` class means a tag may never span a line break.

The knob lives in ``config.text`` (loader section ``text``); the schema field
is the boolean ``strip_bracket_tags`` (True → "strip", False → "pass"), where
``"pass"`` forwards the mod text verbatim for debugging. :func:`handling_for`
is that mapping; the string constants mirror the planned
``text.tag_handling: "strip"|"pass"`` vocabulary.
"""

from __future__ import annotations

import re

#: Forwarding mode: the text reaches the engine exactly as the mod sent it.
PASS = "pass"

#: Production mode: bracket tags are removed before the engine sees the text.
STRIP = "strip"

#: ``[kategoria-wartość]`` marker; content is at most 60 chars and never a
#: newline or a closing bracket (frozen higgs3 shape — do not "improve").
BRACKET_TAG_RE = re.compile(r"\[[^\]\n]{0,60}\]")

#: Runs of spaces/tabs left where a tag used to sit (newlines are preserved).
_REPEATED_SPACES_RE = re.compile(r"[ \t]{2,}")


def handling_for(strip_bracket_tags: bool) -> str:
    """Map ``config.text.strip_bracket_tags`` to a :func:`prepare_text` mode."""
    return STRIP if strip_bracket_tags else PASS


def prepare_text(text: str, handling: str = STRIP) -> str:
    """Return ``text`` ready for the engine, honouring the tag-handling mode.

    Args:
        text: raw line from the mod (caller guarantees it is a ``str``).
        handling: :data:`STRIP` (remove bracket tags, collapse leftover
            spaces, trim the ends) or :data:`PASS` (identity, debug mode).

    Returns:
        The prepared text — may be empty when the input was only tags; the
        caller decides whether that is a validation error.

    Raises:
        ValueError: ``handling`` is neither :data:`STRIP` nor :data:`PASS`.
    """
    if handling == PASS:
        return text
    if handling != STRIP:
        raise ValueError(f"nieznany tryb text.tag_handling: {handling!r} (oczekiwano 'strip' lub 'pass')")
    collapsed = _REPEATED_SPACES_RE.sub(" ", BRACKET_TAG_RE.sub("", text))
    return collapsed.strip()
