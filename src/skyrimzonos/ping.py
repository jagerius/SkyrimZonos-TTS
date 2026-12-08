"""Ping keyword recognition and the pre-baked silence reply (E1.T5.M1).

The original SkyrimNet-Zonos.py answers the literal ``"ping"`` probe with a
short silence file straight from disk, so a liveness check never occupies
the TTS queue. This module keeps the original predicate *exactly*: equality
after ``strip().lower()``, never a prefix test — "ping me later" is an
ordinary sentence that must reach the engine.
"""

from __future__ import annotations

from .config import PROJEKT_DIR

#: The single keyword the wrapper answers with silence (original: ``text == "ping"``).
PING_KEYWORD = "ping"

#: Pre-baked reply for a reference-less ping: 44 100 Hz mono 16-bit PCM,
#: 0.25 s, generated with ffmpeg (``anullsrc``) per the E1.T5.M1 task card.
SILENCE_FILENAME = "silence_250ms.wav"

#: Directory under the project root that ships static audio served read-only
#: (DESIGN §11); the silence asset must NOT live in the temporary ``output/``.
ASSETS_DIRNAME = "assets"

#: Absolute path handed back by ``generate_audio`` for a disk ping. The
#: project root comes from config, so it is a plain drive-anchored Windows
#: path without the ``\\?\`` extended prefix.
SILENCE_PATH = PROJEKT_DIR / ASSETS_DIRNAME / SILENCE_FILENAME


def is_ping(text: object) -> bool:
    """Return True only for the literal keyword ``"ping"`` (trimmed, case-folded).

    Accepts any slot value (Gradio may deliver ``None``/numbers); compares
    ``str(text).strip().lower()`` against :data:`PING_KEYWORD`. Deliberately
    not a prefix/contains match: "ping me later" stays a normal generation
    request, exactly as in the original app.
    """
    return text is not None and str(text).strip().lower() == PING_KEYWORD
