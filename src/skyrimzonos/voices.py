"""Upload resolution and the local samples override index (E2.T1.M1).

The Gradio UI hands the voice-cloning slot whatever the browser upload
became server-side: a ``GradioUpload``/NamedString object (``.name`` is the
temp file), a ``gradio.data_classes.FileData`` model or its wire dict
(``path`` is an absolute file inside ``GRADIO_TEMP_DIR``; ``orig_name`` is a
bare filename, never a path), or — with ``type="filepath"`` — a plain path
string. :func:`resolve_upload` collapses all of those into a single existing
filesystem path (or ``None``); it never hardcodes a temp directory.

:class:`SamplesIndex` mirrors the original wrapper's ``_local_sample``:
an operator can drop a curated clip into ``clone.samples_dir`` and it
overrides any upload sharing the same filename stem (case-insensitive), so
voice tests do not depend on the browser's randomised upload names. The
index is rebuilt whenever the directory's mtime moves, which NTFS bumps on
entry create/delete/rename — clips can appear while the server runs.

:class:`EmbeddingCache` (E2.T2.M1) closes the loop: a resolved clip's
speaker embedding is keyed by ``sha256`` of its raw bytes and cached as
``clone.cache_dir/<sha>.npy``, computed on miss through ``spk-encoder-cli``
(failures collapse to ``(None, sha)`` — the inline fallback is the
caller's call).

:class:`VoiceResolver` (E2.T2.M2) turns a clip into the speaker dict a
generation request carries: disk/session embedding first (hit = no CLI, no
``POST /v2/speakers``), an in-memory ``sha -> speaker_embedding_id`` session
map in between, inline ``speaker_audio_base64`` as the emergency exit — the
forbidden ``"reference"`` mode never appears anywhere.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import logging
import os
import struct
import subprocess
from pathlib import Path
from typing import Any

from .config import PROJEKT_DIR
from .engine import EngineError

logger = logging.getLogger(__name__)

#: Audio extensions eligible as local overrides, in priority order (the
#: original SAMPLE_EXTENSIONS list; .m4a, not the card's ".m43" typo).
SAMPLE_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus")

#: Substrings that disqualify an upload stem from ever touching the index
#: (path-traversal guard: we match bare stems, never join raw paths).
_UNSAFE_STEM_PARTS = ("..", "/", "\\", os.sep, "\x00")


def resolve_upload(speaker_audio: Any) -> str | None:
    """Collapse a Gradio voice slot into an existing filesystem path.

    Handles, in order: ``None`` -> ``None``; objects exposing ``.name`` or
    ``.path`` string attributes whose file exists (Gradio 5 uploads and
    ``FileData`` instances); dicts with a ``path`` or ``name`` string key
    (the ``FileData`` wire shape: ``path``/``orig_name``/``url``); and raw
    path strings. Anything else, or a path that does not exist on disk,
    resolves to ``None`` — callers treat that as "no reference audio".

    The value is never copied or held: only the path string is returned.
    """
    if speaker_audio is None:
        return None
    for attr in ("name", "path"):
        value = getattr(speaker_audio, attr, None)
        if isinstance(value, str) and os.path.exists(value):
            return value
    if isinstance(speaker_audio, dict):
        value = speaker_audio.get("path") or speaker_audio.get("name")
        if isinstance(value, str) and os.path.exists(value):
            return value
    if isinstance(speaker_audio, str) and os.path.exists(speaker_audio):
        return speaker_audio
    logger.warning("could not resolve speaker audio upload of type %s", type(speaker_audio).__name__)
    return None


def _stem_key(stem: str) -> str:
    """Fold a stem for index lookups (case-insensitive across platforms)."""
    return os.path.normcase(stem).lower()


class SamplesIndex:
    """``lower(stem) -> path`` view of ``samples_dir`` with mtime invalidation.

    Args:
        samples_dir: directory of curated clips, i.e. ``clone.samples_dir``
            from the config loader. Relative values are resolved against
            :data:`~skyrimzonos.config.PROJEKT_DIR`, matching the loader.

    Only files whose suffix is in :data:`SAMPLE_EXTENSIONS` are indexed; a
    stem present under several extensions wins in that tuple's order. A
    missing or unreadable directory yields an empty index, never an error.
    """

    def __init__(self, samples_dir: str | Path) -> None:
        raw = Path(str(samples_dir))
        self._dir = raw if raw.is_absolute() else PROJEKT_DIR / raw
        self._entries: dict[str, Path] = {}
        self._dir_mtime: float | None = None

    @property
    def directory(self) -> Path:
        """Absolute samples directory this index watches."""
        return self._dir

    def _current_dir_mtime(self) -> float | None:
        try:
            return os.path.getmtime(self._dir)
        except OSError:
            return None

    def _refresh(self) -> dict[str, Path]:
        """Rebuild the index iff the directory mtime moved since last time."""
        mtime = self._current_dir_mtime()
        if mtime == self._dir_mtime:
            return self._entries
        entries: dict[str, Path] = {}
        if mtime is not None:
            for entry in sorted(self._dir.iterdir()):
                try:
                    if not entry.is_file():
                        continue
                except OSError:  # racing deletion — skip the vanished entry
                    continue
                suffix = entry.suffix.lower()
                if suffix not in SAMPLE_EXTENSIONS:
                    continue
                key = _stem_key(entry.stem)
                if not key:
                    continue  # dot-files like ".wav" carry no usable stem
                previous = entries.get(key)
                if previous is None or SAMPLE_EXTENSIONS.index(suffix) < SAMPLE_EXTENSIONS.index(
                    previous.suffix.lower()
                ):
                    entries[key] = entry
        self._entries, self._dir_mtime = entries, mtime
        logger.info("local samples index: %d clip(s) in %s", len(entries), self._dir)
        return entries

    def override_for(self, upload_path: str) -> str | None:
        """Absolute path of the local clip sharing ``upload_path``'s stem.

        Matching is on the bare case-folded stem only (never on any joined
        component of ``upload_path``), and the indexed file must still exist
        at lookup time. Stems containing ``..``, separators or NUL are
        rejected outright as a path-traversal guard. ``None`` means "use the
        upload as-is".
        """
        if not upload_path:
            return None
        try:
            stem = Path(upload_path).stem
        except ValueError:
            return None
        if not stem or any(part in stem for part in _UNSAFE_STEM_PARTS):
            logger.warning("rejected sample-override lookup for unsafe stem %r", stem)
            return None
        match = self._refresh().get(_stem_key(stem))
        if match is None:
            return None
        if not os.path.isfile(match):
            return None
        return str(match)


#: Content-addressed speaker-embedding cache (E2.T2.M1).
_NPY_MAGIC = b"\x93NUMPY"
_EMBEDDING_DIM = 192
_F4_ITEMSIZE = 4
#: Wall-clock cap for one spk-encoder-cli run (card E2.T2.M1).
CLI_TIMEOUT_S = 120.0
#: The encoder GGUF the CLI is invoked with, as documented by the ggml
#: server README: ``spk-encoder-cli <spk-encoder.gguf> --audio <in> <out.npy> --cpu``.
#: Relative values are resolved against :data:`PROJEKT_DIR`.
SPK_MODEL_PATH = "gguf/spk-encoder.gguf"


def _valid_embedding_npy(data: bytes) -> bool:
    """True iff ``data`` is a ``.npy`` buffer holding a C-contiguous ``<f4`` (192,) vector.

    Stdlib header parse mirroring ``tools/spike/npyread.py``: the data block
    starts ``header_len`` bytes after the dict, never at a hardcoded byte 10
    (official default_voices ``.npy`` files pad their header to offset 128).
    """
    try:
        if not data.startswith(_NPY_MAGIC):
            return False
        major = data[6]
        if major == 1:
            header_len = struct.unpack_from("<H", data, 8)[0]
            dict_start = 10
        elif major == 2:
            header_len = struct.unpack_from("<I", data, 8)[0]
            dict_start = 12
        else:
            return False
        header = ast.literal_eval(data[dict_start : dict_start + header_len].decode("latin-1").strip())
        if not isinstance(header, dict) or header.get("fortran_order"):
            return False
        if header.get("descr") != "<f4":
            return False
        if tuple(header.get("shape", ())) != (_EMBEDDING_DIM,):
            return False
        expected = dict_start + header_len + _EMBEDDING_DIM * _F4_ITEMSIZE
        # exact size: any trailing garbage (e.g. an appended write) is corruption
        return len(data) == expected
    except (IndexError, KeyError, struct.error, SyntaxError, UnicodeDecodeError, ValueError):
        return False


class EmbeddingCache:
    """``sha256(clip bytes) -> cache/embeddings/<sha>.npy`` speaker embeddings.

    Args:
        cfg: application :class:`~skyrimzonos.config.Config`; only
            ``clone.cache_dir`` (sidecar directory) and ``engine.spk_cli``
            (encoder executable, the default when ``spk_cli`` is omitted)
            are read. Relative directories resolve against
            :data:`~skyrimzonos.config.PROJEKT_DIR`, like the config loader.
        spk_cli: full executable argv prefix (e.g.
            ``[sys.executable, "tests/stub_spk_cli.py"]`` in tests); the
            remaining argv is fixed: ``model --audio <clip> <out.npy> --cpu``,
            matching the CLI usage
            ``spk-encoder-cli <spk-encoder.gguf> --audio <ref.mp3|pcm.npy> <out.npy> [--gpu|--cpu]``.
        cli_timeout_s: wall-clock cap per CLI run; overridable for tests.

    ``ensure`` never retries in a loop: a corrupt sidecar is deleted and
    recomputed exactly once, and any CLI failure (missing executable,
    nonzero exit, timeout, garbage output) yields ``(None, sha)`` — the
    inline-base64 fallback is the caller's decision (E2.T3.M1).
    """

    def __init__(
        self,
        cfg: Any,
        spk_cli: list[str] | None = None,
        *,
        cli_timeout_s: float = CLI_TIMEOUT_S,
    ) -> None:
        raw = Path(str(cfg.clone.cache_dir))
        self._cache_dir = raw if raw.is_absolute() else PROJEKT_DIR / raw
        prefix = spk_cli if spk_cli is not None else [str(cfg.engine.spk_cli)]
        self._spk_cli = [str(part) for part in prefix]
        model = Path(str(SPK_MODEL_PATH))
        self._model_arg = str(model if model.is_absolute() else PROJEKT_DIR / model)
        self._cli_timeout_s = cli_timeout_s

    @property
    def cache_dir(self) -> Path:
        """Sidecar directory (``clone.cache_dir``, absolute)."""
        return self._cache_dir

    def key_for(self, clip_path: str | Path) -> str:
        """hex sha256 of the clip's raw bytes — the sidecar's cache key.

        Raises:
            FileNotFoundError: the clip does not exist on disk.
        """
        digest = hashlib.sha256()
        with open(clip_path, "rb") as clip:
            for chunk in iter(lambda: clip.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def sidecar_path(self, clip_path: str | Path) -> Path:
        """Sidecar ``<cache-dir>/<sha>.npy`` for this clip (may not exist)."""
        return self._cache_dir / f"{self.key_for(clip_path)}.npy"

    def get(self, clip_path: str | Path) -> bytes | None:
        """Cached ``.npy`` bytes for the clip, or ``None`` on miss.

        A sidecar that fails :func:`_valid_embedding_npy` is deleted (one
        shot) and reported as a miss, never returned.
        """
        path = self.sidecar_path(clip_path)
        if not path.is_file():
            return None
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if not _valid_embedding_npy(data):
            logger.warning("embedding sidecar %s is corrupt — removing", path)
            path.unlink(missing_ok=True)
            return None
        return data

    def put(self, clip_path: str | Path, npy_bytes: bytes) -> bytes | None:
        """Store ``npy_bytes`` as the clip's sidecar; returns them or ``None``.

        Invalid bytes are refused: nothing is written and a stale invalid
        sidecar is removed, so a later ``ensure`` recomputes.
        """
        path = self.sidecar_path(clip_path)
        if not _valid_embedding_npy(npy_bytes):
            logger.warning("refusing to cache invalid embedding sidecar for %s", clip_path)
            path.unlink(missing_ok=True)
            return None
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_dir / f"{path.stem}.{os.getpid()}.put.tmp.npy"
        try:
            tmp.write_bytes(npy_bytes)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return npy_bytes

    def ensure(self, clip_path: str | Path) -> tuple[bytes, str] | tuple[None, str]:
        """Return ``(npy_bytes, sha)`` on success, ``(None, sha)`` on any failure.

        Cache hit returns immediately; on a miss the encoder CLI runs
        exactly once (no shell, fixed argv, hard timeout). Failures —
        missing/unrunnable CLI, nonzero exit, timeout, unreadable or
        invalid output — are logged and collapse to ``(None, sha)`` so the
        caller can choose the inline fallback. The clip itself must exist
        (:exc:`FileNotFoundError` propagates from :meth:`key_for`).
        """
        sha = self.key_for(clip_path)
        cached = self.get(clip_path)
        if cached is not None:
            return cached, sha
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_dir / f"{sha}.{os.getpid()}.tmp.npy"
        argv = [*self._spk_cli, self._model_arg, "--audio", str(clip_path), str(tmp), "--cpu"]
        try:
            try:
                result = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=self._cli_timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                logger.warning("spk-encoder-cli timed out after %.0f s for sha=%s", self._cli_timeout_s, sha)
                return None, sha
            except OSError as exc:  # missing executable, bad argv — never a shell path
                logger.warning("spk-encoder-cli could not start for sha=%s: %s", sha, exc)
                return None, sha
            if result.returncode != 0:
                logger.warning(
                    "spk-encoder-cli exit=%d for sha=%s: %s",
                    result.returncode,
                    sha,
                    (result.stderr or result.stdout or "").strip()[:500],
                )
                return None, sha
            try:
                data = tmp.read_bytes()
            except FileNotFoundError:
                logger.warning("spk-encoder-cli exit=0 but no output file for sha=%s", sha)
                return None, sha
        finally:
            tmp.unlink(missing_ok=True)
        if not _valid_embedding_npy(data):
            logger.warning("spk-encoder-cli wrote an invalid embedding for sha=%s — dropped", sha)
            return None, sha
        self.put(clip_path, data)
        return data, sha


#: Lower-cased fragment the ggml server puts in its 400 body when a session's
#: ``speaker_embedding_id`` vanished (server restart wiped the session map).
UNKNOWN_SPEAKER_MARKER = "unknown speaker"


def is_unknown_speaker_error(exc: EngineError) -> bool:
    """True iff ``exc`` reports a speaker id the server no longer knows.

    Matches the ``detail`` field (case-insensitive), not the whole message:
    only the server's own rejection names the unknown id.
    """
    detail = exc.detail or ""
    return UNKNOWN_SPEAKER_MARKER in detail.lower()


class VoiceResolver:
    """``clip path -> speaker dict`` with an in-memory ``sha -> id`` session map.

    Args:
        cfg: application :class:`~skyrimzonos.config.Config`; only
            ``clone.samples_dir`` / ``clone.samples_override`` are read (the
            samples override index, E2.T1).
        engine: anything exposing ``register_embedding(npy_bytes) -> str``
            (production: :class:`~skyrimzonos.engine.EngineClient`), i.e.
            ``POST /v2/speakers``.
        cache: the :class:`EmbeddingCache` computing ``.npy`` sidecars (E2.T2.M1).

    ``voice_for`` order: disk/session cache first (hit = no CLI, no register);
    on a session miss the embedding is registered once and its id remembered.
    When the encoder failed (``ensure`` -> ``(None, sha)``) the voice falls
    back to inline audio: ``{"speaker_audio_base64": b64(clip)}`` while the
    request keeps ``speaker_mode: "embedding"`` (the server encodes lazily
    with its 45 MB spk-encoder) — the ``"reference"`` mode is forbidden
    (PLAN pułapka 1), so no returned dict ever carries ``speaker_mode`` at
    all. A failed (negative) result is deliberately NOT cached: the next call
    re-runs the encoder, and the inline fallback is returned every time.
    """

    def __init__(self, cfg: Any, engine: Any, cache: EmbeddingCache) -> None:
        self._cfg = cfg
        self._engine = engine
        self._cache = cache
        self._samples = SamplesIndex(cfg.clone.samples_dir)
        self._session: dict[str, str] = {}

    @property
    def session_map(self) -> dict[str, str]:
        """Live ``sha -> speaker_embedding_id`` view (tests/introspection only)."""
        return self._session

    def clip_for(self, upload_path: str) -> str:
        """The clip actually used for ``upload_path``: samples override wins.

        Mirrors the original wrapper's ``_local_sample`` precedence (E2.T1);
        disabled by ``clone.samples_override=False``.
        """
        if not self._cfg.clone.samples_override:
            return upload_path
        return self._samples.override_for(upload_path) or upload_path

    def voice_for(self, clip_path: str) -> dict[str, str]:
        """Speaker dict for one clip — embedding id, or inline base64 on failure.

        Never returns ``speaker_mode`` (forced to ``"embedding"`` at request
        level by EngineClient) and never the forbidden ``"reference"`` mode.
        """
        npy, sha = self._cache.ensure(clip_path)
        if npy is None:
            logger.warning("fallback-inline sha=%s — speaker_audio_base64 w zadaniu", sha)
            clip_bytes = Path(clip_path).read_bytes()
            return {"speaker_audio_base64": base64.b64encode(clip_bytes).decode("ascii")}
        speaker_id = self._session.get(sha)
        if speaker_id is None:
            speaker_id = self._engine.register_embedding(npy)
            self._session[sha] = speaker_id
        return {"speaker_embedding_id": speaker_id}

    def reset_session(self) -> None:
        """Forget every remembered ``sha -> id`` (server restart, E2.T2.M2).

        The on-disk embedding cache survives untouched, so the next
        :meth:`voice_for` re-registers from the sidecar without running the
        CLI again (card: „unknown → re-register”).
        """
        count = len(self._session)
        self._session.clear()
        logger.warning("czyszczę mapę sesji speaker id — wygasło %d głosów", count)
