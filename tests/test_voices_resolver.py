"""Tests for skyrimzonos.voices — resolve_upload + SamplesIndex (E2.T1.M1)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from skyrimzonos.config import PROJEKT_DIR
from skyrimzonos.voices import SAMPLE_EXTENSIONS, SamplesIndex, resolve_upload


class NamedStringLike:
    """Stand-in for Gradio's NamedString/GradioUpload: path lives in ``.name``."""

    def __init__(self, name: str) -> None:
        self.name = name


class FilePathLike:
    """Stand-in for ``gradio.data_classes.FileData`` instances (``.path`` attr).

    Gradio 5.38 FileData fields are path/url/size/orig_name/mime_type/...;
    there is deliberately NO ``.name`` attribute here, matching the probe.
    """

    def __init__(self, path: str) -> None:
        self.path = path


def touch_file(path: Path, payload: bytes = b"RIFF fake wav") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


# --------------------------------------------------------------------------
# resolve_upload
# --------------------------------------------------------------------------


def test_resolve_named_string_object(tmp_path: Path) -> None:
    upload = touch_file(tmp_path / "gradio-cache" / "RALD6.wav")
    assert resolve_upload(NamedStringLike(str(upload))) == str(upload)


def test_resolve_object_with_path_attribute(tmp_path: Path) -> None:
    upload = touch_file(tmp_path / "temp" / "clip.flac")
    assert resolve_upload(FilePathLike(str(upload))) == str(upload)


def test_resolve_filed_data_wire_dict(tmp_path: Path) -> None:
    upload = touch_file(tmp_path / "temp" / "clip.wav")
    wire = {
        "path": str(upload),
        "orig_name": "Ralds Cool Guy.wav",  # bare filename, never used as a path
        "url": f"/gradio_api/file={upload.as_posix()}",
        "size": 12,
        "mime_type": "audio/wav",
        "is_stream": False,
        "meta": {"_type": "gradio.FileData"},
    }
    assert resolve_upload(wire) == str(upload)


def test_resolve_real_gradio_filed_instance(tmp_path: Path) -> None:
    gradio = pytest.importorskip("gradio")
    from gradio.data_classes import FileData

    assert gradio.__version__.startswith("5.")
    upload = touch_file(tmp_path / "temp" / "real.wav")
    assert resolve_upload(FileData(path=str(upload), orig_name="real.wav")) == str(upload)


def test_resolve_raw_path_string(tmp_path: Path) -> None:
    upload = touch_file(tmp_path / "temp" / "plain.ogg")
    assert resolve_upload(str(upload)) == str(upload)


def test_resolve_none_is_none() -> None:
    assert resolve_upload(None) is None


def test_resolve_nonexistent_paths_are_none(tmp_path: Path) -> None:
    ghost = str(tmp_path / "temp" / "missing.wav")
    assert resolve_upload(ghost) is None
    assert resolve_upload({"path": ghost}) is None
    assert resolve_upload(NamedStringLike(ghost)) is None
    assert resolve_upload({"orig_name": "x.wav"}) is None  # no usable path key


# --------------------------------------------------------------------------
# SamplesIndex.override_for
# --------------------------------------------------------------------------


def test_override_hit_is_case_insensitive(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    local = touch_file(samples / "Ralds.wav")
    index = SamplesIndex(samples)
    upload = tmp_path / "gradio-cache" / "RALDS.mp3"
    assert index.override_for(str(upload)) == str(local)


def test_override_different_stem_is_none(tmp_path: Path) -> None:
    touch_file(tmp_path / "samples" / "Ralds.wav")
    index = SamplesIndex(tmp_path / "samples")
    assert index.override_for(str(tmp_path / "temp" / "Mjoll.wav")) is None


def test_override_ignores_non_audio_entries(tmp_path: Path) -> None:
    touch_file(tmp_path / "samples" / "Ralds.txt")
    index = SamplesIndex(tmp_path / "samples")
    assert index.override_for(str(tmp_path / "temp" / "Ralds.wav")) is None


def test_override_extension_priority_follows_tuple(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    touch_file(samples / "ralds.mp3")
    wav = touch_file(samples / "RALDS.WAV")
    index = SamplesIndex(samples)
    assert SAMPLE_EXTENSIONS.index(".wav") < SAMPLE_EXTENSIONS.index(".mp3")
    assert index.override_for("whatever/ralds.opus") == str(wav)


def test_override_rebuilt_when_dir_mtime_moves(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    samples.mkdir()
    index = SamplesIndex(samples)
    upload = tmp_path / "temp" / "Ralds.wav"
    assert index.override_for(str(upload)) is None  # empty dir, index cold

    touch_file(samples / "ralds.wav")
    # NTFS usually bumps the dir mtime on creation already; age it past any
    # stale cached value so the mtime check must rebuild deterministically.
    future = time.time() + 10.0
    os.utime(samples, (future, future))
    hit = index.override_for(str(upload))
    assert hit is not None and hit.lower() == str(samples / "ralds.wav").lower()


def test_override_dotdot_stem_rejected(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    touch_file(samples / "evil.wav")
    index = SamplesIndex(samples)
    # NTFS (and POSIX) forbid a *file* literally named "..", but a raw upload
    # string can still carry ".." as its final component: Path("evil/..").stem
    # is "..". The guard must reject it instead of consulting the index.
    assert Path("evil/..").stem == ".."
    assert index.override_for(str(tmp_path / "evil" / "..")) is None
    assert index.override_for("..") is None
    assert index.override_for("") is None


def test_override_missing_dir_is_none(tmp_path: Path) -> None:
    index = SamplesIndex(tmp_path / "no-such-dir")
    assert index.override_for(str(tmp_path / "temp" / "Ralds.wav")) is None


def test_relative_samples_dir_resolves_under_projekt_dir() -> None:
    index = SamplesIndex("samples")
    assert index.directory == PROJEKT_DIR / "samples"
