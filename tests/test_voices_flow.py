"""E2.T2.M2 — VoiceResolver + generate_audio integration against FakeEngine.

Every encoder-CLI touch goes through ``tests/stub_spk_cli.py`` (the E2.T2.M1
counter stub) and every engine touch through the extended ``FakeEngine``
(register/generate counters, ``speakers=[]`` and ``unknown_speaker_once``
hooks). Coverage per card:

1. same clip twice → register call_count == 1, CLI (stub) ran exactly once;
2. CLI failure → inline ``speaker_audio_base64`` while ``speaker_mode``
   stays ``"embedding"`` (never the forbidden ``"reference"``) +
   ``fallback-inline sha=`` WARNING; a negative is NOT cached;
3. no reference and no advertised voice → ``(None, seed)`` + last_error
   ``voice required``, without an exception;
4. unknown speaker id → session map reset, re-register, success on the
   second generate (fake answers the first with 400 "unknown speaker");
5. samples override wins over the upload (fake sees the local clip's
   embedding bytes, provably not the upload's).
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import logging
import sys
from pathlib import Path

import pytest

import stub_spk_cli
from fake_engine import FakeEngine
from skyrimzonos import app as app_module
from skyrimzonos import slots
from skyrimzonos.config import Config
from skyrimzonos.engine import SHA12_LENGTH, EngineClient
from skyrimzonos.voices import EmbeddingCache, VoiceResolver

STUB_PATH = Path(__file__).resolve().parent / "stub_spk_cli.py"


# ---- shared helpers ---------------------------------------------------------


def make_args(text, seed, speaker=None, language="en-us") -> list:
    """All 29 positional slot values with 1/2/3/26 set (frozen contract)."""
    args: list = [None] * slots.SLOT_COUNT
    args[0] = "zonos3"
    args[1] = text  # Text
    args[2] = language  # Language
    args[3] = speaker  # Speaker Audio (slot 3)
    args[26] = seed  # Seed
    return args


def expected_speaker_name(npy_bytes: bytes) -> str:
    """The ``sz-<sha12>`` name EngineClient.register_embedding derives from npy
    (E4.U3: it travels as ``speaker_embedding_name`` — the wire has no ``name``)."""
    return f"sz-{hashlib.sha256(npy_bytes).hexdigest()[:SHA12_LENGTH]}"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@contextlib.contextmanager
def fake_and_client(fake_kwargs: dict | None = None):
    """Started FakeEngine + a production EngineClient pointed at it."""
    fake = FakeEngine(**(fake_kwargs or {}))
    fake.start()
    client = EngineClient(f"http://127.0.0.1:{fake.port}")
    try:
        yield fake, client
    finally:
        client.close()
        fake.stop()


def build_resolver(fake: FakeEngine, client: EngineClient, tmp_path: Path, stub_prefix: list):
    """VoiceResolver over the fake, with the stub CLI and tmp dirs (no repo state)."""
    cfg = Config()
    cfg.clone.cache_dir = tmp_path / "embeddings"
    cfg.clone.samples_dir = tmp_path / "samples"
    cache = EmbeddingCache(cfg, stub_prefix)
    return VoiceResolver(cfg, client, cache), cache


@pytest.fixture
def stub_prefix(monkeypatch, tmp_path) -> list[str]:
    """argv prefix for the stub CLI + the env-wired call counter."""
    counter = tmp_path / "stub_calls.log"
    monkeypatch.setenv("STUB_SPK_COUNTER", str(counter))
    return [sys.executable, str(STUB_PATH)]


@pytest.fixture
def clip(tmp_path) -> Path:
    """A fake reference clip whose raw bytes drive the stub's embedding."""
    path = tmp_path / "ref.wav"
    path.write_bytes(b"skyrim-zonos-e2-flow-clip-" + bytes(range(48, 96)))
    return path


@contextlib.contextmanager
def wired_flow(stub_prefix, tmp_path, fake_kwargs: dict | None = None):
    """The whole app wired to a fresh fake engine + injected test resolver.

    Mirrors the E1 ``wired_engine`` convention: env before the lazy engine
    singleton (the app builds its own client from ``SZ_ENGINE__URL``; the
    resolver rides a second client on the same fake), everything installed
    and uninstalled around the ``with`` body.
    """
    fake = FakeEngine(**(fake_kwargs or {}))
    fake.start()
    url = f"http://127.0.0.1:{fake.port}"
    app_module.set_engine_client(None)
    previous_env = app_module.os.environ.get("SZ_ENGINE__URL")
    app_module.os.environ["SZ_ENGINE__URL"] = url
    with contextlib.closing(EngineClient(url)) as client:
        resolver, cache = build_resolver(fake, client, tmp_path, stub_prefix)
        app_module.set_voice_resolver(resolver)
        jobs_before, error_before = app_module._jobs, app_module._last_error
        app_module._jobs = 0
        app_module._last_error = None
        try:
            yield fake, resolver, cache
        finally:
            app_module._jobs, app_module._last_error = jobs_before, error_before
            app_module.set_voice_resolver(None)
    if previous_env is None:
        app_module.os.environ.pop("SZ_ENGINE__URL", None)
    else:
        app_module.os.environ["SZ_ENGINE__URL"] = previous_env
    app_module.set_engine_client(None)  # closes the client the app built
    fake.stop()


def stub_calls(tmp_path: Path) -> int:
    log = tmp_path / "stub_calls.log"
    if not log.is_file():
        return 0
    return len(log.read_text(encoding="utf-8").splitlines())


# ---- 1: same clip → one CLI run, one register -------------------------------


def test_same_clip_registers_and_encodes_once(stub_prefix, tmp_path, clip) -> None:
    """Two voice_for calls share the session map: register once, CLI once."""
    with fake_and_client() as (fake, client):
        resolver, _cache = build_resolver(fake, client, tmp_path, stub_prefix)

        first = resolver.voice_for(clip)
        second = resolver.voice_for(clip)

        assert first == second == {"speaker_embedding_id": "fake-spk-1"}
        assert fake.register_request_count == 1
        assert stub_calls(tmp_path) == 1
        npy = stub_spk_cli.embedding_bytes(clip.read_bytes())
        assert fake.last_register_body == {
            "speaker_embedding_base64": b64(npy),
            "speaker_embedding_name": expected_speaker_name(npy),
        }
        # the voice dict never carries the forbidden reference machinery
        assert "speaker_mode" not in first
        assert "speaker_audio_base64" not in second


# ---- 2: encoder failure → inline base64, mode stays embedding, no caching ---


def test_inline_fallback_dict_warning_and_negative_not_cached(
    stub_prefix, tmp_path, clip, monkeypatch, caplog
) -> None:
    """A failed ensure yields base64 inline every time — never a cached voice."""
    with fake_and_client() as (fake, client):
        resolver, cache = build_resolver(fake, client, tmp_path, stub_prefix)
        ensure_calls: list = []

        def always_fail(clip_path):
            ensure_calls.append(clip_path)
            return None, cache.key_for(clip_path)

        monkeypatch.setattr(cache, "ensure", always_fail)
        with caplog.at_level(logging.WARNING, logger="skyrimzonos.voices"):
            first = resolver.voice_for(clip)
            second = resolver.voice_for(clip)

        expected = {"speaker_audio_base64": b64(clip.read_bytes())}
        assert first == second == expected
        assert len(ensure_calls) == 2  # the (None, sha) negative is not a cached voice
        assert fake.register_request_count == 0
        sha = cache.key_for(clip)
        assert f"fallback-inline sha={sha}" in caplog.text


def test_flow_inline_fallback_body_keeps_embedding_mode(
    stub_prefix, tmp_path, clip, monkeypatch
) -> None:
    """End to end: a CLI-less request still speaks speaker_mode=embedding."""
    with wired_flow(stub_prefix, tmp_path) as (fake, _resolver, cache):
        monkeypatch.setattr(cache, "ensure", lambda path: (None, cache.key_for(path)))

        audio, echoed = app_module.generate_audio(*make_args("inline hello", 7, speaker=str(clip)))

        assert audio is not None and echoed == 7
        body = fake.last_generate_body
        assert body is not None, "POST /v2/generate nie dotarl do silnika"
        assert body["speaker_audio_base64"] == b64(clip.read_bytes())
        assert body["speaker_mode"] == "embedding"
        assert fake.register_request_count == 0
        assert "reference" not in json.dumps(body)


# ---- 3: no reference and no voice → voice required, no exception -----------


def test_voice_required_without_reference_or_default_voice(
    stub_prefix, tmp_path
) -> None:
    """Neither slot 3 nor GET /v2/speakers offers a voice → (None, seed)."""
    with wired_flow(stub_prefix, tmp_path, fake_kwargs={"speakers": []}):
        audio, echoed = app_module.generate_audio(*make_args("hello there", 9))

        assert audio is None
        assert echoed == 9
        assert app_module._last_error is not None
        assert "voice required" in app_module._last_error


# ---- 4: unknown speaker id → reset map, re-register, generate again --------


def test_unknown_speaker_id_re_registers_then_succeeds(
    stub_prefix, tmp_path, clip
) -> None:
    """Fake answers the first id with 400 'unknown speaker'; recovery once."""
    with wired_flow(
        stub_prefix, tmp_path, fake_kwargs={"unknown_speaker_once": True}
    ) as (fake, resolver, _cache):
        audio, echoed = app_module.generate_audio(*make_args("re-register me", 5, speaker=str(clip)))

        assert audio is not None and echoed == 5
        assert fake.generate_request_count == 2
        assert fake.register_request_count == 2  # original + one re-registration
        assert stub_calls(tmp_path) == 1  # encoder once; recovery re-registered from disk cache
        assert fake.last_generate_body["speaker_embedding_id"] == "fake-spk-2"
        assert app_module._last_error is None
        assert len(resolver.session_map) == 1


# ---- 5: samples override beats the upload ----------------------------------


def test_samples_override_wins_over_upload(stub_prefix, tmp_path) -> None:
    """Curated samples/hero.wav replaces the browser's hero.mp3 by stem.

    Discriminated by content: the fake's registration carries the override
    clip's embedding bytes (and name), provably not the upload's.
    """
    samples = tmp_path / "samples"
    samples.mkdir()
    override_clip = samples / "hero.wav"
    override_clip.write_bytes(b"curated-local-hero-A")
    upload_dir = tmp_path / "upload"
    upload_dir.mkdir()
    upload = upload_dir / "hero.mp3"
    upload.write_bytes(b"browser-upload-B")

    with wired_flow(stub_prefix, tmp_path) as (fake, _resolver, _cache):
        audio, _ = app_module.generate_audio(*make_args("override me", 8, speaker=str(upload)))

        assert audio is not None
        assert fake.register_request_count == 1
        override_npy = stub_spk_cli.embedding_bytes(override_clip.read_bytes())
        upload_npy = stub_spk_cli.embedding_bytes(upload.read_bytes())
        body = fake.last_register_body
        assert body["speaker_embedding_base64"] == b64(override_npy)
        assert body["speaker_embedding_base64"] != b64(upload_npy)
        assert body["speaker_embedding_name"] == expected_speaker_name(override_npy)


# ---- 6: the forbidden "reference" mode never reaches the wire --------------


def test_generation_body_never_mentions_reference(stub_prefix, tmp_path, clip) -> None:
    """Registering path proof for the grep-style card requirement: the full
    request body (and every voice dict) is 'reference'-free and pins
    speaker_mode == 'embedding'."""
    with wired_flow(stub_prefix, tmp_path) as (fake, resolver, _cache):
        voice = resolver.voice_for(clip)
        audio, _ = app_module.generate_audio(*make_args("mode audit", 3, speaker=str(clip)))

        assert audio is not None
        body = fake.last_generate_body
        assert body is not None
        assert body["speaker_mode"] == "embedding"
        assert "reference" not in json.dumps(body)
        assert "reference" not in json.dumps(voice)
