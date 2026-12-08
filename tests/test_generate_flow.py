"""E1.T4.M3 — pełna ścieżka ``generate_audio`` przeciwko FakeEngine (bez silnika).

Konfiguracja przez środowisko: ``SZ_ENGINE__URL`` na efemeryczny port
fałszywego serwera (loader czyta env przy leniwym starcie klienta).
Fałszywy serwer waliduje żądanie (``format``/``speaker_mode``) tak jak
prawdziwy — klient wysyłający błędną treść dostałby 400 i test by nie przeszedł.
"""
from __future__ import annotations

import wave
from pathlib import Path

import pytest

from fake_engine import CHUNK_FRAMES, CHUNKS_PER_GENERATION, SAMPLE_RATE, FakeEngine
from skyrimzonos import app as app_module
from skyrimzonos import slots

#: 0.3 s of 44100 Hz audio, the total length of the fake's stream.
EXPECTED_SECONDS = CHUNK_FRAMES * CHUNKS_PER_GENERATION / SAMPLE_RATE


def make_args(text: str | None, seed: object, language: str = "en-us") -> list:
    """Pełne 29 argumentów positionals z ustawionymi slotami 1/2/26."""
    args: list[object] = [None] * slots.SLOT_COUNT
    args[0] = "zonos3"
    args[1] = text  # Text (slot 1)
    args[2] = language  # Language (slot 2)
    args[26] = seed  # Seed (slot 26)
    return args


@pytest.fixture
def fake_engine(request: pytest.FixtureRequest):
    """FakeEngine na żywym porcie; parametr pośredni = flaga ``fail_generate``."""
    fail = request.param if hasattr(request, "param") else False
    engine = FakeEngine(fail_generate=fail)
    engine.start()
    try:
        yield engine
    finally:
        engine.stop()


@pytest.fixture
def wired_engine(fake_engine, monkeypatch):
    """Kieruje modułowy singleton klienta na fake'a i sprząta po teście."""
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)
    app_module.set_engine_client(None)  # nigdy nie dziedzicz klienta z innego testu
    monkeypatch.setenv("SZ_ENGINE__URL", f"http://127.0.0.1:{fake_engine.port}")
    try:
        yield fake_engine
    finally:
        app_module.set_engine_client(None)  # zamyka sockety; env cofa monkeypatch


def assert_readable_wav(audio: str) -> None:
    """Plik istnieje i jest czytelny modułem wave: mono 16-bit, 0,3 s ±1%."""
    path = Path(audio)
    assert path.is_file(), f"plik nie zostal zapisany: {audio}"
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == SAMPLE_RATE
        duration_s = wav.getnframes() / wav.getframerate()
    assert abs(duration_s - EXPECTED_SECONDS) <= 0.01 * EXPECTED_SECONDS, (
        f"czas trwania {duration_s:.4f} s poza ±1% od {EXPECTED_SECONDS} s"
    )


def test_generate_audio_float_seed_writes_wav(wired_engine) -> None:
    """Ścieżka szczęścia z seedem z Gradio jako float: plik WAV i echo == 7."""
    audio, echoed = app_module.generate_audio(*make_args("test", 7.0))
    assert echoed == 7
    assert audio is not None
    assert_readable_wav(audio)
    # Czyste zadanie musi wyczyscic ksiegowanie /health.
    assert app_module._last_error is None


def test_generate_audio_str_seed_writes_wav(wired_engine) -> None:
    """Ten sam przebieg, gdy Gradio wysyła seed jako tekst."""
    audio, echoed = app_module.generate_audio(*make_args("test", "7"))
    assert echoed == 7
    assert audio is not None
    assert_readable_wav(audio)


def test_request_body_passes_fake_server_validation(wired_engine) -> None:
    """Fake odpowiedział 200 tylko dlatego, że ciało żądania było poprawne."""
    audio, _ = app_module.generate_audio(*make_args("hello world", 7))
    assert audio is not None
    body = wired_engine.last_generate_body
    assert body is not None, "POST /v2/generate w ogole nie dotarl do silnika"
    assert body["format"] == "pcm"
    assert body["speaker_mode"] == "embedding"
    assert body["text"] == "hello world"
    assert body["seed"] == 7
    assert body["speaker_embedding_id"] == "default_test"


@pytest.mark.parametrize("fake_engine", [True], indirect=True)
def test_engine_400_returns_none_and_records_last_error(wired_engine) -> None:
    """Błąd silnika nie ucieka wyjątkiem na zewnątrz (kontrakt UI)."""
    audio, echoed = app_module.generate_audio(*make_args("test", 7.0))
    assert audio is None
    assert echoed == 7
    assert wired_engine.last_generate_body is not None  # żądanie faktycznie wysłane
    assert app_module._last_error is not None
    assert "400" in app_module._last_error


def test_empty_text_short_circuits_without_engine(wired_engine) -> None:
    """Pusty tekst (ping-ping SkyrimNet) nie dotyka silnika ani nie zapisuje pliku."""
    audio, echoed = app_module.generate_audio(*make_args(None, 7.0))
    assert audio is None
    assert echoed == 7
    assert wired_engine.last_generate_body is None
