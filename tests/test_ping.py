"""E1.T5.M1 — ping ciszą z dysku + logi zadaniowe (bez silnika przy pingu).

``CountingEngine`` liczy wywołania ``POST /v2/generate``: handler FakeEngine
ustawia ``last_generate_body`` przy każdym żądaniu, więc setter inkrementuje
licznik. Testy pingowe dowodzą licznika == 0; testy silnikowe == 1.
"""
from __future__ import annotations

import logging
import re
import wave
from pathlib import Path

import pytest

from fake_engine import FakeEngine
from skyrimzonos import app as app_module
from skyrimzonos import slots
from skyrimzonos.ping import SILENCE_PATH

#: Długość ciszy z karty zadania: 0,25 s (11 025 ramek przy 44 100 Hz).
SILENCE_SECONDS = 0.25


class CountingEngine(FakeEngine):
    """FakeEngine z licznikiem żądań generacji (setter body = jedno wywołanie).

    Bazowy ``__init__`` inicjalizuje ``last_generate_body`` wartością ``None``
    — tylko zapis ciała żądania (zawsze dict, nawet ``{}``) oznacza, że
    ``POST /v2/generate`` faktycznie dotarł do silnika.
    """

    def __init__(self, fail_generate: bool = False) -> None:
        self._generate_calls = 0
        self._last_body: dict | None = None
        super().__init__(fail_generate=fail_generate)

    @property
    def generate_calls(self) -> int:
        """Liczba żądań ``POST /v2/generate`` obsłużonych od startu."""
        return self._generate_calls

    @property
    def last_generate_body(self) -> dict | None:
        return self._last_body

    @last_generate_body.setter  # pyright: ignore[reportIncompatibleVariableOverride]
    def last_generate_body(self, body: dict | None) -> None:
        self._last_body = body
        if body is not None:
            self._generate_calls += 1


def make_args(text: str | None, seed: object, speaker: object = None, language: str = "en-us") -> list:
    """Pełne 29 argumentów positionals: sloty 1/2/3/26 (zamrożony kontrakt)."""
    args: list[object] = [None] * slots.SLOT_COUNT
    args[0] = "zonos3"
    args[1] = text  # Text (slot 1)
    args[2] = language  # Language (slot 2)
    args[3] = speaker  # Speaker/reference (slot 3)
    args[26] = seed  # Seed (slot 26)
    return args


@pytest.fixture
def counting_engine():
    """CountingEngine na żywym porcie; sprzątanie jak w test_generate_flow."""
    engine = CountingEngine()
    engine.start()
    try:
        yield engine
    finally:
        engine.stop()


@pytest.fixture
def wired_engine(counting_engine, monkeypatch):
    """Singleton klienta skierowany na liczącego fake'a; księgowanie wyzerowane."""
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)
    app_module.set_engine_client(None)
    monkeypatch.setenv("SZ_ENGINE__URL", f"http://127.0.0.1:{counting_engine.port}")
    try:
        yield counting_engine
    finally:
        app_module.set_engine_client(None)


def assert_silence_wav(audio: str) -> None:
    """``wave`` czyta plik ciszy: bez prefiksu ``\\\\?\\``, mono 16-bit, 0,25 s ±1%."""
    assert not audio.startswith("\\\\?\\"), f"rozszerzony prefix sciezki: {audio}"
    path = Path(audio)
    assert path.is_absolute(), f"sciezka nie jest absolutna: {audio}"
    assert path.name == "silence_250ms.wav"
    with wave.open(str(path), "rb") as wav:  # wave nie przyjmuje Path (CPython 3.12)
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 44100
        duration_s = wav.getnframes() / wav.getframerate()
    assert abs(duration_s - SILENCE_SECONDS) <= 0.01 * SILENCE_SECONDS, (
        f"czas trwania {duration_s:.4f} s poza ±1% od {SILENCE_SECONDS} s"
    )


def test_ping_without_reference_answers_from_disk(wired_engine, caplog) -> None:
    """Ping bez referencji: zero wywołań silnika, cisza z assets/, INFO z loga."""
    with caplog.at_level(logging.INFO, logger="skyrimzonos.app"):
        audio, echoed = app_module.generate_audio(*make_args("ping", 7.0))
    assert echoed == 7
    assert audio is not None
    assert audio == str(SILENCE_PATH)
    assert wired_engine.generate_calls == 0
    assert_silence_wav(audio)  # wave czyta assets/silence_250ms.wav
    assert "ping answered from disk" in caplog.text


@pytest.mark.parametrize("text", ["ping me later", "PING ME LATER", "ping."])
def test_ping_like_sentences_stay_engine_requests(wired_engine, text: str) -> None:
    """Równość po normalizacji, nie prefiks: zdanie z 'ping' trafia do silnika."""
    audio, echoed = app_module.generate_audio(*make_args(text, 9))
    assert wired_engine.generate_calls == 1
    assert wired_engine.last_generate_body is not None
    assert wired_engine.last_generate_body["text"] == text
    assert echoed == 9
    assert audio is not None


def test_ping_case_and_whitespace_normalized(wired_engine) -> None:
    """"  Ping  " (wielka litera + spacje) po normalizacji to ping z dysku."""
    audio, echoed = app_module.generate_audio(*make_args("  Ping  ", 5))
    assert echoed == 5
    assert audio is not None
    assert audio == str(SILENCE_PATH)
    assert wired_engine.generate_calls == 0
    assert_silence_wav(audio)


def test_ping_with_reference_goes_to_engine(wired_engine) -> None:
    """Ping ZE referencją (slot 3) = zwyczajne żądanie klonowania do silnika."""
    audio, _ = app_module.generate_audio(*make_args("ping", 7, speaker="ref.wav"))
    assert wired_engine.generate_calls == 1
    assert audio is not None


def test_generated_log_line_reports_seed_size_speed(wired_engine, caplog) -> None:
    """Loga zadaniowa: `Generated ... seed= ... B ... Speed: <x>x` (caplog)."""
    with caplog.at_level(logging.INFO, logger="skyrimzonos.app"):
        app_module.generate_audio(*make_args("hello", 7))
    assert re.search(
        r"Generated job_7_\d+\.wav seed=7 size=\d+ B total=\d+\.\d+ s Speed: \d+\.\d+x",
        caplog.text,
    ), f"brak linii Speed w logach:\n{caplog.text}"
