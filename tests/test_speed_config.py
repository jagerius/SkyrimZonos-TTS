"""E3.T1.M1 — speed config → queue cap + warm-up before launch (FakeEngine).

Coverage per task card: (1) warm-up speaks EXACTLY ONE sentence through the
engine (one ``POST /v2/generate``, embedding mode, config decoder);
(2) ``SZ_SKIP_WARMUP=1`` → zero engine traffic; (3) the queue cap from
``speed.parallel_requests`` propagates into Gradio 5.38.2's
``blocks._queue.default_concurrency_limit`` for 1 and 2 without raising —
and the queue itself survives (SSE contract: serial order ≠ no queue);
(4) a warm-up failure (fake 500s) escapes ``main()`` as :class:`EngineError`
with ``launch`` never reached (refused start, exit 1 — not a quiet continue);
(5) enum validation: ``speed.zac_device = "silly"`` (and ``parallel_requests``
outside {1, 2}) is a config ``ValueError`` naming the key.

The card's ``speed.timeout_s`` knob does not exist in the schema (DESIGN §8:
``timeout_s`` lives in ``engine``); the engine client already honours it via
``app.engine_client`` — the warm-up's own 60 s budget is pinned behaviourally
by :data:`skyrimzonos.app.WARMUP_TIMEOUT_S` rather than re-asserted here.
"""
from __future__ import annotations

import base64
import io
import logging
import shutil
import wave
from typing import cast

import gradio as gr
import pytest

from fake_engine import FakeEngine
from skyrimzonos import app as app_module
from skyrimzonos import logging_setup
from skyrimzonos.app import WARMUP_TIMEOUT_S
from skyrimzonos.config import PROJEKT_DIR, Config
from skyrimzonos.engine import EngineError

#: The ffmpeg sine reference only exists where ffmpeg is installed.
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg niedostępny")


@pytest.fixture()
def fake_engine():
    """A live FakeEngine on an ephemeral port, stopped after the test."""
    engine = FakeEngine()
    engine.start()
    try:
        yield engine
    finally:
        engine.stop()


def _cfg_for(engine: FakeEngine) -> Config:
    """Bare :class:`Config` pointed at ``engine`` (no YAML, no env)."""
    cfg = Config()
    cfg.engine.url = f"http://127.0.0.1:{engine.port}"
    return cfg


# ---- (1) + (2) warm-up: one sentence, or none with the skip flag -----------


def test_warmup_speaks_exactly_one_sentence(monkeypatch, fake_engine) -> None:
    """Warm-up = JEDNO zdanie przez silnik, w trybie embedding (karta E3)."""
    monkeypatch.delenv("SZ_SKIP_WARMUP", raising=False)
    cfg = _cfg_for(fake_engine)

    app_module.run_warmup(cast(gr.Blocks, None), cfg)  # blocks unused by contract

    assert fake_engine.generate_request_count == 1, "warm-up to dokladnie jedno zdanie"
    body = fake_engine.last_generate_body
    assert body is not None
    assert body["speaker_embedding_id"] == "default_test", "glos = pierwszy glos silnika"
    assert body["speaker_mode"] == "embedding"
    assert body["decoder"] == cfg.engine.decoder, "warm-up jedzie dekoderek z configu"
    assert body["language"] == cfg.engine.language_fallback
    assert isinstance(body["text"], str) and body["text"]


def test_warmup_skipped_when_env_flag_set(monkeypatch, fake_engine) -> None:
    """``SZ_SKIP_WARMUP=1`` → zero żądań do silnika (testy i dev)."""
    monkeypatch.setenv("SZ_SKIP_WARMUP", "1")

    app_module.run_warmup(cast(gr.Blocks, None), _cfg_for(fake_engine))

    assert fake_engine.generate_request_count == 0
    assert fake_engine.last_generate_body is None


# ---- (3) queue cap from speed.parallel_requests -----------------------------


@pytest.mark.parametrize("parallel,device", [(1, "gpu"), (2, "cpu")])
def test_queue_carries_parallel_limit_and_stays_enabled(parallel: int, device: str) -> None:
    """Limit z configu ląduje w kolejce; kolejka ZOSTAJE (kontrakt SSE!).

    Gradio 5.38.2 marker (potwierdzone w blocks.py:2473): ``.queue(...)``
    przypisuje ``_queue`` i zwraca self; ``enable_queue`` NIE rozróżnia czy
    ``.queue()`` w ogóle wywołano, więc asercja idzie po ``_queue``.
    """
    cfg = Config()
    cfg.speed.parallel_requests = parallel
    cfg.speed.zac_device = device

    blocks = app_module.build_app(cfg)

    queue = getattr(blocks, "_queue", None)
    assert queue is not None, "kolejnosc serialowa to NIE to samo co brak .queue()"
    assert queue.default_concurrency_limit == parallel


# ---- (4) warm-up failure refuses the start ----------------------------------


def test_warmup_failure_makes_main_refuse_launch(monkeypatch) -> None:
    """Fake 500×2 → ``main()`` rzuca EngineError NIGDY nie wołając launch().

    Karta: „BŁĄD warm-upu = odmowa startu (exit 1) — port ma czekać”. Test
    dowodzi tego bez prawdziwego portu: ``build_app`` jest podmieniony na
    szpiega, którego ``launch`` podniósłby AssertionError sam z siebie.
    """
    fake = FakeEngine(fail_generate=True, fail_generate_status=500)
    fake.start()
    try:

        class _SpyBlocks:
            def __init__(self) -> None:
                self.launch_calls = 0

            def launch(self, **kwargs) -> None:
                self.launch_calls += 1
                raise AssertionError("launch po awarii warm-upu jest niedozwolony")

        spy = _SpyBlocks()
        stub_logger = logging.getLogger("sz-test-stub-main")
        stub_logger.propagate = False
        stub_logger.addHandler(logging.NullHandler())

        monkeypatch.delenv("SZ_SKIP_WARMUP", raising=False)
        monkeypatch.setenv("SZ_ENGINE__URL", f"http://127.0.0.1:{fake.port}")
        monkeypatch.setenv("SZ_SERVER__PORT", "7998")  # port nigdy nie będzie bindowany
        monkeypatch.setattr(app_module, "build_app", lambda: spy)
        monkeypatch.setattr(logging_setup, "configure_logging", lambda cfg: stub_logger)

        with pytest.raises(EngineError):
            app_module.main()

        assert spy.launch_calls == 0, "awaria warm-upu nie moze cicho kontynuowac do launch"
        assert fake.generate_request_count >= 1, "warm-up musial uderzyc w silnik, skoro nie bylo SKIP"
    finally:
        fake.stop()


# ---- (5) enum validation -----------------------------------------------------


def test_zac_device_silly_is_a_config_error() -> None:
    """``speed.zac_device: "silly"`` → ValueError z nazwą klucza (karta E3)."""
    cfg = Config()
    cfg.speed.zac_device = "silly"
    with pytest.raises(ValueError, match="zac_device"):
        app_module.build_app(cfg)


def test_parallel_requests_three_is_a_config_error() -> None:
    """Poza {1, 2} nie ma prawa dotknąć Gradio — błąd konfiguracyjny."""
    cfg = Config()
    cfg.speed.parallel_requests = 3
    with pytest.raises(ValueError, match="parallel_requests"):
        app_module.build_app(cfg)


def test_speaker_cfg_scale_above_three_is_a_config_error() -> None:
    """E4.U6.M1: poza 0..3 nie ma prawa ruszyc silnika (wzorzec enumow E3)."""
    cfg = Config()
    cfg.speed.speaker_cfg_scale = 3.5
    with pytest.raises(ValueError, match="speaker_cfg_scale"):
        app_module.build_app(cfg)


def test_speaker_cfg_scale_below_one_is_valid_means_disabled() -> None:
    """< 1.0 jest POPRAWNE = „wyłączone" (karta E4.U6); pola i tak nie wysyłamy."""
    cfg = Config()
    cfg.speed.speaker_cfg_scale = 0.5
    app_module.validate_speed_config(cfg)  # nie podnosi


# ---- bonus: no-voice engine → ffmpeg sine reference, inline base64 ----------


@needs_ffmpeg
def test_warmup_without_voices_sends_inline_base64_reference(monkeypatch) -> None:
    """Silnik bez głosu: ``assets/warmup_ref.wav`` (przepis z karty) + inline.

    Cel to rozgrzanie dekodera, nie barwa — dlatego syntetyczny sinus 220 Hz
    w 16 kHz, a nie prawdziwa próbka głosu.
    """
    fake = FakeEngine(speakers=[])
    fake.start()
    try:
        monkeypatch.delenv("SZ_SKIP_WARMUP", raising=False)

        app_module.run_warmup(cast(gr.Blocks, None), _cfg_for(fake))

        body = fake.last_generate_body
        assert body is not None, "generate musi dojsc do silnika mimo braku glosow"
        assert set(body) >= {"speaker_audio_base64"}, "bez glosu — tylko awaryjny inline"
        assert "speaker_embedding_id" not in body
        wav_bytes = base64.b64decode(body["speaker_audio_base64"])
        with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
            assert reader.getframerate() == 16000, "przepis karty: -ar 16000"
            assert reader.getnframes() > 0
        assert (PROJEKT_DIR / "assets" / "warmup_ref.wav").is_file()
    finally:
        fake.stop()


def test_warmup_budget_constant_matches_card() -> None:
    """Budget probe'a to 60 s (karta) — nie dziedziczony ``engine.timeout_s``."""
    assert WARMUP_TIMEOUT_S == 60.0
