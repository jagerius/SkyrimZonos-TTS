"""E4.U6.M1 — degradacja dekodera o ``GET /v2/capabilities`` (fazy 3).

Reguły karty: deklarowany ``full_mr`` dostępny → zostaje; brak, ale jest
``keep2_plain`` → WARNING + degradacja; brak obu → żądania BEZ pola ``decoder``
(default serwera); capabilities nieosiągalne → zostaje deklarowany (start
NIGDY nie pada). ``app.resolve_effective_decoder`` rozwiązuje raz przy
starcie, ``effective_decoder``/``effective_decoder_label`` konsumują wynik
(żądania i status.json). ``FakeEngine(decoders=...)`` podstawuje listę
dekoderów serwera; stan modułu sprząta autouse-fixture.
"""
from __future__ import annotations

import logging

import pytest
from fake_engine import FakeEngine

from skyrimzonos.app import (
    SERVER_DEFAULT_DECODER_LABEL,
    effective_decoder,
    effective_decoder_label,
    reset_effective_decoder,
    resolve_effective_decoder,
)
from skyrimzonos.config import Config
from skyrimzonos.engine import EngineClient


@pytest.fixture(autouse=True)
def _clean_decoder_state():
    """Kazdy test startuje z nierozwiazanym dekoderem (stan procesu-wide)."""
    reset_effective_decoder()
    yield
    reset_effective_decoder()


def make_client(fake: FakeEngine) -> EngineClient:
    return EngineClient(f"http://127.0.0.1:{fake.port}", timeout_s=5.0)


def test_declared_decoder_available_keeps_full_mr() -> None:
    fake = FakeEngine()  # domyslnie: keep2_plain + full_mr
    fake.start()
    try:
        cfg = Config()
        cfg.engine.decoder = "full_mr"
        assert resolve_effective_decoder(make_client(fake), cfg) == "full_mr"
        assert effective_decoder(cfg) == "full_mr"
        assert effective_decoder_label(cfg) == "full_mr"
    finally:
        fake.stop()


def test_missing_full_mr_degrades_to_keep2_plain(caplog) -> None:
    fake = FakeEngine(decoders=[{"id": "keep2_plain"}])  # gguf/zac.gguf nieisciagniety
    fake.start()
    try:
        cfg = Config()
        cfg.engine.decoder = "full_mr"
        with caplog.at_level(logging.WARNING, logger="skyrimzonos.app"):
            assert resolve_effective_decoder(make_client(fake), cfg) == "keep2_plain"
        assert "keep2_plain" in caplog.text, "musi byc ostrzezenie o degradacji"
        assert effective_decoder(cfg) == "keep2_plain"
        assert effective_decoder_label(cfg) == "keep2_plain"
    finally:
        fake.stop()


def test_no_known_decoder_sends_no_decoder_field() -> None:
    fake = FakeEngine(decoders=[])  # nie ma ani full_mr ani keep2_plain
    fake.start()
    try:
        cfg = Config()
        cfg.engine.decoder = "full_mr"
        assert resolve_effective_decoder(make_client(fake), cfg) is None
        assert effective_decoder(cfg) is None
        # status.json dostaje etykiete bez domyslnego id serwera = generyczna
        assert effective_decoder_label(cfg) == SERVER_DEFAULT_DECODER_LABEL
        client = make_client(fake)
        client.generate(
            "Test", "pl", {"speaker_audio_base64": "AAAA"}, seed=1,
            decoder=effective_decoder(cfg),
        )
        body = fake.last_generate_body
        assert body is not None, "fake nie zobaczyl ani jednego /v2/generate"
        assert "decoder" not in body
    finally:
        fake.stop()


def test_degraded_requests_actually_carry_keep2_plain() -> None:
    """Po degradacji CIAZO zapytan mowi keep2_plain (sciezka przez silnik)."""
    fake = FakeEngine(decoders=[{"id": "keep2_plain"}])
    fake.start()
    try:
        cfg = Config()
        cfg.engine.decoder = "full_mr"
        resolve_effective_decoder(make_client(fake), cfg)
        client = make_client(fake)
        client.generate(
            "Test", "pl", {"speaker_audio_base64": "AAAA"}, seed=1,
            decoder=effective_decoder(cfg),
            speaker_cfg_scale=cfg.speed.speaker_cfg_scale,
        )
        body = fake.last_generate_body
        assert body is not None, "fake nie zobaczyl ani jednego /v2/generate"
        assert body["decoder"] == "keep2_plain"
        assert body["speaker_cfg_scale"] == 1.5
    finally:
        fake.stop()


def test_unreachable_capabilities_keeps_declared_decoder(caplog) -> None:
    """Port bez serwera → WARNING i ZACHOWANIE deklarowanego (start nie pada)."""
    cfg = Config()
    cfg.engine.decoder = "full_mr"
    dead = EngineClient("http://127.0.0.1:1", timeout_s=1.0)
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.app"):
        assert resolve_effective_decoder(dead, cfg) == "full_mr"
    assert "capabilities" in caplog.text.lower() or "dekoder" in caplog.text
    assert effective_decoder(cfg) == "full_mr"
