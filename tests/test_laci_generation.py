"""E4.U9.M1 — strażnik LACI: kontrakt fake-R14 i degradacje przepływu.

Dwie warstwy dowodowe:
1. SUROWY kontrakt fałszywego silnika (fake jest ostrzejszy niż wrapper,
   lekcja E3.U1): para ``laci`` + CFG≠1 i ``laci`` dla języka bez głowy
   dostają dosłowne 400-plannerowe (fixture ``request_errors.json``
   szczegółowe detale, cytowane w docs/dok-laci-raport.md §1).
2. Pełny ``generate_audio`` na fałszywym silniku: domyślne ciało żądania
   ma ``laci: true`` BEZ ``speaker_cfg_scale`` (mimo 1.5 w configie) i
   jawny ``max_tokens``; przy pustych ``laci_languages`` ciało jest bez
   ``laci`` plus ostrzeżenie w logu (degradacja jak z dekoderem z E4.U6).
"""
from __future__ import annotations

import logging

import httpx
import pytest
from fake_engine import LACI_CFG_ERROR_DETAIL, LACI_NOT_ENABLED_DETAIL, FakeEngine
from test_generate_flow import make_args

from skyrimzonos import app as app_module
from skyrimzonos.app import (
    laci_enabled_for,
    laci_language_ids,
    reset_laci_languages,
    resolve_laci_languages,
)
from skyrimzonos.config import Config
from skyrimzonos.engine import request_frame_budget


@pytest.fixture(autouse=True)
def _clean_laci_state():
    """Zero stanu LACI przed i po każdym teście (brak przecieków między modułami)."""
    reset_laci_languages()
    app_module.set_engine_client(None)
    yield
    reset_laci_languages()
    app_module.set_engine_client(None)


def _raw_generate(port: int, body: dict) -> httpx.Response:
    """Nagie POST /v2/generate z pominięciem klienta — tu testujemy surowość fake'a."""
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5.0) as client, \
            client.stream("POST", "/v2/generate", json=body) as response:
        response.read()
        return response


def _base_body(language: str = "pl") -> dict:
    return {
        "text": "test",
        "language": language,
        "text_normalization": True,
        "speaker_mode": "embedding",
        "speaker_embedding_id": "default_test",
        "stream": True,
        "format": "pcm",
        "seed": 1,
    }


# ---- (1) surowy kontrakt R14 fałszywego silnika ------------------------------


def test_fake_advertises_laci_languages_in_capabilities():
    fake = FakeEngine(laci_languages=["pl", "en_us"])
    fake.start()
    try:
        caps = httpx.get(f"http://127.0.0.1:{fake.port}/v2/capabilities", timeout=5.0).json()
        assert caps["laci_languages"] == ["pl", "en_us"]
    finally:
        fake.stop()


def test_fake_400_on_laci_paired_with_speaker_cfg_scale():
    # Planner R14 (plan.py check_laci): para laci+CFG≠1 = 400 z dosłownym
    # detailem — wrapper NIGDY nie ma prawa takiego żądania wysłać, ale fake
    # musi je odrzucić, gdyby regresja kiedykolwiek je przepuściła.
    fake = FakeEngine(laci_languages=["pl"])
    fake.start()
    try:
        body = {**_base_body(), "laci": True, "speaker_cfg_scale": 1.5}
        response = _raw_generate(fake.port, body)
        assert response.status_code == 400
        assert response.json()["detail"] == LACI_CFG_ERROR_DETAIL
    finally:
        fake.stop()


def test_fake_400_on_laci_for_language_without_head():
    # Serwer bez głowy dla języka (tu: lista tylko z "pl") odrzuca 'laci'
    # dla "en_us" dosłownym komunikatem z raportu §2 (--laci-heads LANG=PATH).
    fake = FakeEngine(laci_languages=["pl"])
    fake.start()
    try:
        body = {**_base_body("en_us"), "laci": True}
        response = _raw_generate(fake.port, body)
        assert response.status_code == 400
        assert response.json()["detail"] == LACI_NOT_ENABLED_DETAIL
    finally:
        fake.stop()


def test_fake_200_on_laci_with_head_and_no_cfg():
    # Para dozwolona (głowa jest, CFG niewysłane = serwerowy default 1) musi
    # przechodzić — bez tego testy degradacji nie odróżniają 400 od sukcesu.
    fake = FakeEngine(laci_languages=["pl"])
    fake.start()
    try:
        response = _raw_generate(fake.port, {**_base_body(), "laci": True})
        assert response.status_code == 200
    finally:
        fake.stop()


# ---- (2) stan z capabilities + przepływ przez generate_audio ----------------


@pytest.fixture
def wired_laci_engine(request, monkeypatch):
    """FakeEngine z parametryzowanymi głowami, podpięty jak w test_generate_flow."""
    languages = request.param
    engine = FakeEngine(laci_languages=languages)
    engine.start()
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)
    app_module.set_engine_client(None)
    monkeypatch.setenv("SZ_ENGINE__URL", f"http://127.0.0.1:{engine.port}")
    # Izolacja od lokalnego gitignorrowanego config.yaml (lekcja t_30e9bc25):
    # konflikt laci+CFG1.5 wymuszamy jawnie, a nie dziedziczymy go z pilota.
    monkeypatch.setenv("SZ_STABILITY__LACI", "true")
    monkeypatch.setenv("SZ_SPEED__SPEAKER_CFG_SCALE", "1.5")
    try:
        yield engine
    finally:
        app_module.set_engine_client(None)
        engine.stop()


def _resolved_client(engine: FakeEngine) -> None:
    """main()-owa kolejność: po healcie wrapper czyta capabilities i zapamiętuje."""
    resolve_laci_languages(app_module.engine_client())


@pytest.mark.parametrize("wired_laci_engine", [["en_us"]], indirect=True)
def test_default_body_sends_laci_without_cfg_with_budget(wired_laci_engine, caplog):
    """Kryterium karty: domyślne ciało ma laci:true BEZ speaker_cfg_scale mimo
    1.5 w configie (R14) oraz jawny max_tokens z formuły klampującej."""
    _resolved_client(wired_laci_engine)
    text = "hello world"
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.app"):
        audio, _echoed = app_module.generate_audio(*make_args(text, 7, language="en-us"))
    assert audio is not None, app_module._last_error
    body = wired_laci_engine.last_generate_body
    assert body["laci"] is True
    assert "speaker_cfg_scale" not in body  # mimo SZ_SPEED__SPEAKER_CFG_SCALE=1.5
    assert body["max_tokens"] == request_frame_budget(text)
    assert "brak glow LACI" not in caplog.text  # głowa jest — zero degradacji


@pytest.mark.parametrize("wired_laci_engine", [[]], indirect=True)
def test_empty_laci_languages_body_without_laci_and_warns(wired_laci_engine, caplog):
    """Kryterium karty: puste laci_languages → ciało bez 'laci' + WARN; start
    ani generacja nie padają (degradacja jak z dekoderem z E4.U6)."""
    _resolved_client(wired_laci_engine)
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.app"):
        audio, _echoed = app_module.generate_audio(*make_args("test", 7, language="en-us"))
    assert audio is not None, app_module._last_error
    body = wired_laci_engine.last_generate_body
    assert "laci" not in body
    # CFG jechałoby najwyżej jako zbite 1.0 (strażnik w loaderze) — nigdy 1.5;
    # 1.0 == serwerowy default, więc pary laci+CFG≠1 na drucie nie ma nigdy.
    assert body.get("speaker_cfg_scale", 1.0) == 1.0
    warnings = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("brak glow LACI" in message for message in warnings)


@pytest.mark.parametrize("wired_laci_engine", [["pl"]], indirect=True)
def test_language_outside_heads_degrades_per_request(wired_laci_engine, caplog):
    """Głowa tylko dla 'pl', ruch leci 'en-us' → żądanie bez 'laci' + WARN
    (byłoby żywe 400 „LACI is not enabled on this server…", więc degradujemy
    zanim cokolwiek pojedzie — jak z dekoderem z E4.U6)."""
    _resolved_client(wired_laci_engine)
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.app"):
        audio, _echoed = app_module.generate_audio(*make_args("test", 7, language="en-us"))
    assert audio is not None, app_module._last_error
    assert "laci" not in wired_laci_engine.last_generate_body
    assert any("brak glow LACI" in rec.getMessage() for rec in caplog.records)


# ---- (3) czysta logika stanu (bez transportu) --------------------------------


def test_laci_language_ids_tolerant_shape():
    assert laci_language_ids({"laci_languages": ["pl", "", 7, "en_us"]}) == frozenset({"pl", "en_us"})
    assert laci_language_ids({}) == frozenset()
    assert laci_language_ids({"laci_languages": "pl"}) == frozenset()


def test_resolve_laci_languages_survives_dead_engine(caplog):
    """Capabilities nieosiągalne → pusty zbiór + ostrzeżenie, BRAK wyjątku
    (start nie może paść na degradacji, reguła karty i wzorzec E4.U6)."""
    from skyrimzonos.engine import EngineError

    class DeadClient:
        def capabilities(self) -> dict:
            raise EngineError("transport closed", status_code=None)

    with caplog.at_level(logging.WARNING, logger="skyrimzonos.app"):
        assert resolve_laci_languages(DeadClient()) == frozenset()  # type: ignore[arg-type]
    assert any("capabilities" in rec.getMessage().lower() for rec in caplog.records)


def test_laci_for_language_unresolved_state_is_false():
    # Stan nierozwiązany (sentinel, przed main()) = nigdy nie zgadujemy.
    assert laci_enabled_for(Config(), "pl") is False
