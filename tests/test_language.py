"""E2.T3.M1 — normalizacja języka, cache allowed z capabilities i retry w app.

Mapa szczegółowa musi wyprzedzać cięcie po ``-``/``_`` (pułapka planu:
"en-GB" po cięciu dałoby "en"→en_us zamiast en_gb). Retry językowy w
``generate_audio`` testujemy przez ``httpx.MockTransport`` (klient z
``transport=``): licznik ciał POST /v2/generate w domknięciu handlera dowodzi
dokładnej liczby żądań — bez haków w FakeEngine.
"""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from skyrimzonos import app as app_module
from skyrimzonos import language as language_module
from skyrimzonos import slots
from skyrimzonos.engine import EngineClient, EngineError

ALLOWED = frozenset({"pl", "en_us", "en_gb"})
FALLBACK = "en_us"


@pytest.fixture(autouse=True)
def _fresh_allowed_cache():
    """Cache modułowy nie może przeciekać między testami (kontrakt reload())."""
    language_module.reload()
    yield
    language_module.reload()


# ---- (1) mapa + reguła ogólna + membership -----------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("pl-PL", "pl"),
        ("pl_pl", "pl"),
        ("pl", "pl"),
        ("EN-us", "en_us"),
        (" EN-us ", "en_us"),  # slot 2 bywa z spacjami
        ("en_us", "en_us"),
        ("en", "en_us"),
        ("en-GB", "en_gb"),  # mapa PRZED cięciem — po cięciu byłoby en_us
        ("en_gb", "en_gb"),
    ],
)
def test_map_przed_cieciem(raw: str, expected: str) -> None:
    assert language_module.normalize_language(raw, ALLOWED, FALLBACK) == expected


@pytest.mark.parametrize("raw", [None, "", "   ", "\t\n"])
def test_empty_slot_falls_back_without_warning(raw, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="skyrimzonos.language")
    assert language_module.normalize_language(raw, ALLOWED, FALLBACK) == FALLBACK
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_unknown_language_falls_back_with_warning(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="skyrimzonos.language")
    assert language_module.normalize_language("xx-XX", ALLOWED, FALLBACK) == FALLBACK
    warnings = [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and r.name == "skyrimzonos.language"
    ]
    assert len(warnings) == 1
    assert "xx-XX" in warnings[0].getMessage()


def test_known_but_outside_allowed_falls_back() -> None:
    # "pt-BR" -> ogólna reguła -> "pt" (poza allowed) -> fallback.
    assert language_module.normalize_language("pt-BR", ALLOWED, FALLBACK) == FALLBACK


def test_allowed_without_pl_sends_pl_to_fallback() -> None:
    assert (
        language_module.normalize_language("pl", frozenset({"en_us", "en_gb"}), FALLBACK)
        == FALLBACK
    )


def test_general_rule_first_segment_when_server_allows_it() -> None:
    allowed = frozenset({"de", "en_us"})
    assert language_module.normalize_language("de-AT", allowed, FALLBACK) == "de"


# ---- (2) allowed_languages: cache modułowy + reload() -------------------------


class _CapsClient:
    """Podstawiony klient silnika: liczy wywołania capabilities()."""

    def __init__(self, payload=None, error: Exception | None = None) -> None:
        self._payload = payload
        self._error = error
        self.calls = 0

    def capabilities(self) -> dict:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._payload


def test_allowed_cached_after_successful_fetch() -> None:
    client = _CapsClient({"text_norm_languages": ["PL ", "En-US"]})
    first = language_module.allowed_languages(client)
    second = language_module.allowed_languages(client)
    assert first == frozenset({"pl", "en-us"})
    assert second is first
    assert client.calls == 1  # cache modułowy: jedno pobranie


def test_reload_forces_refetch() -> None:
    client = _CapsClient({"text_norm_languages": ["pl"]})
    language_module.allowed_languages(client)
    language_module.reload()
    assert language_module.allowed_languages(client) == frozenset({"pl"})
    assert client.calls == 2


def test_dead_engine_uses_defaults_without_caching(caplog) -> None:
    client = _CapsClient(error=EngineError("capabilities: silnik nieosiagalny"))
    caplog.set_level(logging.WARNING, logger="skyrimzonos.language")
    assert language_module.allowed_languages(client) == language_module.DEFAULT_ALLOWED_LANGUAGES
    assert language_module.allowed_languages(client) == language_module.DEFAULT_ALLOWED_LANGUAGES
    assert client.calls == 2  # cache tylko przy udanym pobraniu
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 2


def test_missing_capabilities_field_uses_default_with_warning(caplog) -> None:
    client = _CapsClient({"decoders": ["keep2_plain"]})  # serwer bez text_norm_languages
    caplog.set_level(logging.WARNING, logger="skyrimzonos.language")
    assert language_module.allowed_languages(client) == language_module.DEFAULT_ALLOWED_LANGUAGES
    assert any(r.name == "skyrimzonos.language" for r in caplog.records)


# ---- (3) retry językowy w generate_audio (MockTransport) ----------------------

FAKE_PCM = b"\x00\x00\x00\x00" * 8  # osiem zerowych próbek float32


def make_args(text: str, seed: object, language: object) -> list:
    args: list[object] = [None] * slots.SLOT_COUNT
    args[0] = "zonos3"
    args[1] = text
    args[2] = language
    args[26] = seed
    return args


def make_handler(bodies: list[dict], fail_times: int, detail: str):
    """Serwer mock: capabilities + speakers OK; pierwsze ``fail_times`` generate → 400 ``detail``."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v2/capabilities":
            return httpx.Response(200, json={"text_norm_languages": sorted(ALLOWED)})
        if request.method == "GET" and request.url.path == "/v2/speakers":
            return httpx.Response(200, json={"speakers": [{"id": "default_test"}]})
        if request.method == "POST" and request.url.path == "/v2/generate":
            bodies.append(json.loads(request.content))
            if len(bodies) <= fail_times:
                return httpx.Response(400, json={"detail": detail})
            return httpx.Response(
                200, content=FAKE_PCM, headers={"X-Audio-Sample-Rate": "44100"}
            )
        return httpx.Response(404, json={"detail": f"fake: no route {request.url.path}"})

    return handler


@pytest.fixture
def mock_app(monkeypatch):
    """Singleton aplikacji na MockTransporcie; ``install(handler)`` wstrzykuje serwer."""
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)
    app_module.set_engine_client(None)
    monkeypatch.setenv("SZ_ENGINE__URL", "http://mock.skyrimzonos")
    app_module.engine_config()  # buduje _engine_cfg z env (konstrukcja bez gniazda)

    def install(handler) -> EngineClient:
        client = EngineClient(
            "http://mock.skyrimzonos",
            timeout_s=5.0,
            transport=httpx.MockTransport(handler),
        )
        app_module.set_engine_client(client)  # zamyka ciepłego poprzednika
        return client

    try:
        yield install
    finally:
        app_module.set_engine_client(None)


def test_language_rejection_retries_once_with_fallback(mock_app) -> None:
    """Pierwszy 400 z 'language' → JEDNO ponowienie z fallbackiem; łącznie 2 żądania."""
    bodies: list[dict] = []
    mock_app(make_handler(bodies, fail_times=1, detail="fake: unsupported language 'pl'"))
    audio, seed = app_module.generate_audio(*make_args("hello", 7, "pl"))
    assert seed == 7
    assert audio is not None, "ponowione zadanie musi zapisac WAV"
    assert len(bodies) == 2
    assert bodies[0]["language"] == "pl"
    assert bodies[1]["language"] == FALLBACK
    assert app_module._last_error is None


def test_two_language_rejections_stop_without_third_request(mock_app) -> None:
    """Dwa 400 'language' → błąd (None, seed) i ZERO trzeciego żądania."""
    bodies: list[dict] = []
    mock_app(make_handler(bodies, fail_times=99, detail="fake: bad language code"))
    audio, seed = app_module.generate_audio(*make_args("hello", 7, "en-us"))
    assert audio is None
    assert seed == 7
    assert len(bodies) == 2
    assert app_module._last_error is not None and "400" in app_module._last_error


def test_non_language_400_is_not_retried(mock_app) -> None:
    """400 bez 'language' w detail to nie nasza sprawa — zero ponowień językowych."""
    bodies: list[dict] = []
    mock_app(make_handler(bodies, fail_times=99, detail="fake: nope"))
    audio, _ = app_module.generate_audio(*make_args("hello", 7, "en-us"))
    assert audio is None
    assert len(bodies) == 1
