"""Testy klienta EngineClient (E1.T4.M2) na httpx.MockTransport.

Licznik wywołań siedzi w domknięciu handlera — to on dowodzi liczby prób
(retry 1× przy 5xx/TransportError, zero ponowień przy 4xx). Opóźnienie w
handlerze ścieżki szczęśliwej zapewnia mierzalne TTFB > 0 ms.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time

import httpx
import pytest

from skyrimzonos.engine import (
    FRAME_BUDGET_MAX_FRAMES,
    FRAME_BUDGET_MIN_FRAMES,
    EngineClient,
    EngineError,
    request_frame_budget,
)

BASE_URL = "http://engine.test"
SESSION_ID = "sess-test-0001"

#: Ile sekund „milczy" serwer przed odpowiedzią, żeby TTFB było dodatnie.
FAKE_ENGINE_LATENCY_S = 0.02


def make_client(handler) -> EngineClient:
    """Silnik na MockTransporcie z tym samym session_id we wszystkich testach."""
    return EngineClient(BASE_URL, timeout_s=5.0, session_id=SESSION_ID,
                        transport=httpx.MockTransport(handler))


def speaker_payload() -> dict:
    """Minimalna poprawna mapa speakera (awaryjny inline, żywy kontrakt E0)."""
    return {"speaker_audio_base64": "AAAA"}


# ---- (1) ścieżka szczęśliwa: pcm + TTFB ------------------------------------

def test_generate_happy_path_returns_pcm_headers_and_logs_ttfb(caplog):
    expected_pcm = b"\x00\x01\x02\x03" * 70000  # >64 kB: dwa chunki iter_bytes

    def handler(request: httpx.Request) -> httpx.Response:
        time.sleep(FAKE_ENGINE_LATENCY_S)
        return httpx.Response(
            200,
            content=expected_pcm,
            headers={"X-Audio-Sample-Rate": "44100"},
        )

    client = make_client(handler)
    with caplog.at_level(logging.INFO, logger="skyrimzonos.engine"):
        pcm, headers = client.generate(
            "Cześć", "pl", speaker_payload(), seed=7
        )

    assert pcm == expected_pcm
    assert headers["x-audio-sample-rate"] == "44100"
    match = re.search(r"ttfb_ms=([\d.]+)", caplog.text)
    assert match is not None, "brak linii ttfb_ms= w logach INFO"
    assert float(match.group(1)) > 0.0


def test_generate_sends_contract_payload():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, content=b"\x00" * 8)

    client = make_client(handler)
    client.generate("Hello", "en_us", {"speaker_embedding_id": "spk-9"}, seed=42)

    assert seen["payload"] == {
        "text": "Hello",
        "language": "en_us",
        "text_normalization": True,
        "speaker_mode": "embedding",
        "decoder": "keep2_plain",
        "stream": True,
        "format": "pcm",
        "seed": 42,
        "speaker_embedding_id": "spk-9",
    }


# ---- (2, 3) retry: 5xx -------------------------------------------------------

def test_generate_retries_once_on_500_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"detail": "boom"})
        return httpx.Response(200, content=b"\x01\x02\x03\x04")

    client = make_client(handler)
    pcm, _ = client.generate("x", "pl", speaker_payload(), seed=1)

    assert pcm == b"\x01\x02\x03\x04"
    assert calls["n"] == 2  # dokładnie 1 ponowienie


def test_generate_500_twice_raises_engine_error_after_retry():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={"detail": "vram exploded"})

    client = make_client(handler)
    with pytest.raises(EngineError) as excinfo:
        client.generate("x", "pl", speaker_payload(), seed=1)

    assert calls["n"] == 2  # 1. żądanie + 1 ponowienie, potem basta
    assert excinfo.value.status_code == 500
    assert excinfo.value.detail == "vram exploded"


# ---- (4) 400 bez ponowienia, detail przekazany --------------------------------

def test_generate_400_raises_immediately_with_server_detail():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"detail": "unknown language"})

    client = make_client(handler)
    with pytest.raises(EngineError) as excinfo:
        client.generate("x", "xx", speaker_payload(), seed=1)

    assert calls["n"] == 1  # 4xx to błąd po naszej stronie — nie ponawiamy
    assert excinfo.value.detail == "unknown language"
    assert excinfo.value.status_code == 400


# ---- (5) nagłówek X-TTS-Session-ID ---------------------------------------------

def test_session_header_on_speakers_and_generate_but_not_capabilities():
    seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        header = request.headers.get("X-TTS-Session-ID")
        if path == "/v2/speakers" and request.method == "GET":
            seen["speakers_get"] = header
            return httpx.Response(200, json={"speakers": [{"id": "spk-a"}]})
        if path == "/v2/speakers":
            seen["speakers_post"] = header
            return httpx.Response(200, json={"id": "spk-b"})
        if path == "/v2/generate":
            seen["generate"] = header
            return httpx.Response(200, content=b"\x00" * 4)
        seen["capabilities"] = header
        return httpx.Response(200, json={"decoders": ["keep2_plain"]})

    client = make_client(handler)
    assert client.default_speaker_id() == "spk-a"
    assert client.register_embedding(b"npy") == "spk-b"
    client.generate("x", "pl", speaker_payload(), seed=1)
    assert client.capabilities() == {"decoders": ["keep2_plain"]}

    assert seen == {
        "speakers_get": SESSION_ID,
        "speakers_post": SESSION_ID,
        "generate": SESSION_ID,
        "capabilities": None,  # DESIGN: nagłówek tylko na speakers i generate
    }


# ---- (6) register_embedding → id + ciało sha12/b64 (E4.U3: bez 'name') ------

def test_register_embedding_returns_id_and_sends_sha12_embedding_name():

    npy_bytes = b"\x93NUMPY\x01\x00" + bytes(range(64))
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"id": "voice-77"})

    client = make_client(handler)
    speaker_id = client.register_embedding(npy_bytes)

    assert speaker_id == "voice-77"
    sha12 = hashlib.sha256(npy_bytes).hexdigest()[:12]
    assert seen["payload"] == {
        "speaker_embedding_base64": base64.b64encode(npy_bytes).decode("ascii"),
        "speaker_embedding_name": f"sz-{sha12}",
    }


def test_register_embedding_sends_only_engine_allowed_keys():
    """Kontrakt E4.U3: żywy ``SpeakerCreateRequest`` ma dodatkowe wlasciwosci = false.

    Dowod z zrodla: engine/servers/api/openapi.json (komponent
    ``SpeakerCreateRequest``) — dozwolone wylacznie: label,
    speaker_audio_base64, speaker_audio_name, speaker_embedding_base64,
    speaker_embedding_name. Jakikolwiek inny klucz (np. dawny ``name``) = 422.
    """
    from fake_engine import ALLOWED_REGISTER_SPEAKER_KEYS

    npy_bytes = b"\x93NUMPY\x01\x00" + bytes(range(32))
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"id": "spk_deadbeef"})

    client = make_client(handler)
    client.register_embedding(npy_bytes)

    assert set(seen["payload"]) <= ALLOWED_REGISTER_SPEAKER_KEYS
    assert "name" not in seen["payload"]


# ---- dodatkowe kontrakty: pusta lista i nieosiągalny silnik ----------------------

def test_default_speaker_id_returns_none_for_empty_list():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"speakers": []})

    client = make_client(handler)
    assert client.default_speaker_id() is None


def test_health_unreachable_retries_once_then_engine_error():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectError("connection refused", request=request)

    client = make_client(handler)
    with pytest.raises(EngineError):
        client.health()
    assert calls["n"] == 2  # TransportError też ma swoje jedno ponowienie


# ---- E3.U1: regreś payloada żywego serwera (closed schema, nie lustrzana) ----

def test_generate_against_fake_engine_survives_live_schema():
    """Pełny krąg przez PRAWDZIWY HTTP: płaski payload EngineClient przechodzi

    walidację FakeEngine (zamknięta schema E0) i dostaje 200 z pcm.
    historyczny bug (E3.U1): zagnieżdżony klucz ``speaker`` => żywy serwer
    odpowiadał 422 false-schema, a lustrzany fake przepuszczał oba kształty.
    """
    from fake_engine import FakeEngine

    fake = FakeEngine()
    fake.start()
    client = EngineClient(f"http://127.0.0.1:{fake.port}", timeout_s=5.0)
    try:
        pcm, _headers = client.generate(
            "Kolejka dziala, kochaniu.", "pl", {"speaker_embedding_id": "default_test"}, seed=777
        )
        assert pcm, "200 bez ciala — fake nie wystawił strumienia"
        body = fake.last_generate_body
        assert body is not None and "speaker" not in body
        assert body["speaker_embedding_id"] == "default_test"
    finally:
        client.close()
        fake.stop()


def test_fake_engine_rejects_foreign_key_like_live_server():
    """Fake musi oddać 422 false-schema na obcy klucz (np. zagnieżdżony speaker)."""
    import httpx
    from fake_engine import FakeEngine

    fake = FakeEngine()
    fake.start()
    try:
        nested = {
            "text": "hello",
            "language": "pl",
            "text_normalization": True,
            "speaker": {"speaker_embedding_id": "default_test"},
            "speaker_mode": "embedding",
            "decoder": "keep2_plain",
            "stream": True,
            "format": "pcm",
            "seed": 1,
        }
        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            httpx.post(
                f"http://127.0.0.1:{fake.port}/v2/generate",
                json=nested,
                timeout=5.0,
            ).raise_for_status()
        assert excinfo.value.response.status_code == 422
        detail = excinfo.value.response.json()["detail"][0]
        assert detail["loc"] == ["body", "speaker"]
        assert "false-schema" in detail["msg"]
        assert fake.generate_request_count == 1, "zgloszenie 422 nie ma generowac audio"
    finally:
        fake.stop()


# ---- E4.U6.M1: speaker_cfg_scale i decoder=None ----------------------------


def capture_handler(seen: dict):
    """Handler MockTransportu zapamiętujący dekodowane ciało żądania."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, content=b"\x00" * 8)

    return handler


def test_generate_sends_speaker_cfg_scale_as_number_when_at_least_one():
    seen: dict = {}
    client = make_client(capture_handler(seen))
    client.generate("Hello", "pl", speaker_payload(), seed=1, speaker_cfg_scale=1.5)
    assert seen["payload"]["speaker_cfg_scale"] == 1.5


def test_generate_sends_speaker_cfg_scale_on_one_boundary():
    # Granica: >= 1.0 wysylamy (HTTP default serwera 1.0 = wylaczone, wiec
    # 1.0 wysylamy jawne); ponizej tej granicy pola nie ma w ogole.
    seen: dict = {}
    client = make_client(capture_handler(seen))
    client.generate("Hello", "pl", speaker_payload(), seed=1, speaker_cfg_scale=1.0)
    assert seen["payload"]["speaker_cfg_scale"] == 1.0


@pytest.mark.parametrize("value", [None, 0.9, 0.0])
def test_generate_omits_speaker_cfg_scale_below_one_or_none(value):
    seen: dict = {}
    client = make_client(capture_handler(seen))
    client.generate("Hello", "pl", speaker_payload(), seed=1, speaker_cfg_scale=value)
    assert "speaker_cfg_scale" not in seen["payload"]


def test_generate_decoder_none_omits_decoder_field():
    # E4.U6 degradacja: brak zarowno full_mr jak i keep2_plain => pola
    # `decoder` w ogole nie wysylamy (serwer bierze swoj default).
    seen: dict = {}
    client = make_client(capture_handler(seen))
    client.generate("Hello", "pl", speaker_payload(), seed=1, decoder=None)
    assert "decoder" not in seen["payload"]
    assert seen["payload"]["text"] == "Hello"


def test_capabilities_lists_decoders_from_fake_engine():
    from fake_engine import FakeEngine

    fake = FakeEngine()
    fake.start()
    try:
        client = EngineClient(f"http://127.0.0.1:{fake.port}", timeout_s=5.0)
        caps = client.capabilities()
        assert {str(d["id"]) for d in caps["decoders"]} == {"keep2_plain", "full_mr"}
        assert "pl" in caps["text_norm_languages"]
    finally:
        fake.stop()


# ---- E4.U9.M1: laci, jawny max_tokens i chars= w logu -----------------------


def test_generate_sends_laci_and_drops_speaker_cfg_scale_even_if_above_one():
    # Karta E4.U9.M1 (regula nadpisujaca U6.M1): przy 'laci' NIGDY nie wysylamy
    # speaker_cfg_scale, nawet 1.5 z configa — planner R14 (plan.py check_laci)
    # odrzuca pare laci+CFG!=1 jako HTTP 400.
    seen: dict = {}
    client = make_client(capture_handler(seen))
    client.generate(
        "Hello", "pl", speaker_payload(), seed=1, speaker_cfg_scale=1.5, laci=True
    )
    assert seen["payload"]["laci"] is True
    assert "speaker_cfg_scale" not in seen["payload"]


def test_generate_omits_laci_and_max_tokens_by_default():
    # Bez flag i bez budzetu = stary ksztalt body: pola w ogole nie ida
    # (openapi: 'laci' domyslnie false, max_tokens domyslnie null = --max).
    seen: dict = {}
    client = make_client(capture_handler(seen))
    client.generate("Hello", "pl", speaker_payload(), seed=1)
    assert "laci" not in seen["payload"]
    assert "max_tokens" not in seen["payload"]


def test_generate_sends_explicit_max_tokens_frame_budget():
    seen: dict = {}
    client = make_client(capture_handler(seen))
    client.generate("Hello", "pl", speaker_payload(), seed=1, max_tokens=340)
    assert seen["payload"]["max_tokens"] == 340


def test_generate_logs_chars_of_the_utterance(caplog):
    # chars= to surowiec kalibracji budzetu (faza 4) i dowod karty:
    # "chars= w linijce generate".
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"\x00" * 8)

    client = make_client(handler)
    with caplog.at_level(logging.INFO, logger="skyrimzonos.engine"):
        client.generate("12345", "pl", speaker_payload(), seed=1)
    assert "chars=5" in caplog.text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", FRAME_BUDGET_MIN_FRAMES),  # klampa dolna
        ("x" * 10, FRAME_BUDGET_MIN_FRAMES),  # 25+90=115 ponizej 150
        ("x" * 100, 340),  # formula: 2,5*100 + 90
        ("x" * 1000, FRAME_BUDGET_MAX_FRAMES),  # klampa gorna = --max serwera
    ],
)
def test_request_frame_budget_clamps_short_medium_long(text, expected):
    # Faza 4: klamp(~2,5*znaki + 90, 150..2000); mediana 4,7 s ~ 70 ramek
    # (raport §4), progi z glow frames_per_token PL 2,2646/EN 3,4875 przy
    # bin_tokens=8 — 2,5 to hojny sufit z marginesem na ponowienia LACI.
    assert request_frame_budget(text) == expected
