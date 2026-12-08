"""E1.T6.M2 — kontrakt SSE end-to-end: żywy launch Gradio + FakeEngine (bez GPU).

Every test drives the wrapper exactly like the SkyrimNet mod does — through
:attr:`live_tts.client` (``tests/sse_client.py``: POST ``/gradio_api/call/
generate_audio`` → SSE do ``event: complete`` → GET ``/gradio_api/file=...``)
— never by calling ``generate_audio`` in-process. The file download is the
first live proof that ``GRADIO_ALLOWED_PATHS`` (unquoted, E1.T3.M2) really
serves the produced WAVs; a broken allow-list would surface here as HTTP 404.

Coverage per task card: (1) full question → complete → WAV > 0 B czytalny
``wave``; (2) echo seed == 123; (3) ping ze stem ``silence_250ms`` bez
ruszymania silnika; (4) /health: 503 przed READY (TestClient bez launch) i
200 po starcie; (5) 500×2 z fake → retry wyczerpany → complete z
``audio=None``, zero wyjątków, wrapper żyje dalej; (6) pełne żądanie z
slotem 2 = ``pl-PL`` przechodzi przez kontrakt SSE i dociera do silnika jako
znormalizowane ``language == "pl"`` (plan-errata §E2, Uwaga 2).
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sse_client import SseError, default_slot_values, validate_wav
from skyrimzonos import app as app_module
from skyrimzonos.config import load_config

#: The seed the whole contract suite pins (task card: seed 123).
SEED = 123

#: Any ordinary sentence that is not the ping keyword.
QUESTION = "Dovahkiin, fahksteen! Volkiin hykeennim."


# ---- (1) full question: complete → downloaded WAV readable by `wave` -------


def test_full_question_complete_and_downloadable_wav(live_tts) -> None:
    """29 slot values through the mod contract; the downloaded WAV parses."""
    result = live_tts.client.generate(default_slot_values(text=QUESTION, seed=SEED))
    assert result.seed == SEED
    info = validate_wav(result.wav, "kwestia")  # > 0 B + stdlib wave
    assert info["bytes"] > 0
    assert info["channels"] == 1
    assert info["sample_width"] == 2
    assert info["seconds"] == pytest.approx(0.3, rel=0.01)
    # The download URL must be the unquoted /gradio_api/file= shape the mod uses.
    assert "/gradio_api/file=" in result.download_url


# ---- (2) seed echo ----------------------------------------------------------


def test_seed_is_echoed_back_over_sse(live_tts) -> None:
    """``event: complete`` carries the submitted seed back to the mod."""
    result = live_tts.client.generate(default_slot_values(text="second try", seed=SEED))
    assert result.seed == 123


# ---- (3) ping answered from disk, engine untouched --------------------------


def test_ping_streams_silence_asset_without_engine(live_tts) -> None:
    """text="ping", slot 3 None → FileData of the on-disk silence_250ms WAV."""
    fake = live_tts.fake
    requests_before = fake.generate_request_count
    result = live_tts.client.generate(default_slot_values(text="ping", seed=5))
    assert Path(str(result.filedata.get("path"))).stem == "silence_250ms"
    info = validate_wav(result.wav, "ping")
    assert info["seconds"] == pytest.approx(0.25, abs=0.01)
    assert fake.generate_request_count == requests_before, "ping nie wolno ocupac silnika"


# ---- (4) /health: 503 before READY (no launch) + 200 on the live app --------


def test_health_reports_503_before_ready(monkeypatch) -> None:
    """Un-launched app + READY=False: /health answers 503 ``status=loading``.

    Deliberately no fixture — a second ``build_app()`` driven through
    ``TestClient`` proves the pre-ready contract without binding a port.
    """
    monkeypatch.setattr(app_module, "READY", False)
    blocks = app_module.build_app()
    app_module.attach_health(blocks, load_config())
    response = TestClient(blocks.app).get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "loading"


def test_health_reports_200_after_ready(live_tts) -> None:
    """The launched session reports ok and points at the fake engine."""
    status, body = live_tts.client.health()
    assert status == 200
    assert body["status"] == "ok"
    assert body["engine"] == f"http://127.0.0.1:{live_tts.fake.port}"


# ---- (5) engine 500 x2: retry exhausted → complete with audio=None ----------


def test_engine_500_exhausts_retry_and_wrapper_survives(live_tts) -> None:
    """Fake 500×2 == EngineClient MAX_ATTEMPTS=2 → None audio, no crash.

    The mod-level contract: a dead engine must not raise over SSE — the
    job completes with ``audio=None`` (client-side: the documented
    "complete bez pliku" error) and /health carries the failure; the next
    healthy request must work again.
    """
    fake = live_tts.fake
    fake.fail_generate = True
    fake.fail_generate_status = 500
    fake.fail_generate_limit = 2  # exactly the two attempts EngineClient makes
    fake.generate_request_count = 0
    try:
        event_id = live_tts.client.submit(default_slot_values(text=QUESTION, seed=SEED))
        with pytest.raises(SseError, match="bez pliku"):
            live_tts.client.await_result(event_id)
        assert fake.generate_request_count == 2, "retry wyczerpany dokladnie 2x (MAX_ATTEMPTS)"
        status, body = live_tts.client.health()
        assert status == 200, "blad silnika nie uwal aplikacje"
        assert "500" in str(body["last_error"])
    finally:
        fake.fail_generate = False
        fake.fail_generate_limit = None
    recovery = live_tts.client.generate(default_slot_values(text="still alive", seed=42))
    assert recovery.seed == 42
    validate_wav(recovery.wav, "recovery")


# ---- (6) language slot: pl-PL through the SSE contract → engine sees "pl" ---


def test_pl_pl_language_slot_reaches_engine_normalized(live_tts) -> None:
    """Slot 2 = ``pl-PL`` przez pelny kontrakt SSE (plan-errata §E2, Uwaga 2).

    Pelne 29-arg. zycie moda: POST call → complete → pobranie pliku. Cialo
    ``POST /v2/generate`` musi niesc znormalizowane ``language == "pl"``
    (normalizacja E2.T3.M1), a nie surowe ``pl-PL``.
    """
    fake = live_tts.fake
    result = live_tts.client.generate(
        default_slot_values(text=QUESTION, language="pl-PL", seed=SEED)
    )
    body = fake.last_generate_body
    assert body is not None, "POST /v2/generate w ogole nie dotarl do silnika"
    assert body["language"] == "pl", "slot jezyka musi dojsc do silnika znormalizowany"
    assert result.seed == SEED, "echo seeda musi przetrwac przebieg z jezykiem"
    info = validate_wav(result.wav, "kwestia po polsku")
    assert info["bytes"] > 0
    assert "/gradio_api/file=" in result.download_url
