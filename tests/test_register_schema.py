"""E4.U3 — regression for the register_embedding 422 against the live SkyrimNet.

The live ggml server rejected every real registration from the mod because
``EngineClient.register_embedding`` sent a foreign ``name`` key: the schema
``SpeakerCreateRequest`` has additionalProperties=false and no such
property (engine/servers/ggml/src/server/speakers.cpp handle_create +
engine/servers/api/openapi.json). The mirror-accurate fake used to accept
anything, so the suite stayed green. Now ``POST /v2/speakers`` on the fake
is closed-schema too (ALLOWED_REGISTER_SPEAKER_KEYS, E4.U3) — the same
root-cause fix we applied to /v2/generate after E3.U1.

Coverage:
1. the production payload is accepted end-to-end by the closed fake
   (fails on the old ``name`` payload: 422);
2. a foreign ``name`` key gets the server-shaped 422 false-schema;
3. the inline-audio fallback keys (speaker_audio_base64/_name) register OK.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import httpx
import pytest
from fake_engine import ALLOWED_REGISTER_SPEAKER_KEYS, FakeEngine

from skyrimzonos.engine import SHA12_LENGTH, EngineClient

NPY_BYTES = b"\x93NUMPY\x01\x00" + b"e4-u3" + bytes(range(48))


@pytest.fixture
def fake():
    eng = FakeEngine()
    eng.start()
    try:
        yield eng
    finally:
        eng.stop()


def sha12_name(data: bytes) -> str:
    return f"sz-{hashlib.sha256(data).hexdigest()[:SHA12_LENGTH]}"


# ---- 1: production payload survives the closed schema ------------------------


def test_register_embedding_accepted_by_closed_fake(fake: FakeEngine) -> None:
    """Regression (a): on the OLD payload (``name``) this dies with 422.

    The id comes back from the SERVER (fake-spk-N mirrors live spk_<hex12>),
    never from the client-sent name.
    """
    client = EngineClient(f"http://127.0.0.1:{fake.port}")
    try:
        speaker_id = client.register_embedding(NPY_BYTES)
    finally:
        client.close()

    assert speaker_id == "fake-spk-1"
    assert fake.last_register_body == {
        "speaker_embedding_base64": base64.b64encode(NPY_BYTES).decode("ascii"),
        "speaker_embedding_name": sha12_name(NPY_BYTES),
    }
    assert set(fake.last_register_body) <= ALLOWED_REGISTER_SPEAKER_KEYS


# ---- 2: a foreign key gets the live-shaped 422 -------------------------------


def test_foreign_name_key_rejected_422_like_the_live_server(
    fake: FakeEngine,
) -> None:
    """The fake now refuses the very key that cost us 4x 422 in the field."""
    payload = {
        "speaker_embedding_base64": base64.b64encode(NPY_BYTES).decode("ascii"),
        "name": sha12_name(NPY_BYTES),
    }
    response = httpx.post(f"http://127.0.0.1:{fake.port}/v2/speakers", json=payload)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail[0]["loc"] == ["body", "name"]
    assert detail[0]["msg"] == (
        "validation failed for additional property 'name': "
        "instance invalid as per false-schema"
    )
    assert fake.register_request_count == 1  # request seen but not minted
    assert fake.register_bodies == [payload]


# ---- 3: inline-audio fallback keys are valid for registration too ------------


def test_audio_fallback_keys_register_ok(fake: FakeEngine) -> None:
    """handle_create's audio branch: speaker_audio_base64 + speaker_audio_name."""
    payload = {
        "speaker_audio_base64": base64.b64encode(b"RIFF-fake-clip").decode("ascii"),
        "speaker_audio_name": "clip.wav",
    }
    response = httpx.post(f"http://127.0.0.1:{fake.port}/v2/speakers", json=payload)

    assert response.status_code == 200
    assert response.json()["id"] == "fake-spk-1"
    assert set(payload) <= ALLOWED_REGISTER_SPEAKER_KEYS


def test_allowed_register_keys_match_openapi_when_engine_present() -> None:
    """Contract guard: the fake's frozenset equals the real SpeakerCreateRequest.

    ``engine/`` is gitignored (built checkout), so elsewhere this self-skips;
    on the operator's machine it pins the fake to the wire contract itself.
    """
    spec_path = (
        Path(__file__).resolve().parents[1]
        / "engine"
        / "servers"
        / "api"
        / "openapi.json"
    )
    if not spec_path.exists():
        pytest.skip("engine/servers/api/openapi.json not checked out")
    schema = json.loads(spec_path.read_text(encoding="utf-8"))["components"]["schemas"][
        "SpeakerCreateRequest"
    ]
    assert schema["additionalProperties"] is False
    assert set(ALLOWED_REGISTER_SPEAKER_KEYS) == set(schema["properties"])
