"""E4.U4 — uint32 seed normalization before the engine sees it.

Live failure (logs/skyrimzonos.log 2026-11-16): SkyrimNet sends seeds above
2**32-1 and the ZONOS3 ggml server answers 422
``{'loc': ['body','seed'], 'msg': 'instance exceeds maximum of 4294967295',
'type': 'value_error'}``. Contract (verified at the source):
``GenerationOptions.seed`` in engine/servers/api/openapi.json:1231 is
``type: ["integer","null"], minimum: 0, maximum: 4294967295`` — a closed
uint32 interval, integers only (a JSON float is an ``unexpected instance
type`` per vendor json-validator.cpp:526; ranges speak
``instance exceeds maximum of`` / ``instance is below minimum of`` at
:888/:895). The wrapper must therefore fold every seed modulo 2**32 before
the engine and echo the folded value back to the mod.
"""
from __future__ import annotations

import json
from typing import cast

import httpx
import pytest
from fake_engine import FakeEngine

from skyrimzonos import app as app_module
from skyrimzonos import slots
from skyrimzonos.engine import UINT32_MAX, EngineClient

#: The engine's upper bound plus one — the closed interval is folded modulo it.
UINT32_RANGE = 1 << 32

#: Seeds the mod has been observed sending (live 422) or must survive folding.
#: Each entry: (raw slot value, seed the engine must receive).
FOLD_CASES = [
    (2**32, 0),                      # exact overflow wraps to zero
    (2**32 + 5, 5),                  # overflow wraps modulo the range
    (2**53, 0),                      # past float64 safe-integer width too
    (99999999999999999999, 99999999999999999999 % UINT32_RANGE),
    (-5, UINT32_MAX - 4),            # negative → positive residue
    (4016641767.0, 4016641767),      # Gradio float, in range — passes through
    (0, 0),                          # lower bound
    (UINT32_MAX, UINT32_MAX),        # upper bound
]


def make_args(text: str | None, seed: object) -> list:
    """Full 29-positional payload with slots 1/26 set like test_generate_flow."""
    args: list[object] = [None] * slots.SLOT_COUNT
    args[0] = "zonos3"
    args[1] = text
    args[2] = "en-us"
    args[26] = seed
    return args


@pytest.fixture
def wired_engine(tmp_path, monkeypatch):
    """Route the process-wide client to a fresh FakeEngine; clean up after."""
    engine = FakeEngine()
    engine.start()
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)
    app_module.set_engine_client(None)
    monkeypatch.setenv("SZ_ENGINE__URL", f"http://127.0.0.1:{engine.port}")
    try:
        yield engine
    finally:
        app_module.set_engine_client(None)
        engine.stop()


# ---- (1) EngineClient folds the seed into the engine's payload --------------


@pytest.mark.parametrize("raw, expected", FOLD_CASES)
def test_engine_client_sends_uint32_seed(raw: object, expected: int) -> None:
    """Whatever the caller passes, the wire payload carries 0 <= seed <= max."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, content=b"\x00" * 8)

    client = EngineClient(
        "http://engine.test",
        timeout_s=5.0,
        transport=httpx.MockTransport(handler),
    )
    # cast: test celowo podaje surowe objecty (bool/list/None) do scianki.
    client.generate("x", "pl", {"speaker_audio_base64": "AAAA"}, seed=cast(float, raw))

    seed = seen["payload"]["seed"]
    assert isinstance(seed, int) and not isinstance(seed, bool)
    assert 0 <= seed <= UINT32_MAX
    assert seed == expected


# ---- (2) handler echoes the folded seed and names the file with it ----------


@pytest.mark.parametrize("raw, expected", FOLD_CASES)
def test_generate_audio_folds_seed_in_body_echo_and_filename(
    wired_engine: FakeEngine, raw: object, expected: int
) -> None:
    """The mod gets back the seed the engine used — body, ``(path, seed)``
    and the ``job_<seed>_<ms>.wav`` name must all carry the folded value."""
    audio, echoed = app_module.generate_audio(*make_args("hello world", raw))

    assert echoed == expected
    body = wired_engine.last_generate_body
    assert body is not None
    assert body["seed"] == expected
    assert audio is not None
    assert audio.split("\\")[-1].split("/")[-1].startswith(f"job_{expected}_")


@pytest.mark.parametrize("bad_seed", [None, "", "abc", float("nan"), float("inf")])
def test_generate_audio_unparsable_seed_falls_back_into_range(
    wired_engine: FakeEngine, bad_seed: object
) -> None:
    """Unparsable seeds still default to 123 and the engine stays in-range."""
    audio, echoed = app_module.generate_audio(*make_args("hello world", bad_seed))

    assert audio is not None, "siedzi na wired silniku — generacja ma sie udac"
    assert echoed == app_module.DEFAULT_SEED == 123
    assert wired_engine.last_generate_body is not None
    assert 0 <= wired_engine.last_generate_body["seed"] <= UINT32_MAX


# ---- (3) FakeEngine mirrors the live uint32 gates ---------------------------


def fake_post(wired_engine: FakeEngine, body: dict) -> httpx.Response:
    """Raw POST /v2/generate bypassing the wrapper (server-side contract)."""
    return httpx.post(
        f"http://127.0.0.1:{wired_engine.port}/v2/generate",
        json=body,
        timeout=5.0,
    )


def valid_body(**overrides) -> dict:
    body = {
        "text": "hello",
        "language": "pl",
        "text_normalization": True,
        "speaker_embedding_id": "default_test",
        "speaker_mode": "embedding",
        "decoder": "keep2_plain",
        "stream": True,
        "format": "pcm",
        "seed": 7,
    }
    body.update(overrides)
    return body


def test_fake_rejects_seed_above_uint32_with_live_shape(wired_engine) -> None:
    """2**32 must 422 exactly like the live server logged (E4.U4 evidence)."""
    response = fake_post(wired_engine, valid_body(seed=2**32))

    assert response.status_code == 422
    detail = response.json()["detail"][0]
    assert detail["loc"] == ["body", "seed"]
    assert detail["msg"] == "instance exceeds maximum of 4294967295"
    assert detail["type"] == "value_error"
    assert wired_engine.generate_request_count == 1, "422 nie generuje audio"


def test_fake_rejects_negative_seed(wired_engine) -> None:
    """minimum: 0 → the validator's below-minimum message, same 422 shape."""
    response = fake_post(wired_engine, valid_body(seed=-1))

    assert response.status_code == 422
    detail = response.json()["detail"][0]
    assert detail["loc"] == ["body", "seed"]
    assert detail["msg"] == "instance is below minimum of 0"
    assert detail["type"] == "value_error"


@pytest.mark.parametrize("bad_seed", ["7", 7.0, True, [7]])
def test_fake_rejects_non_integer_seed(wired_engine, bad_seed: object) -> None:
    """json-validator type gate: only integer/null reach the range check
    (7.0 parses to a JSON float — nlohmann number_float is not 'integer')."""
    response = fake_post(wired_engine, valid_body(seed=bad_seed))

    assert response.status_code == 422
    detail = response.json()["detail"][0]
    assert detail["loc"] == ["body", "seed"]
    assert detail["msg"] == "unexpected instance type"
    assert detail["type"] == "value_error"


def test_fake_accepts_absent_seed(wired_engine) -> None:
    """seed is optional (null = drawn by the server) — 200 with a stream."""
    body = valid_body()
    body.pop("seed")
    response = fake_post(wired_engine, body)
    assert response.status_code == 200
