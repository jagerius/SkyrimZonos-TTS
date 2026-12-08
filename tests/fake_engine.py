"""Fake ZONOS3 ggml engine — test double for the E1.T4.M3 end-to-end flow.

:class:`FakeEngine` is a daemon thread running the stdlib ``http.server``
(``ThreadingHTTPServer``) on an ephemeral port (``.port``). It speaks just
enough of the v2 contract for the wrapper: ``/v2/health``, ``/v2/capabilities``
(E4.U6.M1: ``decoders[].id`` + ``text_norm_languages``, overridable via the
``decoders=`` kwarg), ``/v2/speakers`` and a chunked float32-pcm stream on
``/v2/generate`` that VALIDATES the
request body (``format == "pcm"``, ``speaker_mode == "embedding"``) exactly
like the real server does — a client sending anything else gets HTTP 400
with ``detail`` instead of audio. Since E3.U1 the body is additionally
checked against the server's CLOSED schema (``ALLOWED_GENERATE_KEYS``):
any foreign top-level key — the nested ``speaker`` object included — gets
HTTP 422 with the live server's ``false-schema`` validation error. Since
E4.U3 the same closed-schema check guards ``POST /v2/speakers``
(``ALLOWED_REGISTER_SPEAKER_KEYS``) — the live ``SpeakerCreateRequest``
rejects foreign keys such as ``name`` with 422. Since E4.U4 the seed field
of ``/v2/generate`` is range-gated too: the live ``GenerationOptions.seed``
is a closed uint32 integer and the fake answers out-of-range or non-integer
seeds with the vendor validator's 422 shapes (see :func:`FakeEngine.validate_seed`).

Stream geometry (task card: "3 pieces of 0.1 s each"): the card's wording
"4410 bajtów" is read as 4410 *frames* — 4410 raw bytes would not divide by
the 4-byte float32 frame and 3×4410 B would be 0.075 s, not the accepted
0.3 s. So each chunk carries ``CHUNK_FRAMES`` samples = 17 640 B, and the
whole stream is 13 230 frames = exactly 0.3 s at 44 100 Hz.
"""
from __future__ import annotations

import json
import math
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"

#: Sample rate advertised in X-Audio-Sample-Rate and used for the tone.
SAMPLE_RATE = 44100

#: Closed uint32 seed interval of the live server's ``GenerationOptions.seed``
#: (engine/servers/api/openapi.json:1231 — ``type ["integer","null"],
#: minimum 0, maximum 4294967295``). E4.U4: out-of-range or non-integer
#: seeds get the vendor validator's 422 shapes verbatim
#: (vendor json-validator.cpp:526/:888/:895): "instance exceeds maximum of
#: 4294967295", "instance is below minimum of 0", "unexpected instance type".
SEED_MIN = 0
SEED_MAX = 4294967295

#: One stream chunk = 4410 frames of float32 mono = 0.1 s = 17 640 bytes.
CHUNK_FRAMES = 4410
CHUNKS_PER_GENERATION = 3
F32_BYTES_PER_FRAME = 4

#: The only voice the fake exposes; EngineClient.default_speaker_id() eats it.
DEFAULT_SPEAKER = {"id": "default_test", "name": "Test"}

#: Closed top-level schema of ``POST /v2/speakers`` as validated by the live
#: ggml server's ``SpeakerCreateRequest`` (engine/servers/api/openapi.json,
#: E4.U3): label, speaker_audio_base64, speaker_audio_name,
#: speaker_embedding_base64, speaker_embedding_name. Foreign keys (the old
#: ``name`` included) → 422 false-schema, exactly like ALLOWED_GENERATE_KEYS
#: did for /v2/generate after E3.U1.
ALLOWED_REGISTER_SPEAKER_KEYS = frozenset(
    {
        "label",
        "speaker_audio_base64",
        "speaker_audio_name",
        "speaker_embedding_base64",
        "speaker_embedding_name",
    }
)

#: Closed top-level schema of ``POST /v2/generate`` as validated by the live
#: ggml server (E0): text, language, text_normalization, FLAT speaker fields,
#: speaker_mode, decoder, stream, format, seed. Since E4.U6.M1 also the
#: optional reference-CFG knob ``speaker_cfg_scale`` (openapi
#: GenerationOptions: number >= 0, default 1.0). Since E4.U9.M1 also the LACI
#: guard fields of the SAME schema (engine/servers/api/openapi.json):
#: ``laci`` (boolean, default false), ``controls_cfg_scale`` and the frame
#: budget ``max_tokens``. Anything else → 422 (E3.U1).
ALLOWED_GENERATE_KEYS = frozenset(
    {
        "text",
        "language",
        "text_normalization",
        "speaker_embedding_id",
        "speaker_audio_base64",
        "speaker_mode",
        "decoder",
        "speaker_cfg_scale",
        "controls_cfg_scale",
        "laci",
        "max_tokens",
        "stream",
        "format",
        "seed",
    }
)

#: Literal R14 details of the live planner (``model/src/zonos3/tts/plan.py``,
#: ``check_laci``; mirrored as shared fixtures in ``model/tests/fixtures/
#: request_errors.json`` and quoted in docs/dok-laci-raport.md §1). E4.U9.M1:
#: the fake is a STRICTER contract than the wrapper — a request pairing
#: ``laci`` with any CFG ≠ 1, or asking for LACI of a language the server
#: never advertised, gets exactly these 400 bodies even though the wrapper
#: must never send such a pair in the first place (regression tripwire).
LACI_CFG_ERROR_DETAIL = "LACI needs speaker_cfg_scale = controls_cfg_scale = 1"
LACI_NOT_ENABLED_DETAIL = "LACI is not enabled on this server (start it with --laci-heads LANG=PATH)"

#: Decoders the fake advertises by default (openapi ``DecoderInfo`` = object
#: with required ``id``; E4.U6.M1 degradation tests override this list, e.g.
#: ``FakeEngine(decoders=[{"id": "keep2_plain"}])`` to simulate a missing
#: optional ``gguf/zac.gguf``).
DEFAULT_CAPABILITY_DECODERS = [{"id": "keep2_plain"}, {"id": "full_mr"}]

#: Text-normalization codes advertised alongside (same set as the live
#: server's ``text_norm_languages`` used by skyrimzonos.language).
CAPABILITY_LANGUAGES = ["pl", "en_us", "en_gb"]


def tone_pcm() -> bytes:
    """Deterministic 0.3 s 220 Hz tone (amplitude 0.25) as float32 LE bytes."""
    total_frames = CHUNK_FRAMES * CHUNKS_PER_GENERATION
    samples = [
        0.25 * math.sin(2.0 * math.pi * 220.0 * i / SAMPLE_RATE)
        for i in range(total_frames)
    ]
    return struct.pack(f"<{total_frames}f", *samples)


class _Handler(BaseHTTPRequestHandler):
    """v2 routing; the owning :class:`FakeEngine` is ``self.server.engine``."""

    #: Required for HTTP/1.1 chunked transfer-encoding on the generate stream.
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        """Silence the per-request stderr chatter of the base class."""

    # ---- small send helpers -------------------------------------------------

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw)
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    # ---- endpoints ----------------------------------------------------------

    def do_GET(self) -> None:
        if self.path == "/v2/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/v2/capabilities":
            engine: FakeEngine = self.server.engine  # type: ignore[attr-defined]
            # E4.U6.M1: ksztalt openapi Capabilities (decoders[].id +
            # text_norm_languages); pelne pola serwera nie sa wrapperowi potrzebne.
            # E4.U9.M1: toze laci_languages (pole w required schematu Capabilities;
            # serwer bez --laci-heads = lista pusta, raport §2).
            self._send_json(
                200,
                {
                    "decoders": [dict(d) for d in engine.decoders],
                    "text_norm_languages": list(CAPABILITY_LANGUAGES),
                    "laci_languages": list(engine.laci_languages),
                },
            )
        elif self.path == "/v2/speakers":
            engine: FakeEngine = self.server.engine  # type: ignore[attr-defined]
            self._send_json(200, {"speakers": engine.speakers})
        else:
            self._send_json(404, {"detail": f"fake: no GET route {self.path}"})

    def do_POST(self) -> None:
        if self.path == "/v2/speakers":
            self._handle_register_speaker()
            return
        if self.path != "/v2/generate":
            self._send_json(404, {"detail": f"fake: no POST route {self.path}"})
            return
        engine: FakeEngine = self.server.engine  # type: ignore[attr-defined]
        body = self._read_json_body()
        engine.last_generate_body = body
        engine.generate_request_count += 1
        # Failure hook: unlimited (limit=None) or exactly ``limit`` requests,
        # answered with ``fail_generate_status`` (E1.T6.M2: 500 x 2 exhausts
        # the EngineClient retry — MAX_ATTEMPTS=2 — and the fake recovers).
        if engine.fail_generate and (
            engine.fail_generate_limit is None
            or engine.generate_request_count <= engine.fail_generate_limit
        ):
            self._send_json(engine.fail_generate_status, {"detail": "fake: forced failure"})
            return
        # Server-side validation mirrors the real ggml server's contract.
        rejection = engine.validate_body_schema(body)
        if rejection is not None:
            self._send_json(422, rejection)
            return
        # E4.U4: the live GenerationOptions.seed is a closed uint32 integer —
        # the fake must answer 422 exactly like the vendor schema validator
        # before any audio flows (wrapper folds via engine.normalize_seed).
        rejection = engine.validate_seed(body)
        if rejection is not None:
            self._send_json(422, rejection)
            return
        # E4.U9.M1: planner R14 (plan.py check_laci) — 'laci' + jakikolwiek
        # CFG != 1 albo 'laci' dla jezyka bez glowi = 400 z doslownym
        # detailem fixturow request_errors.json (patrz FakeEngine.validate_laci).
        laci_rejection = engine.validate_laci(body)
        if laci_rejection is not None:
            self._send_json(400, {"detail": laci_rejection})
            return
        if body.get("format") != "pcm":
            self._send_json(400, {"detail": "fake: format must be 'pcm'"})
            return
        if body.get("speaker_mode") != "embedding":
            self._send_json(400, {"detail": "fake: speaker_mode must be 'embedding'"})
            return
        rejection = engine.validate_speaker(body)
        if rejection is not None:
            self._send_json(400, {"detail": rejection})
            return
        self._send_pcm_stream()

    def _handle_register_speaker(self) -> None:
        """``POST /v2/speakers`` — embedding registration (E2.T2.M2 hook).

        E4.U3: the body is validated against the live server's closed
        ``SpeakerCreateRequest`` — a foreign key (the old ``name`` included)
        gets the same 422 false-schema the ggml server returns. The response
        mirrors the server's Speaker object: the id is minted by the SERVER
        (``fake-spk-<n>`` here, ``spk_<hex12>`` live), never by the client's
        ``speaker_embedding_name``.
        """
        engine: FakeEngine = self.server.engine  # type: ignore[attr-defined]
        body = self._read_json_body()
        engine.register_request_count += 1
        engine.last_register_body = body
        engine.register_bodies.append(body)
        rejection = engine.validate_body_schema(body, ALLOWED_REGISTER_SPEAKER_KEYS)
        if rejection is not None:
            self._send_json(422, rejection)
            return
        speaker_id = f"fake-spk-{engine.register_request_count}"
        engine.register_known_id(speaker_id)
        self._send_json(
            200,
            {
                "id": speaker_id,
                "source_type": "embedding",
                "original_name": body.get("speaker_embedding_name"),
                "label": body.get("label") or body.get("speaker_embedding_name"),
            },
        )

    def _send_pcm_stream(self) -> None:
        """Stream the tone as real HTTP/1.1 chunked transfer-encoding."""
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("X-Audio-Sample-Rate", str(SAMPLE_RATE))
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        pcm = tone_pcm()
        chunk_bytes = CHUNK_FRAMES * F32_BYTES_PER_FRAME
        for offset in range(0, len(pcm), chunk_bytes):
            chunk = pcm[offset : offset + chunk_bytes]
            self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
        self.wfile.write(b"0\r\n\r\n")  # terminating zero-length chunk


class FakeEngine(threading.Thread):
    """Daemon-thread fake engine; ``start()`` frees a port, ``stop()`` closes it.

    ``fail_generate=True`` makes ``POST /v2/generate`` answer with
    ``fail_generate_status`` and ``detail`` (default 400 — the legacy
    client-error path). ``fail_generate_limit`` caps the forced failures to
    the first N generate requests (``None`` = every request, the legacy
    behaviour). After any generation attempt the parsed request body is
    visible in :attr:`last_generate_body` for assertions.

    E2.T2.M2 hooks (all backward compatible): ``speakers`` overrides the
    advertised ``GET /v2/speakers`` list (``[]`` = engine without any voice);
    ``unknown_speaker_once`` answers the FIRST generate request that carries
    a ``speaker_embedding_id`` with 400 ``unknown speaker`` and forgets every
    registered id (server restart), so the wrapper's re-register path gets
    exercised exactly once. ``POST /v2/speakers`` mints ``fake-spk-<n>`` ids
    and counts into :attr:`register_request_count` / :attr:`register_bodies`.
    """

    def __init__(
        self,
        fail_generate: bool = False,
        fail_generate_status: int = 400,
        fail_generate_limit: int | None = None,
        *,
        speakers: list[dict] | None = None,
        unknown_speaker_once: bool = False,
        decoders: list[dict] | None = None,
        laci_languages: list[str] | None = None,
    ) -> None:
        super().__init__(daemon=True, name="fake-zonos-engine")
        self.fail_generate = fail_generate
        self.fail_generate_status = fail_generate_status
        self.fail_generate_limit = fail_generate_limit
        self.speakers = [dict(DEFAULT_SPEAKER)] if speakers is None else list(speakers)
        # E4.U6.M1: ``GET /v2/capabilities`` zwraca te dekodery (ksztalt
        # DecoderInfo); [] = serwer bez zadnego dekodera (sciezka braku pola
        # ``decoder`` w zadaniach).
        self.decoders = (
            [dict(d) for d in DEFAULT_CAPABILITY_DECODERS]
            if decoders is None
            else [dict(d) for d in decoders]
        )
        # E4.U9.M1: kody z ``laci_languages`` w GET /v2/capabilities (openapi
        # Capabilities ma to pole w required). Domyślnie [] = serwer bez flag
        # --laci-heads (raport §2), więc każde 'laci:true' jest surowo odrzucane.
        self.laci_languages = list(laci_languages) if laci_languages is not None else []
        self._unknown_speaker_once_pending = unknown_speaker_once
        self._known_speaker_ids = {
            str(s.get("id")) for s in self.speakers if isinstance(s, dict) and s.get("id")
        }
        self.generate_request_count = 0
        self.last_generate_body: dict | None = None
        self.register_request_count = 0
        self.last_register_body: dict | None = None
        self.register_bodies: list[dict] = []
        # Port 0 = ephemeral; the bind in __init__ already listens, so the
        # caller may connect right after start() without a ready-poll race.
        self._server = ThreadingHTTPServer((HOST, 0), _Handler)
        self._server.engine = self  # type: ignore[attr-defined]

    # ---- speaker bookkeeping (E2.T2.M2) ------------------------------------

    def register_known_id(self, speaker_id: str) -> None:
        """Remember an id minted by ``POST /v2/speakers`` as generatable."""
        self._known_speaker_ids.add(speaker_id)

    def consume_unknown_speaker_once(self, speaker_id: str) -> bool:
        """True on the first id-carrying generate when the hook is armed.

        Arming simulates the server having restarted: every registered id
        but the advertised defaults is forgotten before the rejection.
        """
        if not self._unknown_speaker_once_pending:
            return False
        self._unknown_speaker_once_pending = False
        self._known_speaker_ids = {
            str(s.get("id")) for s in self.speakers if isinstance(s, dict) and s.get("id")
        }
        return True

    def validate_body_schema(
        self, body: dict, allowed: frozenset[str] = ALLOWED_GENERATE_KEYS
    ) -> dict | None:
        """Return the live-shaped 422 error JSON for this body, or None.

        The real ggml server (E0) validates against a closed schema: any
        foreign top-level key — the nested ``speaker`` object included — is
        rejected with ``validation failed for additional property '<key>':
        instance invalid as per false-schema``. E3.U1: this is exactly the
        check the mirror-accurate fake used to lack, letting a nested payload
        through 164 green tests while the live server answered 422.
        E4.U3: the same closed-schema check now guards ``POST /v2/speakers``
        (``allowed=ALLOWED_REGISTER_SPEAKER_KEYS``).
        """
        for key in body:
            if key not in allowed:
                return {
                    "detail": [
                        {
                            "loc": ["body", str(key)],
                            "msg": (
                                f"validation failed for additional property "
                                f"'{key}': instance invalid as per false-schema"
                            ),
                        }
                    ]
                }
        return None

    def validate_seed(self, body: dict) -> dict | None:
        """Return the live-shaped 422 error JSON for this body's ``seed``, or None.

        E4.U4 mirror of the vendor json-schema-validator on the live server:
        ``GenerationOptions.seed`` is integer-or-null closed in
        ``[SEED_MIN, SEED_MAX]`` (openapi.json:1231). JSON floats fail the
        type gate even when integral (nlohmann parses them as number_float,
        json-validator.cpp:526), out-of-range integers get "exceeds
        maximum" (:888) / "below minimum" (:895); an absent ``seed`` is
        valid (null default — the server draws its own).
        """
        if "seed" not in body:
            return None
        seed = body["seed"]
        message: str | None = None
        if seed is None:
            return None
        if isinstance(seed, bool) or not isinstance(seed, int):
            message = "unexpected instance type"
        elif seed > SEED_MAX:
            message = f"instance exceeds maximum of {SEED_MAX}"
        elif seed < SEED_MIN:
            message = f"instance is below minimum of {SEED_MIN}"
        if message is None:
            return None
        return {
            "detail": [
                {
                    "loc": ["body", "seed"],
                    "msg": message,
                    "type": "value_error",
                }
            ]
        }

    def validate_laci(self, body: dict) -> str | None:
        """Odrzucic zadania lamace regule R14 plannera (plan.py ``check_laci``).

        Returns:
            Doslowny ``detail`` serwera (HTTP 400) albo ``None``, gdy para
            spelniona: ``laci`` + (``speaker_cfg_scale`` != 1 ALBO
            ``controls_cfg_scale`` != 1) → LACI_CFG_ERROR_DETAIL;
            ``laci`` + jezyk poza ``laci_languages`` → LACI_NOT_ENABLED_DETAIL.
            ``laci`` inne niz true = zadna reakcja (openapi: domyslnie false).

        E4.U9.M1: fake jest SUROWSZYM kontraktorem niz wrapper — te 400 musza
        byc zywe, jesli wrapper kiedykolwiek wysle taka pare (regresja).
        """
        if body.get("laci") is not True:
            return None
        for field in ("speaker_cfg_scale", "controls_cfg_scale"):
            value = body.get(field)
            # 1 i 1.0 to to samo dla serwera; wlasnie != 1 lamie R14.
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value != 1:
                return LACI_CFG_ERROR_DETAIL
        if body.get("language") not in self.laci_languages:
            return LACI_NOT_ENABLED_DETAIL
        return None

    def validate_speaker(self, body: dict) -> str | None:
        """Return the 400 ``detail`` for this request's speaker fields, or None.

        Mirrors the ggml server: the speaker lives FLAT in the body —
        an unknown ``speaker_embedding_id`` is a 400 naming it;
        ``speaker_audio_base64`` (inline fallback) is accepted — the real
        server encodes it lazily with its spk-encoder.
        """
        if "speaker_embedding_id" in body:
            speaker_id = body["speaker_embedding_id"]
            if self.consume_unknown_speaker_once(str(speaker_id)) or str(speaker_id) not in self._known_speaker_ids:
                return f"fake: unknown speaker '{speaker_id}'"
            return None
        if "speaker_audio_base64" in body:
            return None
        return "fake: speaker carries neither id nor audio base64"

    @property
    def port(self) -> int:
        """Ephemeral TCP port the fake is listening on."""
        return int(self._server.server_address[1])

    def run(self) -> None:
        self._server.serve_forever()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop accepting, close all sockets and join the thread (no leaks)."""
        self._server.shutdown()
        self._server.server_close()
        if self.is_alive():
            self.join(timeout=timeout_s)
