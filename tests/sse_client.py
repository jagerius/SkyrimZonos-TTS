"""Contract SSE client — the exact request shape the SkyrimNet mod performs.

The game-side mod drives the wrapper over the bare Gradio 5 REST/SSE
contract, with no gradio_client library involved:

1. ``POST {base}/gradio_api/call/generate_audio`` with JSON
   ``{"data": [...29 slot values...]}`` → ``{"event_id": ...}``;
2. ``GET {base}/gradio_api/call/generate_audio/{event_id}`` — an SSE stream
   of ``event: ...`` / ``data: ...`` blocks (``: connected`` comments and
   ``event: generating`` queue updates included) until ``event: complete``
   arrives, whose data is a JSON ``[FileData|None, seed]`` pair;
3. from ``FileData`` the mod takes ``url`` (shape ``/gradio_api/file=<path>``
   or, failing that, the raw ``path``);
4. ``GET {base}{url}`` downloads the WAV bytes (exactly what the mod does
   after ``event: complete``).

Every step asserts HTTP 200. The parser deliberately IGNORES unknown events
(``queued``/``generating``/anything else) instead of crashing — only
``event: complete`` carries data worth parsing, and an empty payload on
``complete`` means the handler produced nothing (engine error) and raises
:class:`SseError` with full stream context.

:func:`default_slot_values` builds the 29-value list from the very same
``slots.api_inputs()`` table the app renders (single source of truth).

:func:`demo_selftest` is the runnable end-to-end check
(``python tests/sse_client.py --selftest``): it starts a real FakeEngine plus
a launched Gradio app on free ports, walks the full queue (question
generation + ``ping`` probe + file download over HTTP), validates both WAVs
with the stdlib ``wave`` module and frees everything on the way out.
E1.T6.M2 reuses it as a pytest fixture.
"""
from __future__ import annotations

import io
import json
import os
import re
import socket
import sys
import time
import wave
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import httpx
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tests/fake_engine.py

import fake_engine as fake_engine_module  # noqa: E402  (after sys.path graft)
from fake_engine import FakeEngine, HOST  # noqa: E402

from skyrimzonos import app as app_module  # noqa: E402
from skyrimzonos import slots  # noqa: E402
from skyrimzonos.config import load_config  # noqa: E402

#: REST entry point of the Gradio 5 named-endpoint contract (frozen by PLAN).
CALL_PATH = "/gradio_api/call/generate_audio"

#: SSE read timeout — Gradio's queue plus a cold engine call can be slow and
#: the task card forbids shrinking this below 30 s.
SSE_TIMEOUT_S = 120.0

#: Ordinary connect/read timeout for the small POST/GET hops.
HTTP_TIMEOUT_S = 30.0

#: Label of an SSE block without an explicit ``event:`` line (SSE spec default).
DEFAULT_SSE_EVENT = "message"


class SseError(RuntimeError):
    """Protocol violation on the call/stream/download contract."""


# --------------------------------------------------------------------------
# slot values (single source: slots.api_inputs(), same table as the UI)
# --------------------------------------------------------------------------


def _slot_key(label: str) -> str:
    """``"Speaker Audio"`` → ``speaker_audio``; ``"Fmax (Hz)"`` → ``fmax_hz``."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def slot_keys() -> list[str]:
    """Override names for :func:`default_slot_values`, in contract order."""
    return [_slot_key(str(component.label)) for component in slots.api_inputs()]


def default_slot_values(**overrides: Any) -> list[Any]:
    """The 29-value payload ``/gradio_api/call/generate_audio`` expects.

    Values come from the frozen component defaults in ``slots.api_inputs()``
    (the same table the UI renders); ``overrides`` are keyword arguments
    named after the slot labels in snake_case (``text``, ``language``,
    ``seed``, ``speaker_audio``, ...). Raises ``ValueError`` on unknown or
    duplicate-colliding names so a typo never silently drops an override.
    """
    keys = slot_keys()
    collisions = len(keys) != len(set(keys))
    if collisions:  # frozen table guard: two labels collapsing to one key
        raise ValueError(f"slot label collision in slots.api_inputs(): {keys}")
    unknown = sorted(set(overrides) - set(keys))
    if unknown:
        raise ValueError(f"nieznane sloty {unknown}; poprawne: {sorted(keys)}")
    values = [getattr(component, "value", None) for component in slots.api_inputs()]
    for key, value in overrides.items():
        values[keys.index(key)] = value
    assert len(values) == slots.SLOT_COUNT
    return values


# --------------------------------------------------------------------------
# SSE parsing
# --------------------------------------------------------------------------


def parse_sse_lines(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Yield ``(event, data)`` pairs from an SSE line stream.

    Comments (``: ...``) and unknown fields are skipped per the SSE spec;
    blocks without an ``event:`` line surface as :data:`DEFAULT_SSE_EVENT`.
    Multi-line ``data:`` fields join with newlines. The final block is
    flushed even if the stream ends without a trailing blank line.
    """
    event = DEFAULT_SSE_EVENT
    data_lines: list[str] = []

    def flush() -> tuple[str, str] | None:
        nonlocal event, data_lines
        if not data_lines and event == DEFAULT_SSE_EVENT:
            return None
        yield_back = (event, "\n".join(data_lines))
        event, data_lines = DEFAULT_SSE_EVENT, []
        return yield_back

    for raw in lines:
        line = raw.rstrip("\r")
        if not line:
            done = flush()
            if done is not None:
                yield done
            continue
        if line.startswith(":"):
            continue  # comment (": connected", heartbeats) — never data
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "event":
            event = value
        elif name == "data":
            data_lines.append(value)
        # other fields (id:, retry:) are irrelevant to this contract
    done = flush()
    if done is not None:
        yield done


def _coerce_int(value: object) -> int | None:
    """Seed arrives as int/float/str depending on the Gradio serialiser."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def parse_complete_data(data: str, context: list[str]) -> tuple[dict[str, Any] | None, int | None]:
    """Split a ``event: complete`` payload into ``(FileData|None, seed)``.

    Gradio 5 serialises each output on its own; the Audio output frequently
    arrives double-encoded (a JSON *string* holding the FileData object), so
    string payloads get a second ``json.loads``. A bare path string is
    wrapped as ``{"path": ...}``. An empty/short payload (``[]``) is the
    documented shape of a failed job — raise with the stream context.
    """
    try:
        payload = json.loads(data)
    except ValueError as exc:
        raise SseError(f"complete data nie jest JSON ({exc!r}); dane: {data!r:.0}...; events={context}") from exc
    if isinstance(payload, str):  # defensive: whole payload double-encoded
        payload = json.loads(payload)
    if not isinstance(payload, list) or len(payload) < 2:
        raise SseError(
            f"event: complete bez pary [FileData|None, seed] (blad handlera?) — dostalo sie {payload!r}; events={context}"
        )
    raw_file = payload[0]
    if raw_file is None:
        raise SseError(f"event: complete bez pliku (EngineError po stronie wrappera) — seed={payload[1]}; events={context}")
    if isinstance(raw_file, str):
        text = raw_file.strip()
        if text.startswith("{"):
            raw_file = json.loads(text)
        else:
            raw_file = {"path": raw_file}
    if not isinstance(raw_file, dict):
        raise SseError(f"FileData nie jest obiektem JSON: {raw_file!r}; events={context}")
    return raw_file, _coerce_int(payload[1])


# --------------------------------------------------------------------------
# the contract client (mirrors SkyrimNet mod behaviour)
# --------------------------------------------------------------------------


@dataclass
class GenerationResult:
    """One full mod round-trip: submit → SSE complete → downloaded WAV."""

    wav: bytes
    seed: int | None
    filedata: dict[str, Any]
    download_url: str
    elapsed_s: dict[str, float] = field(default_factory=dict)


class GradioCallClient:
    """Bare-httpx clone of the SkyrimNet mod: POST call, SSE await, GET file.

    Sequential by design (the mod never runs parallel requests either); one
    instance keeps its connection pool warm between generations.
    """

    def __init__(self, base: str, timeout_s: float = HTTP_TIMEOUT_S) -> None:
        self.base = base.rstrip("/")
        self._client = httpx.Client(timeout=timeout_s, follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GradioCallClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ---- step 1: POST /gradio_api/call/generate_audio ----------------------

    def submit(self, values: list[Any]) -> str:
        """Register one queued job; returns the ``event_id`` to stream."""
        if len(values) != slots.SLOT_COUNT:
            raise ValueError(f"zakladowano {len(values)} wartosci, kontrakt wymaga {slots.SLOT_COUNT}")
        response = self._client.post(f"{self.base}{CALL_PATH}", json={"data": values})
        _expect_200(response, "POST call")
        event_id = response.json().get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise SseError(f"POST call bez event_id, cialo: {response.text[:200]!r}")
        return event_id

    # ---- step 2: GET the SSE stream until event: complete ------------------

    def await_result(self, event_id: str, timeout_s: float = SSE_TIMEOUT_S) -> tuple[dict[str, Any] | None, int | None]:
        """Stream the job until ``event: complete``; unknown events are ignored.

        ``event: error`` and an empty ``complete`` payload raise
        :class:`SseError` carrying the event names seen so far. Returns
        ``(filedata, seed)`` from the complete payload.
        """
        if timeout_s < 30.0:
            raise ValueError(f"timeout strumienia SSE nie moze byc krotszy niz 30 s (jest {timeout_s})")
        timeout = httpx.Timeout(timeout_s, connect=10.0)
        seen: list[str] = []
        with self._client.stream(
            "GET",
            f"{self.base}{CALL_PATH}/{event_id}",
            headers={"Accept": "text/event-stream"},
            timeout=timeout,
        ) as response:
            _expect_200(response, "GET call stream")
            for event, data in parse_sse_lines(response.iter_lines()):
                if event == DEFAULT_SSE_EVENT:
                    continue  # raw message frames carry no contract meaning
                seen.append(event)
                if event == "complete":
                    return parse_complete_data(data, seen)
                if event == "error":
                    raise SseError(f"event: error na strumieniu SSE: {data[:400]!r}; events={seen}")
                # queued / generating / streaming-out / unknown — ignore on purpose
        raise SseError(f"strumien SSE zakonczyl sie bez event: complete; events={seen}; event_id={event_id}")

    # ---- steps 3+4: FileData.url → GET the WAV bytes -----------------------

    def download(self, filedata: dict[str, Any]) -> bytes:
        """Fetch the produced file exactly like the mod does after complete."""
        url = self.file_url(filedata)
        response = self._client.get(url)
        _expect_200(response, "GET pliku")
        if not response.content:
            raise SseError(f"pobrano 0 bajtow z {url!r}")
        return response.content

    def file_url(self, filedata: dict[str, Any]) -> str:
        """Absolute download URL out of a Gradio FileData object."""
        raw = filedata.get("url") or _file_url_from_path(filedata.get("path"))
        if not raw:
            raise SseError(f"FileData bez url/path: {filedata!r}")
        return raw if raw.startswith("http") else f"{self.base}{raw}"

    # ---- one-shot convenience over all four steps --------------------------

    def generate(self, values: list[Any], timeout_s: float = SSE_TIMEOUT_S) -> GenerationResult:
        """Submit → await ``event: complete`` → download; with per-step timing."""
        timings: dict[str, float] = {}
        t0 = time.monotonic()
        event_id = self.submit(values)
        timings["submit_s"] = time.monotonic() - t0
        t1 = time.monotonic()
        filedata, seed = self.await_result(event_id, timeout_s=timeout_s)
        timings["stream_s"] = time.monotonic() - t1
        assert filedata is not None  # await_result raises on None filedata
        t2 = time.monotonic()
        wav = self.download(filedata)
        timings["download_s"] = time.monotonic() - t2
        return GenerationResult(
            wav=wav,
            seed=seed,
            filedata=filedata,
            download_url=self.file_url(filedata),
            elapsed_s=timings,
        )

    def health(self) -> tuple[int, dict[str, Any]]:
        """GET /health as the mod probes the wrapper (status code + JSON)."""
        response = self._client.get(f"{self.base}/health")
        try:
            body = response.json()
        except ValueError:
            body = {}
        return response.status_code, body


def _file_url_from_path(path: object) -> str | None:
    """Build ``/gradio_api/file=<path>`` from a raw FileData path (fallback)."""
    if not path:
        return None
    from urllib.parse import quote

    return f"/gradio_api/file={quote(str(path))}"


def _expect_200(response: httpx.Response, step: str) -> None:
    """Contract step failed unless the status is literally 200."""
    if response.status_code != 200:
        snippet = ""
        try:
            snippet = response.text[:300]
        except httpx.HTTPError:
            pass
        raise SseError(f"{step}: spodziewano sie 200, jest {response.status_code} ({response.request.url}); odp: {snippet!r}")


# --------------------------------------------------------------------------
# WAV validation + orchestration
# --------------------------------------------------------------------------


def validate_wav(data: bytes, label: str) -> dict[str, Any]:
    """Prove the bytes parse as WAV via stdlib ``wave``; return the geometry."""
    if not data:
        raise SseError(f"{label}: 0 bajtow — nic nie zostalo pobrane")
    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            info: dict[str, Any] = {
                "bytes": len(data),
                "channels": reader.getnchannels(),
                "sample_width": reader.getsampwidth(),
                "sample_rate": reader.getframerate(),
                "frames": reader.getnframes(),
            }
    except wave.Error as exc:
        raise SseError(f"{label}: modular wave nie czyta pliku ({exc}); pierwsze bajty: {data[:32]!r}") from exc
    info["seconds"] = info["frames"] / info["sample_rate"] if info["sample_rate"] else 0.0
    return info


def find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the OS for a free TCP port (bind on 0, read it back, release)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _rebind_fake(engine: FakeEngine, port: int) -> None:
    """Move a FakeEngine from its ephemeral port onto ``port`` (best effort).

    ``FakeEngine`` binds port 0 in its constructor, so honouring an explicit
    ``fake_port`` means swapping the already-bound server before ``start()``.
    Port races fall back to the already-listening ephemeral port.
    """
    try:
        server = ThreadingHTTPServer((HOST, port), fake_engine_module._Handler)
    except OSError:
        return
    engine._server.server_close()
    engine._server = server  # type: ignore[attr-defined]
    server.engine = engine  # type: ignore[attr-defined]


def _start_fake(fake_port: int | None) -> FakeEngine:
    engine = FakeEngine()
    if fake_port:
        _rebind_fake(engine, fake_port)
    engine.start()
    return engine


def demo_selftest(base: str, fake_port: int | None = None) -> dict[str, Any]:
    """Full live walk of the mod contract; returns evidence, frees resources.

    Starts :class:`tests.fake_engine.FakeEngine`, launches the real
    ``build_app()`` (+ ``configure_static_paths`` + ``attach_health``) on the
    port embedded in ``base`` with ``prevent_thread_lock=True``, then drives
    sequentially: ``/health`` → question generation → ``ping`` probe — each
    step through :class:`GradioCallClient` and every WAV validated with
    ``wave``. On the way out the launch is closed, the fake stopped, env
    overrides and the module engine-singleton restored, so ports are free
    and no threads survive. Safe for the E1.T6.M2 pytest fixture.
    """
    base = base.rstrip("/")
    port = int(base.rsplit(":", 1)[1].rsplit("/", 1)[-1])
    old_env = {key: os.environ.get(key) for key in ("SZ_ENGINE__URL", "SZ_SERVER__PORT")}
    old_ready = app_module.READY
    engine: FakeEngine | None = None
    blocks: Any = None
    client: GradioCallClient | None = None
    report: dict[str, Any] = {"base_url": base, "gradio_port": port}
    started = time.monotonic()
    try:
        engine = _start_fake(fake_port)
        report["fake_engine_port"] = engine.port
        os.environ["SZ_ENGINE__URL"] = f"http://127.0.0.1:{engine.port}"
        os.environ["SZ_SERVER__PORT"] = str(port)
        app_module.set_engine_client(None)  # never inherit another process' client

        launched = time.monotonic()
        cfg = load_config()
        blocks = app_module.build_app()
        blocks.launch(
            server_name=cfg.server.host,
            server_port=cfg.server.port,
            share=False,
            quiet=True,
            prevent_thread_lock=True,
        )
        app_module.configure_static_paths(cfg)
        app_module.attach_health(blocks, cfg)
        app_module.READY = True
        report.setdefault("elapsed", {})["launch_s"] = time.monotonic() - launched

        client = GradioCallClient(base)
        status, health = client.health()
        if status != 200:
            raise SseError(f"/health: spodziewano sie 200 po READY, jest {status}; cialo: {health!r}")
        report["health"] = {"status_code": status, "json": health}

        question = client.generate(
            default_slot_values(text="Dovahkiin, fahksteen! Volkiin hykeennim.", seed=777)
        )
        question_info = validate_wav(question.wav, "kwestia")
        report["question"] = {
            "seed": question.seed,
            "server_path": question.filedata.get("path"),
            "url": question.download_url,
            "wav": question.wav,
            "wav_info": question_info,
            "elapsed_s": question.elapsed_s,
        }

        ping = client.generate(default_slot_values(text="ping", seed=5))
        ping_info = validate_wav(ping.wav, "ping")
        report["ping"] = {
            "seed": ping.seed,
            "server_path": ping.filedata.get("path"),
            "url": ping.download_url,
            "wav": ping.wav,
            "wav_info": ping_info,
            "elapsed_s": ping.elapsed_s,
        }
        report["elapsed"] = {
            **report.pop("elapsed"),
            "question_s": sum(question.elapsed_s.values()),
            "ping_s": sum(ping.elapsed_s.values()),
            "total_s": time.monotonic() - started,
        }
        return report
    finally:
        app_module.READY = old_ready
        app_module.set_engine_client(None)  # closes the wrapper's engine sockets
        if client is not None:
            client.close()
        if blocks is not None:
            blocks.close(verbose=False)
        if engine is not None:
            engine.stop()
        for key, previous in old_env.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _assert_port_free(port: int, deadline_s: float = 5.0) -> bool:
    """True once the OS lets us re-bind ``port`` (launch/fake truly released)."""
    deadline = time.monotonic() + deadline_s
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.2)


def _cli_selftest() -> int:
    gradio_port = find_free_port()
    fake_port = find_free_port()
    base = f"http://127.0.0.1:{gradio_port}"
    report = demo_selftest(base, fake_port)
    question, ping = report["question"], report["ping"]
    print("SELFTEST OK")
    print(f"  base={report['base_url']} fake_port={report['fake_engine_port']}")
    print(f"  health: status_code={report['health']['status_code']} status={report['health']['json'].get('status')!r}")
    print(
        f"  kwestia: seed={question['seed']} wav={question['wav_info']['bytes']} B "
        f"{question['wav_info']['seconds']:.3f} s @ {question['wav_info']['sample_rate']} Hz"
    )
    print(f"    path={question['server_path']}")
    print(f"    url={question['url']}")
    print(f"    elapsed submit={question['elapsed_s']['submit_s']:.2f}s stream={question['elapsed_s']['stream_s']:.2f}s download={question['elapsed_s']['download_s']:.2f}s")
    print(
        f"  ping:    seed={ping['seed']} wav={ping['wav_info']['bytes']} B "
        f"{ping['wav_info']['seconds']:.3f} s"
    )
    print(f"    path={ping['server_path']}")
    print(f"    elapsed stream={ping['elapsed_s']['stream_s']:.2f}s download={ping['elapsed_s']['download_s']:.2f}s")
    print(f"  timing: launch={report['elapsed']['launch_s']:.1f}s total={report['elapsed']['total_s']:.1f}s")
    ports_released = _assert_port_free(report["gradio_port"]) and _assert_port_free(report["fake_engine_port"])
    if not ports_released:
        print("  BLAD: porty wciaz zajete po selftescie")
        return 1
    print("  zamkniete: launch close(), FakeEngine stop() — porty wolne")
    return 0


if __name__ == "__main__":
    if "--selftest" not in sys.argv[1:] or len(sys.argv[1:]) > 1:
        print("uzycie: python tests/sse_client.py --selftest")
        sys.exit(2)
    sys.exit(_cli_selftest())
