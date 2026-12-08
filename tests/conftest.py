"""Shared fixtures for the E1.T6.M2 contract suite (real launch, no GPU).

:func:`live_tts` is the module-scoped session of the mod contract: a
:class:`FakeEngine` on an ephemeral port plus the real ``build_app()``
launched via ``launch(prevent_thread_lock=True)`` on the first free port
from 7999 (probed per pytest session, so parallel runs never collide).
``SZ_ENGINE__URL``/``SZ_SERVER__PORT`` are set *before* the lazy engine
singleton is built — the config loader itself is uncached, determinism comes
from ``app.set_engine_client(None)`` forcing a fresh bind (epic-E1 pattern).
Teardown restores READY, closes the engine sockets, the launch and the
fake, and rolls back every environment touch — nothing leaks into other
test modules (mirrors ``sse_client.demo_selftest``, whose proven
close/stop sequence this fixture reuses).
"""
from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import Iterator

import pytest

from fake_engine import FakeEngine
from skyrimzonos import app as app_module
from skyrimzonos.config import load_config

#: Lowest Gradio port the contract suite may bind (task card: >= 7999).
GRADIO_PORT_FLOOR = 7999

#: Scan cap — 100 candidates are far past any realistic collision window.
GRADIO_PORT_CEILING = 8100

#: Environment keys the fixture owns and must roll back on teardown.
_ENV_KEYS = ("SZ_ENGINE__URL", "SZ_SERVER__PORT", "GRADIO_ALLOWED_PATHS")

#: E3.T1.M1: no test session may warm up a real engine — ``run_warmup`` (and
#: any future ``main()`` driver) honours this flag. Set at conftest import,
#: i.e. before any test module touches the app; tests that *exercise* the
#: skip semantics delete/override it locally with monkeypatch.
os.environ.setdefault("SZ_SKIP_WARMUP", "1")

#: E3.T2.M1: no test session owns a VRAM budget either — ``assert_free_vram``
#: honours this flag with the same import-time, per-test-override semantics.
os.environ.setdefault("SZ_SKIP_VRAM", "1")


def _port_free(port: int, host: str = "127.0.0.1") -> bool:
    """True when the OS still lets us bind ``port`` (nobody is listening)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def pick_free_port(floor: int = GRADIO_PORT_FLOOR) -> int:
    """First bindable TCP port from ``floor``; per-session, collision-safe."""
    for port in range(floor, GRADIO_PORT_CEILING):
        if _port_free(port):
            return port
    raise RuntimeError(f"no free Gradio port in [{floor}, {GRADIO_PORT_CEILING})")


@dataclass
class LiveTts:
    """Handles to the running contract session handed to the tests."""

    base: str
    fake: FakeEngine
    client: object  # sse_client.GradioCallClient (imported lazily below)


@pytest.fixture(scope="module")
def live_tts() -> Iterator[LiveTts]:
    """FakeEngine + launched Gradio app; yields :class:`LiveTts`, frees all."""
    import sse_client

    engine = FakeEngine()
    engine.start()
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"

    old_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    old_ready = app_module.READY
    blocks = None
    client = None
    app_module.set_engine_client(None)  # never inherit another module's client
    try:
        os.environ["SZ_ENGINE__URL"] = f"http://127.0.0.1:{engine.port}"
        os.environ["SZ_SERVER__PORT"] = str(port)
        cfg = load_config()  # uncached loader sees the env we just set
        assert cfg.server.port == port, "SZ_SERVER__PORT nie przebil konfiguracji"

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

        client = sse_client.GradioCallClient(base)
        yield LiveTts(base=base, fake=engine, client=client)
    finally:
        app_module.READY = old_ready
        app_module.set_engine_client(None)  # closes the wrapper's engine sockets
        app_module._jobs = 0
        app_module._last_error = None
        if client is not None:
            client.close()
        if blocks is not None:
            blocks.close(verbose=False)
        engine.stop()
        for key, previous in old_env.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
