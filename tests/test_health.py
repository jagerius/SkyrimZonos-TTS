"""Tests for /health, route order, static-path allow-list and logging setup (E1.T3.M2).

The whole surface is exercised through ``fastapi.testclient.TestClient`` on the
app object produced by ``build_app()`` — no real launch and no engine: the
module ``READY`` flag and the engine probe are monkeypatched (Windows firewall
makes loopback refusals unreliable, so probes are never hit for real).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import cast

import httpx
import gradio as gr
import pytest
from fastapi.testclient import TestClient

from skyrimzonos import app as app_module
from skyrimzonos import logging_setup
from skyrimzonos.config import Config


@pytest.fixture()
def client(monkeypatch):
    """TestClient over a fresh built app with /health attached and clean state.

    ``READY`` starts False and the probe is stubbed, so every test sees the
    deterministic pre-launch view of the endpoint.
    """
    monkeypatch.setattr(app_module, "READY", False)
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)
    monkeypatch.setattr(app_module, "probe_engine_health", lambda url: "unreachable")
    blocks = app_module.build_app()
    app_module.attach_health(blocks, Config())
    return TestClient(blocks.app)


def test_health_reports_loading_with_503_before_ready(client):
    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "loading"
    assert body["engine"] == "http://127.0.0.1:1919"
    assert body["engine_health"] == "unreachable"
    assert body["port"] == 7864
    assert body["jobs"] == 0
    assert body["last_error"] is None


def test_health_returns_200_ok_once_ready(client, monkeypatch):
    monkeypatch.setattr(app_module, "READY", True)
    monkeypatch.setattr(app_module, "_jobs", 2)
    monkeypatch.setattr(app_module, "_last_error", "engine 500 on job_7")

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["jobs"] == 2
    assert body["last_error"] == "engine 500 on job_7"


def test_health_route_sits_at_index_zero_before_gradio_routes(client):
    routes = client.app.router.routes

    assert routes[0].path == "/health"
    assert "GET" in routes[0].methods
    # The insertion must precede *every* pre-existing Gradio route.
    health_index = next(i for i, r in enumerate(routes) if getattr(r, "path", None) == "/health")
    assert health_index == 0
    assert len(routes) > 1


def test_gradio_temp_dir_set_at_import():
    assert os.environ.get("GRADIO_TEMP_DIR") == "cache/gradio_tmp"


def test_probe_engine_health_ok_on_http_success(monkeypatch):
    def fake_get(url, **kwargs):
        assert url == "http://127.0.0.1:1919/v2/health"
        assert kwargs["timeout"] == app_module.ENGINE_PROBE_TIMEOUT_S
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)

    assert app_module.probe_engine_health("http://127.0.0.1:1919/") == "ok"


def test_probe_engine_health_unreachable_on_error(monkeypatch):
    def fake_get(url, **kwargs):
        raise httpx.ConnectError("connection refused", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)

    assert app_module.probe_engine_health("http://127.0.0.1:1919") == "unreachable"


def test_configure_static_paths_env_is_comma_separated_without_quotes(monkeypatch):
    recorded: dict[str, object] = {}
    monkeypatch.setattr(
        app_module.gr,
        "set_static_paths",
        lambda paths: recorded.update(paths=paths),
    )
    monkeypatch.setenv("GRADIO_ALLOWED_PATHS", "")

    paths = app_module.configure_static_paths(Config())

    assert recorded["paths"] == paths
    assert len(paths) == 4
    assert [Path(p).name for p in paths] == ["assets", "output", "samples", "embeddings"]
    assert all(Path(p).is_absolute() for p in paths)
    env_value = os.environ["GRADIO_ALLOWED_PATHS"]
    assert env_value == ",".join(paths)
    assert '"' not in env_value and "'" not in env_value


def test_run_warmup_hook_is_declared_for_e3_replacement():
    import inspect

    assert list(inspect.signature(app_module.run_warmup).parameters) == ["blocks", "cfg"]
    assert app_module.run_warmup(cast(gr.Blocks, None), Config()) is None  # E1: no-op


def test_configure_logging_creates_rotating_log_file(tmp_path):
    """The handler is lazy: the file appears only once configure_logging runs."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    try:
        cfg = Config()
        cfg.logging.dir = tmp_path / "logs"
        cfg.logging.level = "INFO"

        logger = logging_setup.configure_logging(cfg)
        logger.warning("health-log-marker")

        log_file = tmp_path / "logs" / logging_setup.LOG_FILENAME
        assert log_file.is_file()
        line = log_file.read_text(encoding="utf-8").splitlines()[-1]
        assert "health-log-marker" in line
        assert "skyrimzonos" in line  # module name present in the format

        # Idempotence: a second call must not duplicate each record.
        logging_setup.configure_logging(cfg)
        logger.warning("second-marker")
        lines = log_file.read_text(encoding="utf-8").splitlines()
        assert sum("health-log-marker" in entry for entry in lines) == 1
        assert sum("second-marker" in entry for entry in lines) == 1
    finally:
        for handler in list(root.handlers):
            if handler not in saved_handlers:
                root.removeHandler(handler)
                handler.close()
        for handler in saved_handlers:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(saved_level)


def test_job_note_helpers_track_counter_and_last_error(monkeypatch):
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)

    app_module.note_job_started()
    app_module.note_job_started()
    app_module.note_job_finished(error="engine 503")
    assert app_module._jobs == 1
    assert app_module._last_error == "engine 503"

    app_module.note_job_finished()
    assert app_module._jobs == 0
    assert app_module._last_error is None

    app_module.note_job_finished()  # more finishes than starts must not go negative
    assert app_module._jobs == 0
