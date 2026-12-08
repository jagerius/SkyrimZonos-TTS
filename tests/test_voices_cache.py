"""Tests for EmbeddingCache (E2.T2.M1) against the stub spk-encoder CLI.

The real ``spk-encoder-cli.exe`` is never invoked here (card note): every
CLI touch goes through ``tests/stub_spk_cli.py`` launched via
``sys.executable``, which records each invocation in ``STUB_SPK_COUNTER``
so the tests can assert exactly how often the encoder ran.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

import stub_spk_cli
from skyrimzonos.config import Config
from skyrimzonos.voices import EmbeddingCache

STUB_PATH = Path(__file__).resolve().parent / "stub_spk_cli.py"


@pytest.fixture
def stub_prefix(monkeypatch, tmp_path) -> list[str]:
    """argv prefix for the stub plus the call counter wired through env."""
    counter = tmp_path / "stub_calls.log"
    monkeypatch.setenv("STUB_SPK_COUNTER", str(counter))
    return [sys.executable, str(STUB_PATH)]


@pytest.fixture
def clip(tmp_path) -> Path:
    """A small fake reference clip; only its raw bytes matter (the stub hashes)."""
    path = tmp_path / "ref.bin"
    path.write_bytes(b"skyrim-zonos-fake-clip-" + bytes(range(64)))
    return path


def make_cache(tmp_path: Path, spk_cli: list[str], **kwargs) -> EmbeddingCache:
    cfg = Config()
    cfg.clone.cache_dir = tmp_path / "embeddings"
    return EmbeddingCache(cfg, spk_cli, **kwargs)


def stub_calls(tmp_path: Path) -> int:
    log = tmp_path / "stub_calls.log"
    if not log.is_file():
        return 0
    return len(log.read_text(encoding="utf-8").splitlines())


def test_key_is_sha256_of_raw_bytes(tmp_path, stub_prefix, clip) -> None:
    cache = make_cache(tmp_path, stub_prefix)
    expected = hashlib.sha256(clip.read_bytes()).hexdigest()
    assert cache.key_for(clip) == expected
    assert cache.sidecar_path(clip) == cache.cache_dir / f"{expected}.npy"


def test_miss_computes_once_then_hits_without_cli(tmp_path, stub_prefix, clip) -> None:
    cache = make_cache(tmp_path, stub_prefix)

    data, sha = cache.ensure(clip)

    assert sha == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert data is not None
    # deterministic vector of the stub — proves the CLI produced this cache entry
    assert data == stub_spk_cli.embedding_bytes(clip.read_bytes())
    sidecar = cache.cache_dir / f"{sha}.npy"
    assert sidecar.is_file()
    assert sidecar.read_bytes() == data
    assert stub_calls(tmp_path) == 1
    # the CLI temp file never survives ensure()
    assert sorted(p.name for p in cache.cache_dir.iterdir()) == [f"{sha}.npy"]

    again, sha2 = cache.ensure(clip)
    assert (again, sha2) == (data, sha)
    assert stub_calls(tmp_path) == 1  # second ensure: pure disk hit, CLI untouched
    assert cache.get(clip) == data


def test_corrupt_sidecar_dropped_and_recomputed_once(tmp_path, stub_prefix, clip) -> None:
    cache = make_cache(tmp_path, stub_prefix)
    data, sha = cache.ensure(clip)
    assert stub_calls(tmp_path) == 1
    sidecar = cache.cache_dir / f"{sha}.npy"

    with sidecar.open("ab") as handle:
        handle.write(b"garbage appended")

    assert cache.get(clip) is None  # invalid sidecar reads as a miss...
    assert not sidecar.exists()  # ...and is removed, not silently served
    assert stub_calls(tmp_path) == 1  # get() never shells out

    repaired, sha2 = cache.ensure(clip)  # recomputed — exactly one more CLI run
    assert (repaired, sha2) == (data, sha)
    assert stub_calls(tmp_path) == 2


def test_cli_failure_returns_none(tmp_path, stub_prefix, clip, monkeypatch) -> None:
    monkeypatch.setenv("STUB_SPK_FAIL", "1")
    cache = make_cache(tmp_path, stub_prefix)

    data, sha = cache.ensure(clip)

    assert (data, sha) == (None, hashlib.sha256(clip.read_bytes()).hexdigest())
    assert cache.get(clip) is None
    assert not (cache.cache_dir / f"{sha}.npy").exists()
    assert stub_calls(tmp_path) == 1


def test_cli_timeout_returns_none(tmp_path, stub_prefix, clip, monkeypatch) -> None:
    monkeypatch.setenv("STUB_SPK_SLEEP", "5")
    cache = make_cache(tmp_path, stub_prefix, cli_timeout_s=0.5)

    data, sha = cache.ensure(clip)

    assert data is None
    assert sha == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert stub_calls(tmp_path) == 1


def test_cli_zero_exit_with_junk_output_returns_none(tmp_path, stub_prefix, clip, monkeypatch) -> None:
    monkeypatch.setenv("STUB_SPK_JUNK", "1")
    cache = make_cache(tmp_path, stub_prefix)

    data, sha = cache.ensure(clip)

    assert data is None
    assert sha == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert not (cache.cache_dir / f"{sha}.npy").exists()
    assert stub_calls(tmp_path) == 1


def test_cli_missing_executable_returns_none(tmp_path, clip) -> None:
    cache = make_cache(tmp_path, [sys.executable, str(tmp_path / "no-such-stub.py")])

    data, sha = cache.ensure(clip)

    assert data is None
    assert sha == hashlib.sha256(clip.read_bytes()).hexdigest()


def test_put_get_roundtrip_rejects_garbage(tmp_path, stub_prefix, clip) -> None:
    cache = make_cache(tmp_path, stub_prefix)
    payload = stub_spk_cli.embedding_bytes(b"hand-fed-embedding")

    assert cache.put(clip, payload) == payload
    assert cache.get(clip) == payload

    assert cache.put(clip, b"definitely not npy") is None
    assert cache.get(clip) is None  # stale sidecar removed by the refused put

    wrong_shape = stub_spk_cli.embedding_bytes(b"x").replace(
        b"'shape': (192,)", b"'shape': (96,)"
    )
    assert cache.put(clip, wrong_shape) is None
