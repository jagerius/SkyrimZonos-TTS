"""Testy ładowania konfiguracji (E1.T2.M1): domyślne, YAML, env, ścieżki, ostrzeżenia."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from skyrimzonos import config as config_module
from skyrimzonos.config import PROJEKT_DIR, load_config


def _write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_load_without_file(tmp_path, monkeypatch):
    """(1) Bez pliku i bez env wracają domyślne wartości z DESIGN §8."""
    monkeypatch.setattr(config_module, "PROJEKT_DIR", tmp_path)  # brak config.yaml
    monkeypatch.chdir(tmp_path)  # "czysty katalog" — cwd nie ma znaczenia
    cfg = load_config(env={})
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 7864
    assert cfg.engine.url == "http://127.0.0.1:1919"
    assert cfg.engine.decoder == "full_mr"  # E4.U6.M1: pelny dekoder jako default
    assert cfg.engine.language_fallback == "en_us"
    assert cfg.engine.timeout_s == 120
    assert cfg.clone.samples_override is True
    assert cfg.clone.max_ref_seconds == 60
    assert cfg.speed.zac_device == "gpu"
    assert cfg.speed.zac_threads is None
    # E4.U9.M1: stability.laci domyślnie włączone, a para laci+CFG≠1 to 400
    # (R14) — loader zbija default Zyphry 1.5 do 1.0 (patrz test niżej).
    assert cfg.stability.laci is True  # E4.U9.M1: LACI jako default
    assert cfg.speed.speaker_cfg_scale == 1.0  # 1.5 zbite przez strażnika LACI
    assert cfg.speed.min_free_vram_gb == 4.0
    assert cfg.speed.heartbeat_minutes == 15
    assert cfg.text.strip_bracket_tags is True
    assert cfg.logging.level == "INFO"


def test_yaml_overrides_values(tmp_path):
    """(2) Sekcje w pliku nadpisują domyślne; nieobecna sekcja zostaje przy domyślnej."""
    path = _write_yaml(
        tmp_path,
        "server:\n  port: 8123\nengine:\n  decoder: full_mr\n  timeout_s: 30\n"
        "speed:\n  zac_threads: 4\n  min_free_vram_gb: 6.5\n",
    )
    cfg = load_config(path=str(path), env={})
    assert cfg.server.port == 8123
    assert cfg.server.host == "127.0.0.1"  # nieobecny klucz z sekcji = domyślny
    assert cfg.engine.decoder == "full_mr"
    assert cfg.engine.timeout_s == 30
    assert cfg.engine.url == "http://127.0.0.1:1919"
    assert cfg.speed.zac_threads == 4
    assert cfg.speed.min_free_vram_gb == 6.5
    assert cfg.text.strip_bracket_tags is True  # cała nieobecna sekcja = domyślna


def test_env_overrides_yaml(tmp_path):
    """(3) SZ_SERVER__PORT (przez parametr env, nie os.environ) wygrywa z plikiem."""
    path = _write_yaml(tmp_path, "server:\n  port: 8123\n")
    cfg = load_config(path=str(path), env={"SZ_SERVER__PORT": "7999"})
    assert cfg.server.port == 7999
    assert isinstance(cfg.server.port, int)


def test_env_type_conversion(tmp_path):
    """(4) Literały tekstowe z env konwertują się wg typu domyślnego pola."""
    path = _write_yaml(tmp_path, "clone:\n  samples_override: false\n")
    cfg = load_config(
        path=str(path),
        env={
            "SZ_CLONE__SAMPLES_OVERRIDE": "true",  # "true" → True
            "SZ_SERVER__PORT": "7999",  # "7999" → int
            "SZ_SPEED__MIN_FREE_VRAM_GB": "5.5",  # → float
            "SZ_ENGINE__TIMEOUT_S": "300",  # → int
        },
    )
    assert cfg.clone.samples_override is True
    assert cfg.server.port == 7999
    assert cfg.speed.min_free_vram_gb == 5.5
    assert cfg.engine.timeout_s == 300

    cfg_off = load_config(path=str(path), env={"SZ_TEXT__STRIP_BRACKET_TAGS": "false"})
    assert cfg_off.text.strip_bracket_tags is False


def test_relative_paths_resolve_under_projekt_dir(tmp_path):
    """(5) Ścieżki względne z pliku lądują jako bezwzględne pod PROJEKT_DIR."""
    path = _write_yaml(
        tmp_path,
        "clone:\n  samples_dir: moje/samply\nengine:\n  server_exe: eng\\tool.exe\n",
    )
    cfg = load_config(path=str(path), env={})
    samples = cfg.clone.samples_dir
    assert isinstance(samples, Path)
    assert samples == PROJEKT_DIR / "moje" / "samply"
    assert samples.is_absolute()
    assert cfg.engine.server_exe == PROJEKT_DIR / "eng" / "tool.exe"
    # ścieżka absolutna w pliku zostaje bez zmian
    absolut = tmp_path / "gotowe"
    abs_path = _write_yaml(tmp_path, f'clone:\n  cache_dir: "{absolut.as_posix()}"\n')
    cfg2 = load_config(path=str(abs_path), env={})
    assert cfg2.clone.cache_dir == absolut


def test_unknown_key_logs_warning_without_exception(tmp_path, caplog):
    """(6) Nieznany klucz/sekcja w pliku = ostrzeżenie w logu, brak wyjątku."""
    path = _write_yaml(
        tmp_path,
        "server:\n  portz: 1\nbaza_danych:\n  host: x\n",
    )
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.config"):
        cfg = load_config(path=str(path), env={})
    assert cfg.server.port == 7864  # domyślna, mimo śmieci w pliku
    messages = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("portz" in m for m in messages)
    assert any("baza_danych" in m for m in messages)


def test_sz_config_env_selects_file_and_explicit_missing_raises(tmp_path, monkeypatch):
    """Środowiskowa SZ_CONFIG wskazuje plik; jawna ścieżka bez pliku to błąd."""
    target = tmp_path / "inny.yaml"
    target.write_text("server:\n  port: 9000\nlogging:\n  level: DEBUG\n", encoding="utf-8")
    monkeypatch.setattr(config_module, "PROJEKT_DIR", tmp_path)
    cfg = load_config(env={"SZ_CONFIG": str(target)})
    assert cfg.server.port == 9000
    assert cfg.logging.level == "DEBUG"

    with pytest.raises(FileNotFoundError):
        load_config(path=str(tmp_path / "brak.yaml"), env={})


def test_example_yaml_matches_defaults():
    """config.example.yaml musi być 1:1 zgodny z domyślnymi wartościami.

    Świadomie NIE porównujemy przez ``load_config(env={})``: bez jawnej ścieżki
    loader czytałby lokalny, gitignorrowany ``config.yaml`` (np. pilota z
    ``parallel_requests: 2``) i test fałszywie padałby na maszynie deweloperskiej,
    choć na czystym clone/CI jest zielony. Defaulty budujemy wprost z dataclassów
    i stosujemy wyłącznie tę samą resolucję ścieżek co loader.
    """
    example = PROJEKT_DIR / "config.example.yaml"
    assert example.is_file()
    with_example = load_config(path=str(example), env={})

    expected = config_module.Config()
    config_module._resolve_paths(expected)  # identyczna resolucja PATH_FIELDS jak w load_config
    # E4.U9.M1: loader stosuje na pliku strażnika konfliktu LACI/CFG — czysty
    # default musi przejść dokładnie tę samą korektę, inaczej porównanie sekcji
    # ``speed`` byłoby niezgodne z definicji (1.5 vs zbite 1.0).
    config_module._enforce_laci_cfg_conflict(expected)
    for section in ("server", "engine", "clone", "speed", "stability", "text", "logging"):
        assert getattr(with_example, section) == getattr(expected, section), (
            f"config.example.yaml: sekcja {section} niezgodna z domyślnymi wartościami dataclassów"
        )


# ---- E4.U9.M1: strażnik konfliktu stability.laci × speed.speaker_cfg_scale ---


def test_laci_on_with_cfg_above_one_is_forced_to_one_with_warning(tmp_path, caplog):
    """Karta E4.U9.M1: laci=true + CFG 1.5 → JEDEN komunikat w logu i 1.0 w pamięci.

    Serwer (planner R14, plan.py ``check_laci``) odrzuca parę ``laci`` +
    CFG≠1 jako HTTP 400 — start nie może padać, więc loader naprawia konflikt
    sam: bez wyjątku, z ostrzeżeniem mówiącym jak wyłączyć strażnika.
    """
    path = _write_yaml(tmp_path, "speed:\n  speaker_cfg_scale: 1.5\n")
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.config"):
        cfg = load_config(path=str(path), env={})  # laci domyślnie true
    assert cfg.stability.laci is True
    assert cfg.speed.speaker_cfg_scale == 1.0  # wymuszone, bez wyjątku
    messages = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert sum("stability.laci" in m and "speaker_cfg_scale" in m for m in messages) == 1
    assert any("stability.laci: false" in m for m in messages)  # komunikat podaje wyłącznik


def test_laci_off_keeps_cfg_above_one(tmp_path, caplog):
    """laci=false (chcesz CFG) → CFG 1.5 zostaje nietknięty i zero ostrzeżeń."""
    path = _write_yaml(tmp_path, "stability:\n  laci: false\nspeed:\n  speaker_cfg_scale: 1.5\n")
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.config"):
        cfg = load_config(path=str(path), env={})
    assert cfg.stability.laci is False
    assert cfg.speed.speaker_cfg_scale == 1.5
    assert not [rec for rec in caplog.records if rec.levelno == logging.WARNING and "laci" in rec.getMessage()]


def test_laci_on_with_cfg_at_one_is_silent(tmp_path, caplog):
    """CFG ≤ 1.0 to nie konflikt — strażnik milczy (zero ostrzeżeń)."""
    path = _write_yaml(tmp_path, "speed:\n  speaker_cfg_scale: 1.0\n")
    with caplog.at_level(logging.WARNING, logger="skyrimzonos.config"):
        cfg = load_config(path=str(path), env={})
    assert cfg.stability.laci is True
    assert cfg.speed.speaker_cfg_scale == 1.0
    assert not [rec for rec in caplog.records if rec.levelno == logging.WARNING and "laci" in rec.getMessage()]
