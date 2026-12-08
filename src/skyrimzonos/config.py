"""Loader konfiguracji SkyrimZonos (schemat 1:1 wg DESIGN.md §8).

API: :func:`load_config` zwraca zagnieżdżone dataclassy :class:`Config`.
Kolejność nadpisań: domyślne ← plik YAML ← zmienne środowiskowe
``SZ_<SEKCJA>__<KLUCZ>`` (dwukresek, bo kropka jest nielegalna w env Windows;
nazwa sekcji/klucza po konwersji na małe litery).

Lokalizacja pliku (gdy ``path`` to ``None``): zmienna środowiskowa ``SZ_CONFIG``,
potem ``config.yaml`` w katalogu projektu; plik domyślny jest pomijany, gdy nie
istnieje, a ścieżka podana wprost musi istnieć. Nieznane sekcje/klucze w pliku
są logowane jako ostrzeżenie (brak wyjątku). Ścieżki względne pól z
:data:`PATH_FIELDS` są resolwowane względem :data:`PROJEKT_DIR`.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

PROJEKT_DIR = Path(__file__).resolve().parents[2]

ENV_PREFIX = "SZ_"
ENV_SECTION_SEP = "__"
ENV_CONFIG_VAR = "SZ_CONFIG"
DEFAULT_FILENAME = "config.yaml"

_TRUE_LITERALS = frozenset({"true", "1", "yes", "on"})
_FALSE_LITERALS = frozenset({"false", "0", "no", "off"})
_NULL_LITERALS = frozenset({"", "none", "null"})

# Pola tekstowe interpretowane jako ścieżki (wgrywana wartość: ścieżka względna
# do PROJEKT_DIR albo absolutna) i zwracane jako bezwzględny `pathlib.Path`.
PATH_FIELDS = frozenset(
    {
        ("engine", "server_exe"),
        ("engine", "spk_cli"),
        ("engine", "voices_dir"),
        ("clone", "cache_dir"),
        ("clone", "samples_dir"),
        ("logging", "dir"),
    }
)


@dataclass
class ServerConfig:
    """Wrapper Gradio nasłuchuje tylko na loopback (DESIGN §11)."""

    host: str = "127.0.0.1"
    port: int = 7864


@dataclass
class EngineConfig:
    """Serwer zonos3.cpp ggml i enkoder klonów (ścieżki: docs/spike-00-podsumowanie.md)."""

    url: str = "http://127.0.0.1:1919"
    server_exe: str | Path = "engine/servers/ggml/build-cuda/Release/zonos3-server.exe"
    spk_cli: str | Path = "engine/servers/ggml/build-cuda/Release/spk-encoder-cli.exe"
    voices_dir: str | Path = "voices"
    #: Dekoder żądany w ciałach /v2/generate. E4.U6.M1: default to pelny
    #: ``full_mr`` (gguf/zac.gguf); gdy serwer go nie wystawia (plik nie
    #: ściągnięty), wrapper degraduje do keep2_plain przy starcie (app.py).
    decoder: str = "full_mr"
    language_fallback: str = "en_us"
    timeout_s: int = 120


@dataclass
class CloneConfig:
    """Cache embeddingów głosu i katalogi próbek."""

    cache_dir: str | Path = "cache/embeddings"
    samples_dir: str | Path = "samples"
    samples_override: bool = True
    max_ref_seconds: int = 60


@dataclass
class SpeedConfig:
    """Parametry wydajnościowe ścieżki gorącej (progi VRAM waliduje E3)."""

    zac_device: str = "gpu"
    zac_threads: int | None = None
    parallel_requests: int = 1
    min_free_vram_gb: float = 4.0
    priority: str = "high"
    heartbeat_minutes: int = 15
    output_keep_hours: int = 6
    #: Reference CFG serwera (openapi: number ≥ 0, default HTTP 1.0 = wyłączony).
    #: E4.U6.M1: oficjalny default Zyphry dla embeddingu to 1.5; zakres
    #: walidowany 0..3 (app.validate_speed_config); < 1.0 = "wyłączone" —
    #: pola nie wysyłamy w żądaniu.
    speaker_cfg_scale: float = 1.5


@dataclass
class TextConfig:
    """Przygotowanie tekstu kwestii przed żądaniem do silnika."""

    strip_bracket_tags: bool = True


@dataclass
class StabilityConfig:
    """Strażnik jakości toru mowy (E4.U9.M1, raport docs/dok-laci-raport.md)."""

    #: LACI (Localized Attention-Constrained Inference) — naprawia ogon-bełkot
    #: i zapętlenie kwestii (przy ``speaker_mode: embedding`` stop prob ≈0,02).
    #: Reguła R14 serwera wyklucza go z reference CFG (para ``laci`` + CFG≠1 to
    #: HTTP 400), więc domyślnie LACI on + CFG off; ``false`` przywraca CFG z
    #: ``speed.speaker_cfg_scale``. Żądania z ``laci`` idą tylko dla języków,
    #: które serwer wystawił w ``GET /v2/capabilities`` (brak = degradacja).
    laci: bool = True


@dataclass
class LoggingConfig:
    """Logi aplikacji (skyrimzonos.log + status.json, DESIGN §10)."""

    dir: str | Path = "logs"
    level: str = "INFO"


@dataclass
class Config:
    """Pełna konfiguracja aplikacji; sekcje wg DESIGN.md §8."""

    server: ServerConfig = field(default_factory=ServerConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    clone: CloneConfig = field(default_factory=CloneConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    stability: StabilityConfig = field(default_factory=StabilityConfig)
    text: TextConfig = field(default_factory=TextConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _schema() -> dict[str, dict[str, type]]:
    """Mapa sekcja → (klucz → typ domyślny), wywiedziona z dataclassów."""
    return {
        section.__name__.removesuffix("Config").lower(): {f.name: type(f.default) for f in fields(section)}
        for section in (
            ServerConfig,
            EngineConfig,
            CloneConfig,
            SpeedConfig,
            StabilityConfig,
            TextConfig,
            LoggingConfig,
        )
    }


def _coerce(value: Any, target_type: type, name: str) -> Any:
    """Konwertuje wartość na typ pola wg typu domyślnego (int/float/bool/str/null).

    Środowisko daje wyłącznie tekst, więc akceptujemy też literały: ``"7999"``→int,
    ``"true"``→True. Dla domyślnej ``None`` (np. ``zac_threads``) pusty/``none``
    zostaje ``None``, a liczba tekstowa jest int/float, w razie potrzeby ``str``.
    Wyjątek :class:`ValueError` z nazwą klucza, gdy wartość jest bezsensowna.
    """
    if target_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in _TRUE_LITERALS:
                return True
            if low in _FALSE_LITERALS:
                return False
        raise ValueError(f"konfiguracja {name}: nie jest wartością logiczną: {value!r}")
    if target_type is int:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(f"konfiguracja {name}: oczekiwano liczby całkowitej, jest {value!r}")
        try:
            return int(value.strip() if isinstance(value, str) else value)
        except ValueError as exc:
            raise ValueError(f"konfiguracja {name}: oczekiwano liczby całkowitej, jest {value!r}") from exc
    if target_type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"konfiguracja {name}: oczekiwano liczby, jest {value!r}")
        try:
            return float(value.strip() if isinstance(value, str) else value)
        except ValueError as exc:
            raise ValueError(f"konfiguracja {name}: oczekiwano liczby, jest {value!r}") from exc
    if target_type is str:
        if isinstance(value, str):
            return value
        if value is None or isinstance(value, (int, float, bool)):
            return str(value)
        raise ValueError(f"konfiguracja {name}: oczekiwano tekstu, jest {value!r}")
    if target_type is type(None):
        if value is None or (isinstance(value, str) and value.strip().lower() in _NULL_LITERALS):
            return None
        text = value.strip() if isinstance(value, str) else value
        if isinstance(text, (bool, int, float)):
            return text  # YAML już podał typ (np. zac_threads: 4)
        if isinstance(text, str):
            try:
                return int(text)
            except ValueError:
                try:
                    return float(text)
                except ValueError:
                    return text
        raise ValueError(f"konfiguracja {name}: brak wartości domyślnej do przekonwertowania: {value!r}")
    raise ValueError(f"konfiguracja {name}: nieznany typ docelowy {target_type!r}")


def _apply_value(cfg: Config, schema: dict[str, dict[str, type]], section: str, key: str, value: Any, origin: str) -> None:
    """Ustawia jedno pole po konwersji typu; nieznane sekcje/klucze tylko ostrzegają."""
    if section not in schema:
        logger.warning("konfiguracja (%s): nieznana sekcja %r — pominięto", origin, section)
        return
    if key not in schema[section]:
        logger.warning("konfiguracja (%s): nieznany klucz %s.%s — pominięto", origin, section, key)
        return
    section_cfg = getattr(cfg, section)
    setattr(section_cfg, key, _coerce(value, schema[section][key], f"{section}.{key}"))


def _resolve_paths(cfg: Config) -> None:
    """Ścieżki względne z configu zamienia na bezwzględne pod PROJEKT_DIR."""
    for section, key in PATH_FIELDS:
        section_cfg = getattr(cfg, section)
        raw = getattr(section_cfg, key)
        path = raw if isinstance(raw, Path) else Path(str(raw))
        if not path.is_absolute():
            path = PROJEKT_DIR / path
        setattr(section_cfg, key, path)


def _load_file_values(path: Path) -> Mapping[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"plik konfiguracji nie istnieje: {path}") from exc
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(f"plik konfiguracji {path} musi zawierać mapę sekcji YAML")
    return data


def _env_overlays(env: Mapping[str, str]) -> list[tuple[str, str, str]]:
    """Rozbiera zmienne SZ_<SEKCJA>__<KLUCZ> na (sekcja, klucz, wartość) w małych literach."""
    overlays: list[tuple[str, str, str]] = []
    for name, value in env.items():
        if not name.startswith(ENV_PREFIX) or name == ENV_CONFIG_VAR:
            continue
        remainder = name[len(ENV_PREFIX):]
        if ENV_SECTION_SEP not in remainder:
            continue  # nie para sekcja/klucz (np. SZ_COŚ) — ignorujemy
        section, _, key = remainder.partition(ENV_SECTION_SEP)
        if not section or not key:
            logger.warning("konfiguracja (env): nieprawidłowa nazwa %r — pominięto", name)
            continue
        overlays.append((section.lower(), key.lower(), value))
    return overlays


def _enforce_laci_cfg_conflict(cfg: Config) -> None:
    """R14 (E4.U9.M1): ``stability.laci: true`` wyklucza reference CFG ≠ 1.

    Żądanie z parą ``laci`` + ``speaker_cfg_scale ≠ 1`` dostaje od serwera
    HTTP 400 („LACI needs speaker_cfg_scale = controls_cfg_scale = 1”), więc
    przy konflikcie ZBIJAMY skalę do 1.0 w pamięci i logujemy JEDEN komunikat
    ostrzegawczy — bez wyjątku (start nie pada, użytkownik widzi wybór w logu).
    """
    if cfg.stability.laci and cfg.speed.speaker_cfg_scale > 1.0:
        logger.warning(
            "konfiguracja: stability.laci=true wyklucza speed.speaker_cfg_scale=%s "
            "(serwer odrzuca pare laci+CFG jako HTTP 400) — wymuszam 1.0; "
            "chcesz CFG, ustaw stability.laci: false",
            cfg.speed.speaker_cfg_scale,
        )
        cfg.speed.speaker_cfg_scale = 1.0


def load_config(path: str | None = None, env: Mapping[str, str] | None = None) -> Config:
    """Czyta konfigurację: domyślne ← plik YAML ← nadpisania ``SZ_<SEKCJA>__<KLUCZ>``.

    Args:
        path: ścieżka pliku YAML; gdy ``None`` — ``env["SZ_CONFIG"]``, potem
            ``config.yaml`` w :data:`PROJEKT_DIR` (pomijany, gdy nie istnieje).
            Ścieżka podana wprost musi istnieć (FileNotFoundError).
        env: mapowalne środowisko; domyślnie ``os.environ``.

    Returns:
        Wypełniony :class:`Config` ze ścieżkami z :data:`PATH_FIELDS`
        przekonwertowanymi do bezwzględnych :class:`~pathlib.Path`.

    Raises:
        FileNotFoundError: wskazany plik nie istnieje.
        ValueError: plik nie jest mapą albo wartość nie daje się przekonwertować.
    """
    if env is None:
        env = os.environ

    cfg = Config()
    schema = _schema()

    config_path: Path | None
    if path is not None:
        config_path = Path(path)
    elif env.get(ENV_CONFIG_VAR):
        config_path = Path(str(env[ENV_CONFIG_VAR]))
    elif (PROJEKT_DIR / DEFAULT_FILENAME).is_file():
        config_path = PROJEKT_DIR / DEFAULT_FILENAME
    else:
        config_path = None

    if config_path is not None:
        for section, values in _load_file_values(config_path).items():
            if not isinstance(values, Mapping):
                logger.warning("konfiguracja (plik): sekcja %r nie jest mapą — pominięto", section)
                continue
            for key, value in values.items():
                _apply_value(cfg, schema, str(section), str(key), value, str(config_path))

    for section, key, value in _env_overlays(env):
        _apply_value(cfg, schema, section, key, value, "env")

    _resolve_paths(cfg)
    _enforce_laci_cfg_conflict(cfg)
    return cfg
