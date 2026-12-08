"""Normalizacja kodu języka ze slotu 2 i dozwolony zbiór z capabilities (E2.T3.M1).

SkyrimNet bywa wysyła " EN-us ", "en" albo "pl-PL", a serwer ZONOS3 ggml
akceptuje wyłącznie własne kody (``en_us``, ``en_gb``, ``pl``): surowy ``en``
dostaje HTTP 400. Dlatego najpierw mapa szczegółowa na CAŁEJ wartości
(po ``strip().lower()``) PRZED cięciem po ``-``/``_`` — "en-GB" musi trafić w
``en_gb``, bo po cięciu zostałoby "en", a to po mapie ``en_us`` (pułapka z planu).
Wartości spoza mapy dostają regułę ogólną: pierwszy segment po ``-``/``_``.

Dozwolone kody czytamy z ``GET /v2/capabilities`` (pole
:data:`CAPABILITIES_FIELD`); odpowiedź jest buforowana na poziomie modułu, a
``reload()`` rzuca bufor w stan pusty (kontrakt testów). Serwer martwy lub
pole nieobecne → :data:`DEFAULT_ALLOWED_LANGUAGES` z ostrzeżeniem i BEZ cache
(kolejna próba może się udać).
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import AbstractSet, Any, Protocol

from .engine import EngineError

logger = logging.getLogger(__name__)

#: Zbiór używany, gdy capabilities są niedostępne (karta E2.T3.M1, sekcja Uwaga).
DEFAULT_ALLOWED_LANGUAGES = frozenset({"pl", "en_us", "en_gb"})

#: Pole odpowiedzi ``GET /v2/capabilities`` z listą kodów języków serwera.
CAPABILITIES_FIELD = "text_norm_languages"

#: Podciąg ``detail`` serwera oznaczający odrzucony kod języka (E2.T3.M1 retry).
LANGUAGE_ERROR_MARKER = "language"

#: Mapa szczegółowa (klucze już po ``strip().lower()``) stosowana PRZED cięciem
#: po separatorach: "en-GB"→en_gb, a nie "en"→en_us (patrz docstring modułu).
LANGUAGE_MAP = {
    "en": "en_us",
    "en-us": "en_us",
    "en_us": "en_us",
    "en-gb": "en_gb",
    "en_gb": "en_gb",
    "pl": "pl",
    "pl-pl": "pl",
    "pl_pl": "pl",
}

#: Separatery regionu w kodzie BCP-47 (w praktyce "de-AT", "zh_hans").
_SEGMENT_SPLIT_RE = re.compile(r"[-_]")

#: Modułowy cache dozwolonych kodów; ``None`` = jeszcze nie pobrano (lub reload).
_allowed_cache: frozenset[str] | None = None


class LanguageCapable(Protocol):
    """Kontrakt klienta używany przez :func:`allowed_languages` (produkcyjnie EngineClient)."""

    def capabilities(self) -> dict[str, Any]: ...


def reload() -> None:
    """Zapomnij bufor dozwolonych kodów; następne użycie pobierze je ponownie."""
    global _allowed_cache
    _allowed_cache = None


def allowed_languages(client: LanguageCapable) -> frozenset[str]:
    """Zwróć dozwolone kody języków: cache modułowy albo ``GET /v2/capabilities``.

    Args:
        client: obiekt z ``capabilities()`` (produkcyjnie :class:`EngineClient`).

    Returns:
        Zbiór z serwera (małe litery) przy udanym pobraniu — potem z cache;
        :data:`DEFAULT_ALLOWED_LANGUAGES` z ostrzeżeniem, gdy serwer milczy
        albo nie podał pola (ta ścieżka NIE jest buforowana).
    """
    global _allowed_cache
    if _allowed_cache is not None:
        return _allowed_cache
    try:
        caps = client.capabilities()
    except (EngineError, ValueError) as exc:
        # Martwy silnik nie wolno burzyć slotu języka — degradujemy z WARNING
        # i zostawiamy cache pusty, żeby następne żądanie mogło się udać.
        logger.warning(
            "capabilities jezykow nie dostepne (%s) — uzywam domyslnych %s",
            exc,
            sorted(DEFAULT_ALLOWED_LANGUAGES),
        )
        return DEFAULT_ALLOWED_LANGUAGES
    fetched = _normalize_codes(
        caps.get(CAPABILITIES_FIELD) if isinstance(caps, dict) else None
    )
    if fetched is None:
        logger.warning(
            "capabilities bez pola %s — uzywam domyslnych %s",
            CAPABILITIES_FIELD,
            sorted(DEFAULT_ALLOWED_LANGUAGES),
        )
        return DEFAULT_ALLOWED_LANGUAGES
    _allowed_cache = fetched
    logger.info("dozwolone jezyki z capabilities: %s", sorted(fetched))
    return fetched


def normalize_language(raw: str | None, allowed: AbstractSet[str], fallback: str) -> str:
    """Znormalizuj kod języka ze slotu 2 do kodu serwera; nigdy nie zwracaj surowca.

    Kolejność (plan E2.T3.M1): ``None``/pusty/blank → ``fallback`` bez ostrzeżenia;
    ``strip().lower()`` → :data:`LANGUAGE_MAP` na całej wartości (PRZED cięciem);
    bez trafienia → pierwszy segment po ``-``/``_``; wynik ∈ ``allowed`` → zwróć,
    poza ``allowed`` → ``fallback`` z WARNING (slot 2 bywa "EN-us " — stąd strip).

    Raises:
        żadne — funkcja jest totalna; błędne wejście zawsze kończy się fallbackiem.
    """
    if raw is None:
        return fallback
    candidate = raw.strip().lower()
    if not candidate:
        return fallback
    mapped = LANGUAGE_MAP.get(candidate)
    if mapped is not None:
        candidate = mapped
    else:
        candidate = _SEGMENT_SPLIT_RE.split(candidate, maxsplit=1)[0]
    if candidate in allowed:
        return candidate
    logger.warning(
        "jezyk %r znormalizowany do %r jest poza dozwolonymi %s — fallback %r",
        raw,
        candidate,
        sorted(allowed),
        fallback,
    )
    return fallback


def is_language_error(exc: EngineError) -> bool:
    """True, gdy ``detail`` serwera zgłasza odrzucony kod języka (wielkość liter bez znaczenia).

    Wzorzec jak :func:`skyrimzonos.voices.is_unknown_speaker_error`: sprawdzamy
    wyłącznie ``detail`` — tylko on cytuje kod odrzucony przez serwer.
    """
    detail = exc.detail or ""
    return LANGUAGE_ERROR_MARKER in detail.lower()


def _normalize_codes(values: object) -> frozenset[str] | None:
    """Zamień listę kodów z capabilities na zbiór małych liter; ``None`` = bezużyteczna."""
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes)):
        return None
    codes = {
        str(value).strip().lower()
        for value in values
        if isinstance(value, str) and str(value).strip()
    }
    return frozenset(codes) if codes else None
