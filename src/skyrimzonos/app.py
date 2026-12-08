"""Gradio front-end for SkyrimZonos (ZONOS3-Mini behind the Zonos API).

Milestones covered here (E1.T3.M1/M2, E1.T4.M3): the frozen 29-slot input
table, the MVP ``generate_audio`` path (slots → EngineClient → chunked pcm →
WAV under ``output/``, engine failures collapsing to ``(None, seed)`` plus
``last_error``), the ``/health`` route inserted at index 0 of the FastAPI
router (higgs3 wrapper pattern) behind a module-wide ``READY`` flag, and the
process entry point ``main()``: file logging, warm-up hook, launch,
static-path allow-list. The literal ``"ping"`` probe is answered from disk
(``ping.py``, E1.T5.M1). Cloning and SSE land in E2/E1.T6 — importing this
module never starts a server.

The handler contract mirrors the original Zonos app: two outputs
(audio file path, echoed seed) and ``api_name="generate_audio"`` so
SkyrimNet can call ``/gradio_api/call/generate_audio`` (required in Gradio 5).
"""

from __future__ import annotations

import atexit
import base64
import logging
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

# Gradio 5 reads GRADIO_TEMP_DIR at import time (its upload cache is built
# from it), so this must happen before the gradio import below. Follows the
# original SkyrimNet-Zonos.py:272-279, except our GRADIO_ALLOWED_PATHS entries
# are comma-separated *without* quotes — gradio 5.38.2 splits on "," and only
# strips whitespace (blocks.py:2651-2654), so the original's quotes would end
# up inside the paths. E1.T6 re-checks this with a real file download.
GRADIO_TEMP_DIR = "cache/gradio_tmp"
os.environ["GRADIO_TEMP_DIR"] = GRADIO_TEMP_DIR

import gradio as gr
import httpx
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from . import slots
from . import status as status_module
from . import textprep
from .audio_io import DEFAULT_SAMPLE_RATE, WavWriter
from .config import PROJEKT_DIR, Config, load_config
from .engine import EngineClient, EngineError, normalize_seed, request_frame_budget
from .language import allowed_languages, is_language_error, normalize_language
from .ping import SILENCE_PATH, is_ping
from .resources import assert_free_vram, raise_priority, write_pid
from .voices import (
    EmbeddingCache,
    VoiceResolver,
    is_unknown_speaker_error,
    resolve_upload,
)

logger = logging.getLogger(__name__)

#: Seed used when the client sends a missing or unparsable seed slot.
DEFAULT_SEED = 123

#: Position of the "Seed" component in slots.api_inputs() (frozen contract).
SEED_SLOT_INDEX = 26

#: Frozen positions of the generation inputs used by ``generate_audio``.
TEXT_SLOT_INDEX = 1
LANGUAGE_SLOT_INDEX = 2
SPEAKER_SLOT_INDEX = 3

#: Directory (project-root relative, served read-only per DESIGN §11) that
#: holds generated audio named ``job_<seed>_<ms>.wav`` (never contains spaces).
OUTPUT_DIRNAME = "output"

#: Response header carrying the pcm sample rate (EngineClient.generate).
SAMPLE_RATE_HEADER = "x-audio-sample-rate"

#: Module-wide readiness flag. ``main()`` sets it once the port is bound;
#: tests/monkeypatch flip it directly (same shape as higgs3's ``READY``).
READY: bool = False

#: One-probe timeout for the engine check inside /health — the endpoint must
#: answer quickly even while the ggml server is down (higgs3 used 0.3 s).
ENGINE_PROBE_TIMEOUT_S = 0.3

#: Project-root directories that may be served read-only (DESIGN §11);
#: ``samples``/embedding cache come from config.clone, so they are not listed.
_SERVED_ROOT_DIRS = ("assets", "output")

#: Enum accepted by Gradio's queue for ``speed.parallel_requests`` (E3.T1.M1;
#: the loader has no enum concept, so the app validates at startup instead).
VALID_PARALLEL_REQUESTS = (1, 2)

#: Enum accepted by the ggml server for ``speed.zac_device`` (server flag —
#: validated here, never forwarded to the wrapper's client, per E3 card).
VALID_ZAC_DEVICES = ("gpu", "cpu")

#: Warm-up budget for the one dummy sentence before the port binds (card).
WARMUP_TIMEOUT_S = 60.0

#: Env knob: ``1`` skips warm-up entirely (tests and dev boxes with a cold
#: or absent engine); read by :func:`run_warmup` at call time.
SKIP_WARMUP_ENV = "SZ_SKIP_WARMUP"

#: The one sentence warm-up speaks; content is irrelevant, the decoder is not.
WARMUP_TEXT = "To jest kwestia rozgrzewajaca dekoder."

#: Fixed seed for the warm-up probe (deterministic, unlike the job traffic).
WARMUP_SEED = 0

#: Project-root reference tone for the no-voice warm-up path (card recipe).
WARMUP_REF_RELPATH = ("assets", "warmup_ref.wav")

#: ffmpeg may spawn but never hang the startup past this budget.
FFMPEG_TIMEOUT_S = 30.0

# Health-report bookkeeping; E4/E5 job plumbing calls the note_* helpers.
_jobs = 0
_last_error: str | None = None


def _coerce_seed(raw: object) -> int:
    """Parse a seed slot value; anything unparsable falls back to the default.

    E4.U4: the parsed value is additionally folded into the engine's closed
    uint32 interval (openapi.json:1231, max 4294967295), ONCE here — the
    echo, the ``job_<seed>_<ms>.wav`` name and the wire payload all share
    this single folded value. Slot parsing semantics stay untouched:
    a Gradio float like 4016641767.0 parses and passes through in range.
    """
    try:
        if isinstance(raw, (bool, int, float, str)):
            return normalize_seed(raw)
    except (ValueError, OverflowError, TypeError):  # e.g. float("nan"), float("inf")
        pass
    return DEFAULT_SEED


#: Process-wide engine client and the config snapshot it was built from;
#: both are lazy (see :func:`engine_client`) so importing never opens sockets.
_engine_client: EngineClient | None = None
_engine_cfg: Config | None = None


def engine_client() -> EngineClient:
    """Return the process-wide :class:`EngineClient`, built on first use.

    Built from ``load_config()`` (so ``SZ_ENGINE__URL`` and friends are
    honoured); one client per process keeps the warm ``X-TTS-Session-ID``
    the engine caches. Never raises on a dead engine — binding is pure
    construction; connectivity failures surface later as EngineError.
    """
    global _engine_client, _engine_cfg
    if _engine_client is None:
        _engine_cfg = load_config()
        _engine_client = EngineClient(
            str(_engine_cfg.engine.url), timeout_s=float(_engine_cfg.engine.timeout_s)
        )
        logger.info("engine client bound to %s", _engine_client.base_url)
    return _engine_client


def engine_config() -> Config:
    """Config snapshot behind :func:`engine_client` (builds both lazily)."""
    engine_client()
    assert _engine_cfg is not None  # engine_client() always fills it
    return _engine_cfg


def set_engine_client(client: EngineClient | None) -> None:
    """Replace the process-wide client; ``None`` forces a rebuild on next use.

    Tests point the wrapper at a fake engine this way. A previous, different
    client is closed so its sockets are released immediately. The voice
    resolver is dropped too — it embeds the outgoing client (E2.T2.M2).
    """
    global _engine_client, _engine_cfg, _voice_resolver
    if _engine_client is not None and _engine_client is not client:
        _engine_client.close()
    _engine_client = client
    if client is None:
        _engine_cfg = None
    _voice_resolver = None


#: Voice resolver riding the current engine client (lazy, E2.T2.M2); tests
#: inject their own (stub CLI + tmp cache) through :func:`set_voice_resolver`.
_voice_resolver: VoiceResolver | None = None


def voice_resolver() -> VoiceResolver:
    """Return the process-wide :class:`VoiceResolver`, built on first use.

    Built from :func:`engine_config` over :func:`engine_client` (one encoder
    cache + one sha→id session map per process, like the client's warm
    session header). :func:`set_engine_client` and :func:`set_voice_resolver`
    reset it.
    """
    global _voice_resolver
    if _voice_resolver is None:
        cfg = engine_config()
        _voice_resolver = VoiceResolver(cfg, engine_client(), EmbeddingCache(cfg))
        logger.info("voice resolver built (encoder CLI %s)", cfg.engine.spk_cli)
    return _voice_resolver


def set_voice_resolver(resolver: VoiceResolver | None) -> None:
    """Install (or with ``None`` drop) the process-wide voice resolver."""
    global _voice_resolver
    _voice_resolver = resolver


# ---- E4.U6.M1: stan faktycznie używanego dekodera ---------------------------

#: Dekoder, na który wrapper degradował, gdy deklarowanego brak w capabilities
#: (ten sam id, który serwuje ``EngineClient.generate``).
FALLBACK_DECODER_ID = "keep2_plain"

#: Etykieta dla status.json, gdy żądania NIE wysyłają pola ``decoder`` w ogóle
#: (serwer bierze własny domyślny; jego id czytamy z capabilities, gdy podały).
SERVER_DEFAULT_DECODER_LABEL = "server-default"

#: Sentinel: dekoder nierozwiązany przy starcie (nie było ``main()`` — testy,
#: import bez startu). Wtedy żądania idą z wartością z configu, jak dotąd.
_UNRESOLVED_DECODER = object()

#: Rozwiązany dekoder: sentinel → nierozwiązany, ``str`` → id do wysłania,
#: ``None`` → pola ``decoder`` nie wysyłamy w ogóle.
_effective_decoder: object = _UNRESOLVED_DECODER

#: Etykieta dekodera do status.json („faktycznie używany”); ``None`` = nierozwiązany.
_effective_decoder_label: str | None = None


def decoder_ids(capabilities: dict) -> set[str]:
    """Wyciągnąć zbiór ``decoders[].id`` z odpowiedzi ``GET /v2/capabilities``.

    Kształt pozycji to openapi ``DecoderInfo`` (obowiązkowe ``id``); wpisy
    bez tekstu ``id`` są pomijane, a cała odpowiedź bez listy daje zbiór pusty.
    """
    decoders = capabilities.get("decoders") if isinstance(capabilities, dict) else None
    if not isinstance(decoders, list):
        return set()
    return {
        entry["id"]
        for entry in decoders
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry.get("id")
    }


def resolve_effective_decoder(client: EngineClient, cfg: Config) -> str | None:
    """Sprawdź deklarowany dekoder o ``GET /v2/capabilities`` i zapamiętaj wynik.

    Wołane przez ``main()`` po udanym healcie silnika, PRZED warm-upem. Reguły
    karty E4.U6.M1 (start NIGDY nie pada z tego powodu):

    * deklarowany dekoder jest wśród ``decoders[].id`` → zostaje;
    * brak, ale jest ``keep2_plain`` → WARNING + degradacja do ``keep2_plain``
      (typowa przyczyna: nieściągnięty opcjonalny ``gguf/zac.gguf``);
    * brak obu → żądania bez pola ``decoder`` (default serwera), zwraca ``None``;
    * capabilities nieosiągalne → WARNING i ZACHOWANIE deklarowanego dekodera
      (jak przed kartą — nie zrywamy startu z winy odczytu).

    Returns:
        Id dekodera do wysyłania albo ``None`` (pola nie wysyłamy).
    """
    global _effective_decoder, _effective_decoder_label
    declared = str(cfg.engine.decoder)
    try:
        caps = client.capabilities()
    except (EngineError, ValueError) as exc:
        logger.warning(
            "capabilities dekodera niedostępne (%s) — zostaje deklarowany %s", exc, declared
        )
        _effective_decoder = declared
        _effective_decoder_label = declared
        return declared
    ids = decoder_ids(caps)
    resolved: str | None
    if declared in ids:
        resolved = declared
    elif FALLBACK_DECODER_ID in ids:
        logger.warning(
            "dekoder %s niedostępny (nieściągnięty gguf/zac.gguf) — używam %s",
            declared,
            FALLBACK_DECODER_ID,
        )
        resolved = FALLBACK_DECODER_ID
    else:
        logger.warning(
            "w serwerze brak dekoderów %s i %s — nie wysyłam pola decoder (default serwera)",
            declared,
            FALLBACK_DECODER_ID,
        )
        resolved = None
    _effective_decoder = resolved
    if resolved is None:
        # openapi Capabilities: pole `decoder` = id domyślnego dekodera serwera;
        # bez niego zostaje generyczna etykieta dla operatora.
        caps_default = caps.get("decoder") if isinstance(caps, dict) else None
        label = caps_default if isinstance(caps_default, str) and caps_default else SERVER_DEFAULT_DECODER_LABEL
        _effective_decoder_label = str(label)
    else:
        _effective_decoder_label = resolved
    return resolved


def effective_decoder(cfg: Config) -> str | None:
    """Id dekodera do wysłania: rozwiązany przy starcie, inaczej deklarowany.

    ``None`` oznacza „pola ``decoder`` nie wysyłamy” (serwerowy default).
    Przed ``main()`` (testy, import bez startu) zwraca surową wartość z configu.
    """
    resolved = _effective_decoder
    if resolved is _UNRESOLVED_DECODER:
        return str(cfg.engine.decoder)
    return resolved if isinstance(resolved, str) else None


def effective_decoder_label(cfg: Config) -> str:
    """Etykieta dekodera do status.json: faktycznie używany, inaczej deklarowany."""
    if _effective_decoder_label is None:
        return str(cfg.engine.decoder)
    return _effective_decoder_label


def reset_effective_decoder() -> None:
    """Zapomnij rozwiązany dekoder (izolacja testów); ``main()`` rozwiąże go ponownie."""
    global _effective_decoder, _effective_decoder_label
    _effective_decoder = _UNRESOLVED_DECODER
    _effective_decoder_label = None


# ---- E4.U9.M1: stan języków z głowami LACI (z GET /v2/capabilities) ---------

#: Sentinel: języki LACI nierozwiązane przy starcie (nie było ``main()``).
#: Wtedy żądania NIE wysyłają ``laci`` — stan czytamy z capabilities, nie ze
#: zgadywania (karta E4.U9.M1, faza 2).
_UNRESOLVED_LACI = object()

#: Rozwiązane kody: sentinel → nierozwiązane, ``frozenset[str]`` → kody z
#: ``laci_languages`` (serwer bez ``--laci-heads`` = zbiór pusty).
_laci_languages: object = _UNRESOLVED_LACI


def laci_language_ids(capabilities: dict) -> frozenset[str]:
    """Wyciągnąć kody z ``laci_languages`` odpowiedzi ``GET /v2/capabilities``.

    Openapi ``Capabilities`` ma ``laci_languages`` w ``required`` (tablica
    kodów); serwer bez ``--laci-heads`` zwraca listę pustą. Wpisy nietekstowe
    i pusty ciąg są pomijane, odpowiedź bez pola daje zbiór pusty.
    """
    languages = capabilities.get("laci_languages") if isinstance(capabilities, dict) else None
    if not isinstance(languages, list):
        return frozenset()
    return frozenset(code for code in languages if isinstance(code, str) and code)


def resolve_laci_languages(client: EngineClient) -> frozenset[str]:
    """Zapamiętaj kody języków z głowami LACI z ``GET /v2/capabilities``.

    Wołane przez ``main()`` po udanym healcie silnika (wzorzec degradacji
    dekodera z E4.U6: start NIGDY nie pada z tego powodu). capabilities
    nieosiągalne albo pole nieobecne → zbiór pusty i ostrzeżenie; żądania
    lecą wtedy bez ``laci`` (serwer i tak odrzuciłby je 400).
    """
    global _laci_languages
    try:
        caps = client.capabilities()
    except (EngineError, ValueError) as exc:
        logger.warning(
            "capabilities LACI niedostepne (%s) — zadania ida bez 'laci' (degradacja jak z dekoderem)",
            exc,
        )
        _laci_languages = frozenset()
        return _laci_languages
    _laci_languages = laci_language_ids(caps)
    logger.info(
        "glowy LACI: serwer wystawil jezyki %s",
        ", ".join(sorted(_laci_languages)) if _laci_languages else "brak (serwer bez --laci-heads)",
    )
    return _laci_languages


def resolved_laci_languages() -> frozenset[str]:
    """Zapamiętane kody LACI; przed ``main()`` (sentinel) = pusty zbiór."""
    langs = _laci_languages
    return langs if isinstance(langs, frozenset) else frozenset()


def laci_for_language(language: str) -> bool:
    """True, gdy serwer wystawił głowę LACI dla tego kodu (stan z capabilities).

    Stan nierozwiązany (przed ``main()``: testy, import bez startu) = ``False``
    — nigdy nie zgadujemy stanu, którego capabilities nie podały.
    """
    langs = _laci_languages
    return language in langs if isinstance(langs, frozenset) else False


def laci_enabled_for(cfg: Config, language: str) -> bool:
    """Czy do żądania włożyć ``laci``: wola z configu I głowa serwera dla języka.

    Język spoza ``laci_languages`` (np. serwer bez ``--laci-heads``) = NIE
    wysyłamy (byłoby żywe 400 „LACI is not enabled on this server…") i logujemy
    ostrzeżenie — degradacja jak z dekoderem z E4.U6, start nie pada.
    """
    if not cfg.stability.laci:
        return False
    if laci_for_language(language):
        return True
    logger.warning(
        "brak glow LACI dla jezyka %r (serwer wystawil: %s) — wysylam zadanie bez 'laci'",
        language,
        ", ".join(sorted(resolved_laci_languages())) if resolved_laci_languages() else "brak",
    )
    return False


def reset_laci_languages() -> None:
    """Zapomnij rozwiązane języki LACI (izolacja testów); ``main()`` rozwiąże ponownie."""
    global _laci_languages
    _laci_languages = _UNRESOLVED_LACI


def _coerce_text(text: object) -> str:
    """Coerce the raw text slot to ``str`` (``None``/garbage → ``""``).

    The bracket-tag stripping that used to live behind this identity stub is
    :mod:`skyrimzonos.textprep` now (E2.T3.M2); this stays pure coercion so
    the ping check still sees what the mod actually sent.
    """
    return text if isinstance(text, str) else ""


def _sample_rate_of(headers: dict[str, str]) -> int:
    """Parse ``x-audio-sample-rate``; garbage collapses to the Zonos default."""
    try:
        rate = int(headers[SAMPLE_RATE_HEADER])
    except (KeyError, TypeError, ValueError):
        logger.warning(
            "naglowek %s nieobecny lub nieprawidlowy (%r) — przyjeta %d Hz",
            SAMPLE_RATE_HEADER,
            headers.get(SAMPLE_RATE_HEADER),
            DEFAULT_SAMPLE_RATE,
        )
        return DEFAULT_SAMPLE_RATE
    if rate <= 0:
        logger.warning("naglowek %s = %d Hz — przyjeta %d Hz", SAMPLE_RATE_HEADER, rate, DEFAULT_SAMPLE_RATE)
        return DEFAULT_SAMPLE_RATE
    return rate


def _resolve_voice(
    client: EngineClient, speaker_slot: object
) -> tuple[dict[str, str] | None, str | None]:
    """Speaker dict + clip path for slot 3 (E2.T2.M2); ``(None, None)`` = no voice.

    Chain: upload → samples override → :meth:`VoiceResolver.voice_for`
    (embedding id or inline base64 — never the forbidden ``"reference"``
    mode). With no resolvable reference the engine's first advertised voice
    serves (E1 fallback, warm-up relies on it); when the engine advertises
    none either, the caller reports ``voice required``.
    """
    upload = resolve_upload(speaker_slot)
    if upload is not None:
        resolver = voice_resolver()
        clip = resolver.clip_for(upload)
        return resolver.voice_for(clip), clip
    default_id = client.default_speaker_id()
    if not default_id:
        return None, None
    return {"speaker_embedding_id": default_id}, None


def _output_path(seed: int, timestamp_ms: int | None = None) -> Path:
    """``output/job_<seed>_<ms>.wav`` pod katalogiem projektu; Injectable clock.

    The millisecond stamp keeps successive generations of one seed from
    overwriting each other; ``timestamp_ms`` exists so tests could pin it.
    """
    ms = timestamp_ms if timestamp_ms is not None else time.time_ns() // 1_000_000
    return PROJEKT_DIR / OUTPUT_DIRNAME / f"job_{seed}_{ms}.wav"


def generate_audio(*args) -> tuple[str | None, int]:
    """Handler: slots → voice (E2) → engine pcm → WAV; ``(path, int(seed))``.

    ``args`` is the positional payload of all 29 api_inputs values. Engine
    failures never escape as exceptions: an :class:`EngineError` collapses
    to ``(None, seed)`` and lands in /health's ``last_error`` through
    ``note_job_finished``. Priority 1 is the literal ``"ping"`` probe
    (SkyrimNet liveness check) answered from disk without touching the
    engine — unless slot 3 carries a reference; empty text (the
    malformed-ping probe SkyrimNet sometimes sends) short-circuits to
    ``(None, seed)``, exactly like the T3 placeholder did.

    Voice (E2.T2.M2): slot 3 → ``resolve_upload`` → samples override →
    :class:`~skyrimzonos.voices.VoiceResolver` (registered embedding id, or
    inline base64 with ``speaker_mode`` still ``"embedding"``); no reference
    falls back to the engine's advertised voice and, if there is none,
    reports ``voice required`` as ``(None, seed)``. A server-side
    ``unknown speaker`` rejection resets the session map and re-registers
    once (server restart recovery).
    """
    started = time.monotonic()
    seed = _coerce_seed(args[SEED_SLOT_INDEX] if len(args) > SEED_SLOT_INDEX else None)
    raw_text = _coerce_text(args[TEXT_SLOT_INDEX] if len(args) > TEXT_SLOT_INDEX else None)
    speaker_slot = args[SPEAKER_SLOT_INDEX] if len(args) > SPEAKER_SLOT_INDEX else None
    if is_ping(raw_text) and speaker_slot is None:
        logger.info("ping answered from disk")
        return str(SILENCE_PATH), seed
    if not raw_text:
        return None, seed
    # E2.T3.M2: the mod decorates lines with [kategoria-wartosć] tags the engine
    # cannot speak — strip them before any engine contact (config.text knob;
    # strip_bracket_tags=False is the debug "pass" mode). Empty-after-strip is
    # a validation error, not an engine request.
    text = textprep.prepare_text(
        raw_text, textprep.handling_for(engine_config().text.strip_bracket_tags)
    )
    if not text:
        note_job_started()
        error = "empty text: kwestia po usunieciu tagow [kategoria-wartosc] jest pusta"
        logger.error("generate_audio odrzucone: %s", error)
        note_job_finished(error)
        return None, seed

    # E2.T3.M1: slot 2 bywa " EN-us "/"en"/None — serwer ggml zna tylko własne
    # kody, więc normalizujemy go do kodu z capabilities (poza dozwolonymi:
    # config.engine.language_fallback z WARNING).
    raw_language = args[LANGUAGE_SLOT_INDEX] if len(args) > LANGUAGE_SLOT_INDEX else None
    fallback_language = engine_config().engine.language_fallback
    language = normalize_language(
        raw_language if isinstance(raw_language, str) else None,
        allowed_languages(engine_client()),
        fallback_language,
    )
    note_job_started()
    error: str | None = None
    try:
        client = engine_client()
        speaker, clip = _resolve_voice(client, speaker_slot)
        if speaker is None:
            error = (
                "voice required: slot 3 bez referencji i silnik nie wystawia "
                "zadnego glosa (GET /v2/speakers pusty)"
            )
            logger.error("generate_audio odrzucone: %s", error)
            return None, seed
        # E4.U6.M1: po starcie dekoder moze byc inny niz deklarowany (degradacja
        # bez gguf/zac.gguf); speaker_cfg_scale z configu, a klient odfiltrowuje
        # wartosci < 1.0 (pola wtedy w ogole nie wysylamy).
        cfg = engine_config()
        decoder = effective_decoder(cfg)
        speaker_cfg_scale = cfg.speed.speaker_cfg_scale
        # E4.U9.M1: jawny budzet ramek per zadanie (kalibracja po logach chars=)
        # i flaga LACI liczona PER JEZYK ze stanu capabilities z samego startu.
        max_tokens = request_frame_budget(text)
        laci = laci_enabled_for(cfg, language)
        try:
            try:
                pcm, headers = client.generate(
                    text=text,
                    language=language,
                    speaker=speaker,
                    seed=seed,
                    decoder=decoder,
                    speaker_cfg_scale=speaker_cfg_scale,
                    laci=laci,
                    max_tokens=max_tokens,
                )
            except EngineError as exc:
                # E2.T3.M1: odrzucony kod języka (detail serwera cytuje
                # "language") ma DOKŁADNIE jedno ponowienie z fallbackiem;
                # druga porażka propaguje się bez trzeciego żądania.
                if not is_language_error(exc):
                    raise
                logger.warning(
                    "silnik odrzucil jezyk %r (%s) — ponawiam raz z %r",
                    language,
                    exc.detail,
                    fallback_language,
                )
                language = fallback_language
                # E4.U9.M1: flaga LACI liczona na NOWYM jezyku (glowa serwera
                # moze istniec tylko dla jednego z dwoch kodow).
                laci = laci_enabled_for(cfg, language)
                pcm, headers = client.generate(
                    text=text,
                    language=language,
                    speaker=speaker,
                    seed=seed,
                    decoder=decoder,
                    speaker_cfg_scale=speaker_cfg_scale,
                    laci=laci,
                    max_tokens=max_tokens,
                )
        except EngineError as exc:
            # Session maps die with a server restart: re-register the clip
            # from the (still valid) embedding cache and generate once more;
            # a second failure propagates to the handler below (card: test
            # „unknown → re-register”).
            if clip is None or not is_unknown_speaker_error(exc):
                raise
            logger.warning(
                "silnik nie zna speaker id (%s) — czyszczę mapę sesji i rejestruję ponownie",
                exc.detail,
            )
            resolver = voice_resolver()
            resolver.reset_session()
            speaker = resolver.voice_for(clip)
            pcm, headers = client.generate(
                text=text,
                language=language,
                speaker=speaker,
                seed=seed,
                decoder=decoder,
                speaker_cfg_scale=speaker_cfg_scale,
                laci=laci,
                max_tokens=max_tokens,
            )
        path = _output_path(seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = WavWriter(path, sample_rate=_sample_rate_of(headers))
        writer.write(pcm)
        duration_s = writer.finish()
        wall_s = time.monotonic() - started
        size_b = path.stat().st_size
        # Task log in the original Zonos shape: seed, WAV bytes, wall time
        # and realtime factor (audio seconds per wall second).
        logger.info(
            "Generated %s seed=%d size=%d B total=%.3f s Speed: %.2fx",
            path.name,
            seed,
            size_b,
            wall_s,
            duration_s / wall_s if wall_s > 0 else float("inf"),
        )
        return str(path), seed
    except EngineError as exc:
        error = f"{exc} [detail: {exc.detail}]"
        logger.error("generate_audio failed: %s", error)
        return None, seed
    finally:
        note_job_finished(error)


def validate_speed_config(cfg: Config) -> None:
    """Fail fast on the two speed enums the wrapper acts on (E3.T1.M1).

    ``speed.parallel_requests`` must be ``1`` or ``2`` (it becomes the Gradio
    queue's ``default_concurrency_limit``) and ``speed.zac_device`` must be
    ``"gpu"``/``"cpu"``/``None`` (a server-side ZAC flag — validated only,
    never forwarded to the wrapper's client). Raises ``ValueError`` naming
    the offending key, matching the loader's failure shape.
    """
    parallel = cfg.speed.parallel_requests
    if isinstance(parallel, bool) or parallel not in VALID_PARALLEL_REQUESTS:
        raise ValueError(
            f"konfiguracja speed.parallel_requests: dozwolone {VALID_PARALLEL_REQUESTS}, "
            f"jest {parallel!r}"
        )
    device = cfg.speed.zac_device
    if device is not None and (not isinstance(device, str) or device.strip().lower() not in VALID_ZAC_DEVICES):
        raise ValueError(
            f"konfiguracja speed.zac_device: dozwolone {VALID_ZAC_DEVICES} lub null, "
            f"jest {device!r}"
        )
    threads = cfg.speed.zac_threads
    if threads is not None and (isinstance(threads, bool) or not isinstance(threads, int) or threads < 1):
        raise ValueError(
            f"konfiguracja speed.zac_threads: dozwolona liczba calkowita >= 1 lub null, "
            f"jest {threads!r}"
        )
    # E4.U6.M1: reference CFG (openapi: number >= 0). Zamkniety przedzial 0..3
    # jak enumy wyzej; < 1.0 jest POPRAWNE = "wyłączone" (pola nie wysyłamy).
    scale = cfg.speed.speaker_cfg_scale
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not (0.0 <= float(scale) <= 3.0)
    ):
        raise ValueError(
            f"konfiguracja speed.speaker_cfg_scale: dozwolony zakres 0..3, jest {scale!r}"
        )


def build_app(cfg: Config | None = None) -> gr.Blocks:
    """Build the queued Gradio interface; does NOT start a server.

    Returns the ``gr.Blocks`` object produced by ``.queue()`` (queue is
    required for the streaming ``/gradio_api/call/...`` endpoints — a serial
    job order is NOT the same as dropping the queue). The concurrency cap
    comes from ``speed.parallel_requests`` (E3.T1.M1: 1 or 2, validated via
    :func:`validate_speed_config`); ``cfg=None`` loads the process config so
    ``SZ_SPEED__PARALLEL_REQUESTS`` is honoured like every other knob.
    """
    cfg = load_config() if cfg is None else cfg
    validate_speed_config(cfg)
    return gr.Interface(
        fn=generate_audio,
        inputs=slots.api_inputs(),
        outputs=[gr.Audio(type="filepath"), gr.Number(label="Seed")],
        title="SkyrimZonos TTS (ZONOS3-Mini)",
        api_name="generate_audio",
    ).queue(default_concurrency_limit=cfg.speed.parallel_requests)


def note_job_started() -> None:
    """Register one running generation job (``jobs`` field of /health)."""
    global _jobs
    _jobs += 1


def note_job_finished(error: str | None = None) -> None:
    """Register the end of a job; ``error`` becomes /health's ``last_error``.

    A clean job (``error=None``) clears the previous error: /health reports
    the outcome of the *most recent* job, not the whole history.
    """
    global _jobs, _last_error
    _jobs = max(0, _jobs - 1)
    _last_error = error


def probe_engine_health(engine_url: str) -> str:
    """Return ``"ok"`` when the engine answers ``/v2/health``, else ``"unreachable"``.

    Never raises — the wrapper must keep answering /health while the engine
    is dead or still booting, so every transport/status failure collapses
    into the string ``"unreachable"``.
    """
    url = f"{str(engine_url).rstrip('/')}/v2/health"
    try:
        response = httpx.get(url, timeout=ENGINE_PROBE_TIMEOUT_S)
        response.raise_for_status()
    except httpx.HTTPError:
        return "unreachable"
    return "ok"


def static_paths(cfg: Config) -> list[str]:
    """Absolute directories the wrapper may serve over HTTP (DESIGN §11).

    ``assets`` and ``output`` live at the project root; the voice samples
    and embedding cache come from ``config.clone`` (already absolute after
    ``load_config``). Serving the whole disk is forbidden by DESIGN §11.
    """
    dirs = [
        PROJEKT_DIR / _SERVED_ROOT_DIRS[0],
        PROJEKT_DIR / _SERVED_ROOT_DIRS[1],
        Path(cfg.clone.samples_dir),
        Path(cfg.clone.cache_dir),
    ]
    # load_config already resolves clone paths, but a bare Config() carries
    # the raw relative defaults — serve only absolute paths either way.
    return [str(d if d.is_absolute() else PROJEKT_DIR / d) for d in dirs]


def configure_static_paths(cfg: Config) -> list[str]:
    """Allow serving of the static directories; must run before files are served.

    Sets both knobs the original SkyrimNet-Zonos.py:272-279 uses
    (``gr.set_static_paths`` plus the comma-separated ``GRADIO_ALLOWED_PATHS``
    env), with entries unquoted. Returns the registered paths.
    """
    paths = static_paths(cfg)
    gr.set_static_paths(paths=paths)
    os.environ["GRADIO_ALLOWED_PATHS"] = ",".join(paths)
    logger.info("static paths allowed: %s", ", ".join(paths))
    return paths


def attach_health(blocks: gr.Blocks, cfg: Config) -> None:
    """Expose ``/health`` on the Gradio FastAPI app (higgs3 wrapper pattern).

    Inserted at the front of the router so it cannot be shadowed by Gradio's
    own catch-all routes (higgs3_zonos_wrapper.py:1262 does the same). In
    ``main()`` it runs after ``launch()`` because launch rebuilds
    ``blocks.app``; in tests it can attach to the app produced by ``.queue()``
    and be driven through ``TestClient`` without a server.
    """
    engine_url = str(cfg.engine.url)
    port = cfg.server.port

    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok" if READY else "loading",
                "engine": engine_url,
                "engine_health": probe_engine_health(engine_url),
                "port": port,
                "jobs": _jobs,
                "last_error": _last_error,
            },
            status_code=200 if READY else 503,
        )

    blocks.app.router.routes.insert(0, APIRoute("/health", health, methods=["GET"]))
    logger.info("/health endpoint attached at route index 0")


def _warmup_reference_b64() -> str:
    """Regenerate ``assets/warmup_ref.wav`` (card recipe) and return it as b64.

    The no-voice warm-up path: a 3 s 220 Hz sine at 16 kHz is a synthetic
    reference, so barwa is irrelevant — the goal is melting the engine's
    decoder through the inline-``speaker_audio_base64`` embedding mode.
    ``check=True`` on purpose: no ffmpeg/no reference means no warm-up, and
    a failed warm-up must refuse the start (E3 card).
    """
    ref_path = PROJEKT_DIR / WARMUP_REF_RELPATH[0] / WARMUP_REF_RELPATH[1]
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=3",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(ref_path),
        ],
        check=True,
        capture_output=True,
        timeout=FFMPEG_TIMEOUT_S,
    )
    return base64.b64encode(ref_path.read_bytes()).decode("ascii")


def run_warmup(blocks: gr.Blocks, cfg: Config) -> None:
    """Speak ONE sentence through the engine before the port is bound.

    Contract kept from E1: ``(blocks, cfg) -> None``; ``blocks`` stays unused
    on purpose — warm-up must not depend on a launched app. ``SZ_SKIP_WARMUP=1``
    short-circuits (tests/dev). Voice: the engine's first advertised speaker
    (``default_speaker_id``); with no voice at all, an ffmpeg sine reference
    goes inline as base64 (embedding mode — decoder heat, not timbre). The
    dedicated client caps this probe at :data:`WARMUP_TIMEOUT_S` even when
    ``engine.timeout_s`` is larger. Any engine/ffmpeg failure raises:
    ``main()`` treats a failed warm-up as a refused start (exit 1) so the
    mod never races a box that is still cold or simply broken.
    """
    if os.environ.get(SKIP_WARMUP_ENV) == "1":
        logger.info("warm-up pominiety (%s=1)", SKIP_WARMUP_ENV)
        return
    started = time.monotonic()
    client = EngineClient(str(cfg.engine.url), timeout_s=WARMUP_TIMEOUT_S)
    try:
        speaker_id = client.default_speaker_id()
        if speaker_id:
            voice = {"speaker_embedding_id": speaker_id}
        else:
            voice = {"speaker_audio_base64": _warmup_reference_b64()}
        pcm, _headers = client.generate(
            text=WARMUP_TEXT,
            language=cfg.engine.language_fallback,
            speaker=voice,
            seed=WARMUP_SEED,
            decoder=effective_decoder(cfg),
            speaker_cfg_scale=cfg.speed.speaker_cfg_scale,
            # E4.U9.M1: rozgrzewka jedzie tymi samymi dzwigniami co ruch z mody
            # (budzet ramek + LACI, o ile main() rozwiazal jezyki przy starcie).
            laci=laci_enabled_for(cfg, cfg.engine.language_fallback),
            max_tokens=request_frame_budget(WARMUP_TEXT),
        )
    finally:
        client.close()
    logger.info(
        "warm-up ok: %d B pcm w %.2f s (engine %s, glos: %s)",
        len(pcm),
        time.monotonic() - started,
        cfg.engine.url,
        "ID glosa" if speaker_id else "inline base64",
    )


def _record_shutdown(cfg: Config, log: logging.Logger) -> None:
    """atexit body (E3.T4.M1): ``shutdown`` line in pulse.log, stop the pulse, flush logs.

    Windows narrows atexit's reach compared to POSIX: it runs on a normal
    exit and after Ctrl+C in a console (KeyboardInterrupt propagates out of
    ``main()`` and the interpreter unwinds), but a ``taskkill /F``-style
    SIGTERM-alike never executes Python code at all — that exact case is
    what ``scripts/Stop.ps1`` and :func:`skyrimzonos.resources.kill_tree`
    exist for (kill by PID tree, no in-process hook possible). The pulse
    thread itself is only flagged to stop via ``stop_heartbeat`` — no other
    status/pulse behaviour is touched here (card "Nie rób").
    """
    status_module.stop_heartbeat()
    ts = datetime.now(tz=UTC).isoformat()
    logs = Path(cfg.logging.dir)
    try:
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / status_module.PULSE_FILENAME, "a", encoding="utf-8") as handle:
            handle.write(f"shutdown ts={ts} pid={os.getpid()}\n")
    except OSError:
        # A missing/unwritable log dir must never mask the real exit cause.
        log.warning("nie mogem dopisac shutdown do pulse.log", exc_info=True)
    finally:
        for handler in logging.getLogger().handlers:
            handler.flush()


def main() -> None:
    """Process entry point: logging → VRAM gate → warm-up → launch → paths → READY.

    Port binding happens last (higgs3 lesson: the mod races instances and
    must never win against a box that is still loading). With
    ``prevent_thread_lock=True`` the uvicorn thread is a daemon, so the
    keep-alive loop below keeps this (main) process alive and owns Ctrl-C.
    """
    global READY

    from . import logging_setup

    cfg = load_config()
    log = logging_setup.configure_logging(cfg)
    log.info("SkyrimZonos starting (engine %s, port %d)", cfg.engine.url, cfg.server.port)

    # E3.T4.M1: Stop.ps1 needs a PID to aim taskkill /T /F at, so the file
    # lands before anything can fail; atexit then logs the clean-exit path
    # (normal exit / Ctrl+C). See :func:`_record_shutdown` for the Windows
    # SIGTERM caveat — hard kills are Stop.ps1's job, not this hook's.
    write_pid("wrapper")
    atexit.register(_record_shutdown, cfg, log)

    # E3.T3.M1: HIGH priority class before anything else runs, so the first
    # warm-up sentence already competes as a foreground process. No-op with a
    # WARNING on non-Windows or when speed.priority says otherwise.
    raise_priority(cfg.speed.priority)

    # E3.T2.M1: refuse a GPU-starved box before anything heats the decoder.
    assert_free_vram(cfg)

    # E4.U6.M1: weryfikacja deklarowanego dekodera o capabilities silnika
    # (silnik juz zdrowy — Start.ps1 czeka na /v2/health — a warm-up jeszcze
    # przed nami). Brak gguf/zac.gguf = degradacja do keep2_plain, NIGDY nie
    # padamy; status.json dostaje dekoder faktycznie uzywany (podmieniamy
    # wartosc w cfg, ktorym zyje nitka pulsu).
    resolve_effective_decoder(engine_client(), cfg)
    cfg.engine.decoder = effective_decoder_label(cfg)

    # E4.U9.M1: kody jezykow z glowami LACI prosto z GET /v2/capabilities (ten
    # sam wzorzec degradacji co dekoder) — serwer bez --laci-heads = lista pusta
    # i zadania ida bez 'laci'; start NIE pada, stanu NIE zgadujemy.
    resolve_laci_languages(engine_client())

    app_obj = build_app()
    try:
        run_warmup(app_obj, cfg)
    except Exception:
        # Warm-up failure is a refused start: log the reason where the
        # operator looks (the traceback alone never reaches the log file)
        # and re-raise — the process exits 1 with the port unbound.
        log.exception("warm-up nieudany — odmowa startu (port nie zostal zwiazany)")
        raise
    app_obj.launch(
        server_name=cfg.server.host,
        server_port=cfg.server.port,
        share=False,
        prevent_thread_lock=True,
    )
    configure_static_paths(cfg)
    attach_health(app_obj, cfg)
    READY = True
    log.info("READY: Gradio listening on %s:%s", cfg.server.host, cfg.server.port)

    # E3.T3.M1: daemon pulse thread (status.json + pulse.log + output/ cleanup)
    # after READY, so the first snapshot never races a still-loading box;
    # heartbeat_minutes<=0 or SZ_STATUS_OFF=1 keeps the process thread-free.
    status_module.start_heartbeat_thread(cfg)
    if os.environ.get(status_module.STATUS_DEMO_ENV) == "1":
        # Verification knob: one immediate tick proves the pulse works without
        # waiting out a full heartbeat interval.
        status_module.tick_once(cfg=cfg)

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        log.info("Shutting down")


if __name__ == "__main__":
    main()
