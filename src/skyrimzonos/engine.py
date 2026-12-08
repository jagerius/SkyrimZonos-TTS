"""Klient HTTP silnika ZONOS3 ggml (E1.T4.M2, kontrakt D1/D2 z DESIGN §8).

API: :class:`EngineClient` — ``health`` / ``capabilities`` / ``default_speaker_id``
/ ``register_embedding`` / ``generate``. Każde żądanie ma dokładnie jedno
ponowienie przy ``httpx.TransportError`` lub statusie 5xx; 400/422 (i inne 4xx)
kończą się natychmiastowym :class:`EngineError` z ``detail`` z ciała odpowiedzi.
``/v2/speakers`` i ``/v2/generate`` noszą nagłówek ``X-TTS-Session-ID`` ze stałym
UUID procesu (DESIGN: ciepła sesja silnika).
"""
from __future__ import annotations

import base64
import hashlib
import logging
import time
import uuid
from typing import Any, Callable

import httpx

logger = logging.getLogger(__name__)

#: Łączna liczba prób na operację: pierwsze żądanie + dokładnie 1 ponowienie.
MAX_ATTEMPTS = 2

#: Sztywny limit na samo nawiązanie połączenia (DESIGN Uwaga: connect=5 s).
CONNECT_TIMEOUT_S = 5.0

#: Rozmiar chunka przy konsumpcji strumienia pcm (kontrakt karty).
READ_CHUNK_BYTES = 65536

#: Nagłówek identyfikujący sesję procesu na ``/v2/speakers`` i ``/v2/generate``.
SESSION_HEADER = "X-TTS-Session-ID"

#: Skrót sha256 treści npy w nazwie rejestrowanego głosu (``sz-<sha12>``).
SHA12_LENGTH = 12

#: Górna granica seeda akceptowana przez serwer ggml: ``GenerationOptions.seed``
#: w engine/servers/api/openapi.json:1231 to zamknięty przedział
#: ``type ["integer","null"], minimum 0, maximum 4294967295`` (uint32).
#: Seed poza nim daje żywe 422 "instance exceeds maximum of 4294967295"
#: (karta E4.U4, logs/skyrimzonos.log 2026-11-16) albo "unexpected instance
#: type" dla nie-liczby całkowitej (vendor json-validator.cpp:526/:888/:895).
UINT32_MAX = 4294967295

#: Modulo składania seedów poza przedział [0, UINT32_MAX]; Python daje z
#: ujemnych dodatnie residuum, więc -5 traktuje jak 2**32-5 (E4.U4).
UINT32_RANGE = 1 << 32


def normalize_seed(seed: float | str) -> int:
    """Złóż dowolne ziarno do zamkniętego przedziału uint32 serwera.

    ``int(seed)`` (float Gradio, tekst z pola) a potem ``% UINT32_RANGE`` —
    value w przedziale zostaje nietknięty, overflow i liczby ujemne wracają
    do środka modulo. ``ValueError``/``TypeError`` przy śmieciu propagują
    się bez zastępstwa (normalizacja, nie walidacja inputu).
    """
    return int(seed) % UINT32_RANGE


#: Przelicznik budżetu ramek na znaki tekstu (E4.U9.M1, faza 4): mediana
#: kwestii 4,7 s ≈ 70 ramek przy ~20-30 znakach + margines na ponowienia LACI
#: (kazde zjada budzet); progi z plikow glow: frames_per_token PL 2,2646 /
#: EN 3,4875 przy bin_tokens=8 (raport §4) — 2,5 to hojny sufit z zapasem.
FRAME_BUDGET_SLOPE_FRAMES_PER_CHAR = 2.5

#: Stała dodawana do budżetu (ogony kwestii, ``tail_frames`` + start/stop).
FRAME_BUDGET_BASE_FRAMES = 90

#: Dolna granica: najkrótsza kwestia i tak zasługuje na ~10 s (150 ramek @15 fps).
FRAME_BUDGET_MIN_FRAMES = 150

#: Górna granica = domyślny ``--max`` serwera (2000 ramek = 133 s; raport §4).
#: Karta E4.U9.M1: ``--max`` NIE jest podnoszone — budżet idzie per żądanie.
FRAME_BUDGET_MAX_FRAMES = 2000


def request_frame_budget(text: str) -> int:
    """Jawny budżet ramek ``max_tokens`` dla kwestii (E4.U9.M1, faza 4).

    ``klamp(≈2,5 × znaki + 90, 150..2000)`` — serwerowy default (``--max``
    2000 ramek = 133 s) jest za szeroki na wybieganie ogona-bełkotu, więc
    wrzutka wrappera proporcjonalna do długości tekstu (praktyka wrappera,
    NIE wzorzec upstream — raport §4). Liczby kalibrujemy na logach
    ``chars=``/długość z ``generate``.
    """
    raw = int(FRAME_BUDGET_SLOPE_FRAMES_PER_CHAR * len(text) + FRAME_BUDGET_BASE_FRAMES)
    return max(FRAME_BUDGET_MIN_FRAMES, min(FRAME_BUDGET_MAX_FRAMES, raw))


class EngineError(RuntimeError):
    """Błąd silnika: transport wyczerpany, 5xx po retry albo 4xx z ``detail``.

    Atrybuty:
        detail: tekstowe ``detail`` z JSON-a serwera (albo podsumowanie
            transportowe), gdy serwer je podał; inaczej ``None``.
        status_code: kod HTTP odpowiedzi, gdy żądanie dotarło do serwera.
    """

    def __init__(
        self,
        message: str,
        *,
        detail: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.detail = detail
        self.status_code = status_code


class EngineClient:
    """Sync klient REST silnika ggml z retry 1× na TransportError/5xx.

    ``session_id`` (domyślnie nowe ``uuid4`` procesu) trafia do nagłówka
    ``X-TTS-Session-ID`` na ``/v2/speakers`` (GET i POST) oraz ``/v2/generate``.
    ``transport`` pozwala wstrzyknąć ``httpx.MockTransport`` w testach; w
    produkcji zostaje domyślny transport httpx.
    """

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 120.0,
        session_id: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session_id = session_id if session_id is not None else str(uuid.uuid4())
        self._client = httpx.Client(
            base_url=self.base_url,
            # connect trzyma się sztywno 5 s; resztę budżetu ma powolny strumień pcm.
            timeout=httpx.Timeout(
                connect=CONNECT_TIMEOUT_S, read=timeout_s, write=timeout_s, pool=timeout_s
            ),
            transport=transport,
        )

    def close(self) -> None:
        """Zwolnij połączenia transportu (klient żyje do końca procesu)."""
        self._client.close()

    # ---- API publiczne ------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """Pobierz ``GET /v2/health`` i zwróć ciało JSON jako dict.

        Silnik nieosiągalny (TransportError po wyczerpaniu prób) albo 4xx/5xx
        dają :class:`EngineError`.
        """
        response = self._request("GET", "/v2/health", name="health")
        return response.json()

    def capabilities(self) -> dict[str, Any]:
        """Pobierz ``GET /v2/capabilities`` (dekodery i kody języków)."""
        response = self._request("GET", "/v2/capabilities", name="capabilities")
        return response.json()

    def default_speaker_id(self) -> str | None:
        """Pierwszy głos z ``GET /v2/speakers`` albo ``None``, gdy lista pusta.

        Akceptujemy oba kształty odpowiedzi serwera: listę speakerów albo mapę
        z kluczem ``"speakers"`` (walidacja na granicy systemu).
        """
        response = self._request(
            "GET", "/v2/speakers", name="speakers", session_header=True
        )
        speakers = self._speakers_of(response.json())
        if not speakers:
            return None
        return speakers[0].get("id")

    def register_embedding(self, npy_bytes: bytes) -> str:
        """Zarejestruj embedding ``.npy`` przez ``POST /v2/speakers``; zwróć id głosu.

        Ciało (E4.U3 — zamknięta schema ``SpeakerCreateRequest`` z żywego
        serwera, engine/servers/api/openapi.json, dodatkowe właściwości = false):
        ``{"speaker_embedding_base64": b64, "speaker_embedding_name": "sz-<sha12>"}``,
        gdzie skrót to pierwsze 12 hexów sha256 pliku npy (DESIGN: mapa sha→id).
        Klucz ``name`` NIE ISTNIEJE w schemacie — dawny ``name`` dawał 422
        "additional property 'name'" (karta E4.U3). ``speaker_embedding_name``
        służy serwerowi tylko do etykiety (stem nazwy pliku); id w odpowiedzi
        wystawia serwer (``spk_<hex12>``, handle_create w src/server/speakers.cpp),
        a serwer sprawdza wymiar embeddingu (model: 192 float32; zły wymiar →
        400 z komunikatem). 400/422 → :class:`EngineError` z ``detail``
        (bez ponowienia).
        """
        sha256 = hashlib.sha256(npy_bytes).hexdigest()
        payload = {
            "speaker_embedding_base64": base64.b64encode(npy_bytes).decode("ascii"),
            "speaker_embedding_name": f"sz-{sha256[:SHA12_LENGTH]}",
        }
        response = self._request(
            "POST",
            "/v2/speakers",
            name="register_embedding",
            json_body=payload,
            session_header=True,
        )
        data = response.json()
        speaker_id = data.get("id") if isinstance(data, dict) else None
        if not speaker_id:
            raise EngineError(
                "register_embedding: serwer zwrócił odpowiedź bez pola 'id'",
                status_code=response.status_code,
            )
        return str(speaker_id)

    def generate(
        self,
        text: str,
        language: str,
        speaker: dict[str, str],
        seed: float | str,
        decoder: str | None = "keep2_plain",
        speaker_cfg_scale: float | None = None,
        laci: bool = False,
        max_tokens: int | None = None,
    ) -> tuple[bytes, dict[str, str]]:
        """Wygeneruj pcm przez strumieniowy ``POST /v2/generate``.

        Args:
            text: kwestia do wypowiedzenia.
            language: kod języka akceptowany przez serwer (np. ``pl``, ``en_us``).
            speaker: ``{"speaker_embedding_id": id}`` albo
                ``{"speaker_audio_base64": b64}`` (DESIGN: awaryjnie inline) —
                klucze trafiają do płaskiego pierwszego poziomu body (E0).
            seed: ziarno deterministycznej generacji.
            decoder: dekoder serwera, domyślnie ``keep2_plain``; ``None``
                (E4.U6: degradacja nie zna ani keep2_plain) NIE wysyła pola —
                serwer używa własnego domyślnego dekodera.
            speaker_cfg_scale: reference CFG z ciała żądania (E4.U6.M1,
                openapi ``speaker_cfg_scale``: number ≥ 0, default 1.0 = wył.);
                wartość ``None`` albo ``< 1.0`` NIE trafia do body — serwer
                zostaje przy swoim domyślnym wyłączonym CFG. Przy ``laci``
                pole jest pomijane BEZWARUNKOWO (reguła E4.U9.M1 nadpisuje
                regułę U6.M1: para ``laci`` + CFG≠1 = 400, a R14 i tak żąda 1).
            laci: strażnik LACI (E4.U9.M1) — do body wchodzi ``"laci": true``;
                wysyłamy go wyłącznie dla języków z ``laci_languages`` serwera
                (patrz ``app.laci_enabled_for``).
            max_tokens: jawny budżet ramek (openapi „Frame budget (null = the
                checkpoint's limit)"); ``None`` = default serwera (``--max``).

        Returns:
            ``(pcm_float32_le, nagłówki)`` — nagłówki to para klucz→wartość z
            odpowiedzi (klucze httpx znormalizowane do małych liter);
            ``x-audio-sample-rate`` niesie częstotliwość strumienia.

        Raises:
            EngineError: TransportError/5xx po jednym ponowieniu albo 4xx
                (``detail`` serwera przekazane bez ponowienia).

        Pierwszy bajt strumienia jest logowany jako ``ttfb_ms=`` (INFO).
        """
        # E4.U4: serwer ma seed zamknięty w uint32 (openapi.json:1231) — mod
        # SkyrimNet przysyła większe i dostawał żywe 422. Składamy modulo PRZED
        # zapisem do payloadu; handler echa tę samą wartość (app._coerce_seed).
        seed = normalize_seed(seed)
        # Żywy serwer ggml (kontrakt E0) ma pola speakera PŁASKO w body i odrzuca
        # dodatkową właściwość "speaker" (422 false-schema) — stąd **speaker, a nie
        # zagnieżdżony klucz (bug E3.U1, próba żywa 2026-11-15).
        payload = {
            "text": text,
            "language": language,
            "text_normalization": True,
            "speaker_mode": "embedding",
            "stream": True,
            "format": "pcm",
            "seed": seed,
            **speaker,
        }
        if decoder is not None:
            payload["decoder"] = decoder
        if laci:
            # E4.U9.M1 (R14): „LACI needs speaker_cfg_scale = controls_cfg_scale
            # = 1” — przy strażniku NIE wysyłamy speaker_cfg_scale nawet gdy
            # config podał > 1.0 (nadpisuje regułę U6.M1 „wysyłaj gdy ≥ 1.0”).
            payload["laci"] = True
        elif speaker_cfg_scale is not None and speaker_cfg_scale >= 1.0:
            # E4.U6.M1: oficjalny default Zyphry dla embeddingu to 1.5; <1.0 to
            # u nas "wyłączone" — pola nie wysyłamy (HTTP default serwera 1.0).
            payload["speaker_cfg_scale"] = speaker_cfg_scale
        if max_tokens is not None:
            # Jawny budżet ramek per żądanie (E4.U9.M1, faza 4); request_frame_budget
            # trzyma go w [150, 2000] = pod sufitem serwera (--max).
            payload["max_tokens"] = max_tokens
        response, pcm, ttfb_ms = self._run(
            lambda: self._build("POST", "/v2/generate", json_body=payload, session_header=True),
            stream=True,
            name="generate",
        )
        # Pusty strumień (serwer bez bajtów) nie ma TTFB — raportujemy 0.0.
        # chars= to surowiec kalibracji budżetu max_tokens (E4.U9.M1, faza 4).
        logger.info(
            "generate ttfb_ms=%.1f bytes=%d seed=%s chars=%d", ttfb_ms or 0.0, len(pcm), seed, len(text)
        )
        return pcm, dict(response.headers)

    # ---- transport z retry ----------------------------------------------------

    def _build(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        session_header: bool = False,
    ) -> httpx.Request:
        """Zbuduj nowe żądanie (odświeżane przy każdym ponowieniu)."""
        headers = {SESSION_HEADER: self.session_id} if session_header else {}
        return self._client.build_request(method, url, json=json_body, headers=headers)

    def _request(
        self,
        method: str,
        url: str,
        *,
        name: str,
        json_body: Any = None,
        session_header: bool = False,
    ) -> httpx.Response:
        """Żądanie nie-strumieniowe z retry; zwraca odpowied 2xx już odczytaną."""
        response, _, _ = self._run(
            lambda: self._build(method, url, json_body=json_body, session_header=session_header),
            stream=False,
            name=name,
        )
        return response

    def _run(
        self,
        build_request: Callable[[], httpx.Request],
        *,
        stream: bool,
        name: str,
    ) -> tuple[httpx.Response, bytes, float | None]:
        """Wykonaj operację: maks. ``MAX_ATTEMPTS`` prób, potem ``EngineError``.

        Ponawiamy wyłącznie ``httpx.TransportError`` (także błąd w trakcie
        konsumpcji strumienia) oraz statusy 5xx. 4xx oznaczają błąd po naszej
        stronie — ponowienie nic nie da, więc ``detail`` parsujemy i rzucamy
        od razu (nigdy ``raise_for_status`` na odpowiedzi błędu).

        Returns:
            ``(response, treść, ttfb_ms)``; ``treść`` to pełne bajty dla
            ``stream=False`` albo zgromadzony strumień dla ``stream=True``
            (``ttfb_ms`` mierzy czas do pierwszego nie-pustego chunka).
        """
        for attempt in range(1, MAX_ATTEMPTS + 1):
            request = build_request()
            started = time.monotonic()
            try:
                response = self._client.send(request, stream=stream)
                try:
                    if response.is_error:
                        # Ciało MUSI być odczytane przed rzuceniem — siedzi w nim
                        # "detail" z walidacją serwera (400/422/5xx).
                        response.read()
                        detail = self._detail_of(response)
                        if response.status_code >= 500 and attempt < MAX_ATTEMPTS:
                            logger.warning(
                                "%s: HTTP %d (próba %d/%d) — ponawiam",
                                name,
                                response.status_code,
                                attempt,
                                MAX_ATTEMPTS,
                            )
                            continue
                        raise EngineError(
                            f"{name}: serwer zwrócił HTTP {response.status_code}",
                            detail=detail,
                            status_code=response.status_code,
                        )
                    if not stream:
                        return response, response.content, None
                    chunks: list[bytes] = []
                    ttfb_ms: float | None = None
                    for chunk in response.iter_bytes(READ_CHUNK_BYTES):
                        if ttfb_ms is None and chunk:
                            ttfb_ms = (time.monotonic() - started) * 1000.0
                        chunks.append(chunk)
                    return response, b"".join(chunks), ttfb_ms
                finally:
                    if stream:
                        response.close()
            except httpx.TransportError as exc:
                if attempt >= MAX_ATTEMPTS:
                    raise EngineError(
                        f"{name}: silnik nieosiągalny po {attempt} próbach ({type(exc).__name__})",
                        detail=str(exc),
                    ) from exc
                logger.warning(
                    "%s: błąd transportu %s (próba %d/%d) — ponawiam",
                    name,
                    exc,
                    attempt,
                    MAX_ATTEMPTS,
                )
        raise AssertionError("nieosiągalne: pętla prób zawsze zwraca lub rzuca")

    # --- parsowanie odpowiedzi ----

    @staticmethod
    def _detail_of(response: httpx.Response) -> str | None:
        """Wyciągnij ``detail`` z JSON-a błędu; bez JSON-a zwróć surowy tekst."""
        try:
            data = response.json()
        except ValueError:
            return response.text or None
        if isinstance(data, dict) and "detail" in data:
            detail = data["detail"]
            if isinstance(detail, str):
                return detail
            # 422 bywa listą błędów walidacji — serializujemy, nie zgubimy nic.
            return repr(detail)
        return response.text or None

    @staticmethod
    def _speakers_of(data: Any) -> list[dict[str, Any]]:
        """Znormalizuj kształt odpowiedzi ``/v2/speakers`` do listy."""
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("speakers"), list):
            return data["speakers"]
        return []
