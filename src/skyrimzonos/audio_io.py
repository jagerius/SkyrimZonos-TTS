"""Konwersja surowego PCM float32 LE na kontener WAV mono PCM-16 (E1.T4.M1).

API: :func:`pcm_f32le_to_wav_bytes` (one-shot, w pamięci) oraz
:class:`WavWriter` (składanie chunków strumienia i zapis do pliku).

Wstup to zawsze surowe ciało ``float32`` little-endian (format strumienia
serwera ZONOS3 ggml); długość musi być wielokrotnością 4 bajtów, inaczej
``ValueError``. Wyjście to mono PCM-16 (``sampwidth=2``) kontenerowane
modułem :mod:`wave`; bez resamplingu, stereo i float WAV.
"""
from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

#: Rozmiar jednej ramki wejściowego pcm (float32 LE) w bajtach.
F32_FRAME_BYTES = 4

#: Docelowa szerokość próbki kontenera WAV: PCM-16 = 2 bajty.
PCM16_SAMPLE_WIDTH = 2

#: Kontener zawsze mono (DESIGN: serwer zwraca mono).
NCHANNELS = 1

#: Natywna częstotliwość próbkowania strumienia ZONOS3.
DEFAULT_SAMPLE_RATE = 44100

#: Dodatnia pełna skala int16; clip dolny to -INT16_SCALE dla symetrii.
INT16_SCALE = 32767


def _validate_pcm_length(pcm: bytes, caller: str) -> None:
    """Sprawdź, że ``pcm`` mieści całkowitą liczbę ramek float32 LE."""
    if len(pcm) % F32_FRAME_BYTES != 0:
        raise ValueError(
            f"{caller}: długość pcm {len(pcm)} B nie jest wielokrotnością "
            f"{F32_FRAME_BYTES} B (ramka float32 LE)"
        )


def _validate_sample_rate(sample_rate: int, caller: str) -> None:
    """Częstotliwość musi być dodatnia (nagłówek WAV tego wymaga)."""
    if sample_rate <= 0:
        raise ValueError(f"{caller}: sample_rate musi być > 0, dostał {sample_rate}")


def pcm_f32le_to_int16_bytes(pcm: bytes) -> bytes:
    """Przelicz surowy pcm float32 LE na ciało PCM-16 LE (mono).

    Kolejność krytyczna: NaN/inf mapowane deterministycznie, clip do
    ``[-1, 1]``, skala ``* 32767`` PRZED ``astype(np.int16)`` — rzut
    nieskalowanych floatów stłukłby cały dźwięk do zera przy rzucie.
    """
    _validate_pcm_length(pcm, "pcm_f32le_to_int16_bytes")
    values = np.frombuffer(pcm, dtype="<f4")
    # Silnik potrafi wypuścić NaN/inf; mapujemy je przed clipem, bo
    # astype(int16) na NaN dajeśmieci zależne od platformy (brak determinizmu).
    values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(values, -1.0, 1.0)
    return (clipped * INT16_SCALE).astype(np.int16).tobytes()


def pcm_f32le_to_wav_bytes(pcm: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Zawij surowy pcm float32 LE w bajty WAV mono PCM-16.

    Wejście: ``pcm`` — ciało float32 LE, długość ⋅ 4 B; ``sample_rate`` > 0.
    Wyjście: kompletne bajty WAV (RIFF + fmt + data), pusty ``pcm`` daje
    poprawny plik z ``nframes == 0``. Wyjątki: ``ValueError`` na złej
    długości pcm lub nie-dodatniej częstotliwości.
    """
    _validate_sample_rate(sample_rate, "pcm_f32le_to_wav_bytes")
    frames = pcm_f32le_to_int16_bytes(pcm)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        # Kolejność wg dokumentacji modułu: parametry PRZED klatkami;
        # nframes ustawiamy jawnie, żeby nie zależeć od wnioskowania nagłówka.
        wav.setnchannels(NCHANNELS)
        wav.setsampwidth(PCM16_SAMPLE_WIDTH)
        wav.setframerate(sample_rate)
        wav.setnframes(len(frames) // PCM16_SAMPLE_WIDTH)
        wav.writeframes(frames)
    return buffer.getvalue()


class WavWriter:
    """Dokleja chunki surowego pcm float32 LE i zapisuje je do pliku WAV.

    Trzymanie ciał w pamięci jest zamierzone: próbek <60 s to ok. 176 kB/s,
    a rozmiar bufora jest liniowy od długości generacji. ``write`` po
    ``finish`` (i podwójne ``finish``) to ``ValueError``.
    """

    def __init__(
        self, sciezka: str | Path, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> None:
        _validate_sample_rate(sample_rate, "WavWriter")
        self._sciezka = Path(sciezka)
        self._sample_rate = int(sample_rate)
        self._chunks: list[bytes] = []
        self._nframes = 0
        self._finished = False

    @property
    def nframes(self) -> int:
        """Liczba dotychczas przyjętych ramek (jedna ramka = 1 sampel mono)."""
        return self._nframes

    def write(self, pcm_chunk: bytes) -> None:
        """Zaakceptuj chunk pcm float32 LE; długość musi ⋅ 4 B (``ValueError``)."""
        if self._finished:
            raise ValueError("WavWriter.write: plik już zamknięty finish()")
        _validate_pcm_length(pcm_chunk, "WavWriter.write")
        self._chunks.append(bytes(pcm_chunk))
        self._nframes += len(pcm_chunk) // F32_FRAME_BYTES

    def finish(self) -> float:
        """Zapisz nagłówek RIFF + ciała do pliku; zwróć czas trwania w sekundach.

        Czas to ``nframes / sample_rate``; brak chunków daje poprawny pusty
        WAV i ``0.0``.
        """
        if self._finished:
            raise ValueError("WavWriter.finish: wywołane już wcześniej")
        self._finished = True
        wav_bytes = pcm_f32le_to_wav_bytes(
            b"".join(self._chunks), sample_rate=self._sample_rate
        )
        self._chunks.clear()
        self._sciezka.write_bytes(wav_bytes)
        return self._nframes / self._sample_rate
