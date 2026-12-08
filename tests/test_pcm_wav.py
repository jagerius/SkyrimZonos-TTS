"""Tests for pcm_f32le -> WAV conversion and WavWriter (E1.T4.M1).

Guards the classic pitfall: scaling ``* 32767`` must happen BEFORE
``astype(np.int16)`` — an unscaled cast destroys the signal. Container
invariants (mono, PCM-16, framerate, nframes) are read back with the
stdlib ``wave`` module, and a golden impulse pins byte-level determinism.
"""

from __future__ import annotations

import hashlib
import io
import wave

import numpy as np
import pytest

from skyrimzonos.audio_io import (
    F32_FRAME_BYTES,
    WavWriter,
    pcm_f32le_to_wav_bytes,
)

SAMPLE_RATE = 44100

#: Golden impulse (16 frames f32 LE): 1.0 at idx 3, 0.5 at idx 10, -2.0
#: (clip probe) at idx 12. sha256 of the WAV captured from a verified run;
#: the wave module is pure-Python little-endian, so bytes are stable.
GOLDEN_IMPULSE = np.zeros(16, dtype="<f4")
GOLDEN_IMPULSE[3] = 1.0
GOLDEN_IMPULSE[10] = 0.5
GOLDEN_IMPULSE[12] = -2.0
GOLDEN_SHA256 = "bb2b6a8db027e2694cecad77badc37d719288db642ab618e6bb410bc68e329be"


def sine_pcm(frequency: float, duration_s: float) -> bytes:
    """Mono float32-LE sine at 0.5 amplitude (engine-like stream body)."""
    n = int(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    return (0.5 * np.sin(2.0 * np.pi * frequency * t)).astype("<f4").tobytes()


def open_wav(wav_bytes: bytes) -> wave.Wave_read:
    return wave.open(io.BytesIO(wav_bytes), "rb")


def test_sine_container_metadata():
    """440 Hz, 0.25 s -> mono PCM-16 @ 44100 with ~11025 frames (±1%)."""
    pcm = sine_pcm(440.0, 0.25)
    wav = open_wav(pcm_f32le_to_wav_bytes(pcm))
    assert wav.getnchannels() == 1
    assert wav.getsampwidth() == 2
    assert wav.getframerate() == SAMPLE_RATE
    assert abs(wav.getnframes() - 11025) <= 11025 * 0.01
    frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    # Sanity: signal survived scaling (peak near 0.5 * 32767), not silence.
    assert np.max(np.abs(frames)) > 15000


def test_clip_scales_before_int16_cast():
    """2.0 must become +32767 — not cast-overflow garbage like -858993459."""
    samples = np.array([2.0, -2.0, 0.5, -1.5], dtype="<f4")
    wav = open_wav(pcm_f32le_to_wav_bytes(samples.tobytes()))
    frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    assert frames.tolist() == [32767, -32767, 16383, -32767]


def test_empty_pcm_yields_valid_zero_frame_wav():
    wav = open_wav(pcm_f32le_to_wav_bytes(b""))
    assert wav.getnframes() == 0
    assert wav.getnchannels() == 1
    assert wav.getsampwidth() == 2


@pytest.mark.parametrize("size", [1, 2, 3, 5, 6])
def test_pcm_length_not_multiple_of_four_raises(size: int):
    with pytest.raises(ValueError):
        pcm_f32le_to_wav_bytes(b"\x00" * size)


def test_wav_writer_three_chunks_sum_duration_and_readable_file(tmp_path):
    chunks = [b"\x00" * 12, b"\x00" * 8, b"\x00" * 20]  # 10 frames total
    sciezka = tmp_path / "out.wav"
    writer = WavWriter(sciezka)
    for chunk in chunks:
        writer.write(chunk)
    duration = writer.finish()
    expected_frames = sum(len(chunk) for chunk in chunks) // F32_FRAME_BYTES
    assert duration == pytest.approx(expected_frames / SAMPLE_RATE)
    assert sciezka.exists()
    wav = wave.open(str(sciezka), "rb")
    assert wav.getnframes() == 10
    assert wav.getframerate() == SAMPLE_RATE
    expected = pcm_f32le_to_wav_bytes(b"".join(chunks))
    assert sciezka.read_bytes() == expected


def test_golden_impulse_sha256_stable_across_two_calls():
    first = pcm_f32le_to_wav_bytes(GOLDEN_IMPULSE.tobytes())
    second = pcm_f32le_to_wav_bytes(GOLDEN_IMPULSE.tobytes())
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()
    assert hashlib.sha256(first).hexdigest() == GOLDEN_SHA256


def test_wav_writer_rejects_bad_chunk_and_double_finish(tmp_path):
    writer = WavWriter(tmp_path / "out.wav")
    with pytest.raises(ValueError):
        writer.write(b"\x00" * 7)
    writer.write(b"\x00" * 4)
    writer.finish()
    with pytest.raises(ValueError):
        writer.finish()
    with pytest.raises(ValueError):
        writer.write(b"\x00" * 4)


def test_wav_writer_no_chunks_finishes_empty(tmp_path):
    sciezka = tmp_path / "empty.wav"
    writer = WavWriter(sciezka)
    assert writer.finish() == 0.0
    wav = wave.open(str(sciezka), "rb")
    assert wav.getnframes() == 0
