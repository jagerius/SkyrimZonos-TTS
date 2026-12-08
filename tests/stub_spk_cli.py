#!/usr/bin/env python3
"""Deterministic stand-in for ``spk-encoder-cli.exe`` (E2.T2.M1 tests only).

Mirrors the real usage line verbatim::

    spk-encoder-cli <spk-encoder.gguf> --audio <ref.mp3|pcm.npy> <out.npy> [--dump-dir DIR] [--gpu|--cpu]

and accepts exactly that argv shape, but ignores everything except the
``--audio`` input and the positional ``<out.npy>``: it writes a valid
float32 ``(192,)`` ``.npy`` whose values are derived from
``sha256(audio bytes)``, so the same clip always yields the same embedding
and different clips yield different ones (stdlib only, no numpy).

Test-control environment variables (all optional):

``STUB_SPK_COUNTER``
    Append the full argv (one call per line) to this file — lets tests
    assert how many times the "CLI" actually ran.
``STUB_SPK_FAIL``
    Any value: print to stderr and exit 2 without writing output.
``STUB_SPK_SLEEP``
    Float seconds to sleep before writing — drives the timeout path.
``STUB_SPK_JUNK``
    Any value: write non-npy garbage to the output instead of a vector.
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys
import time
from pathlib import Path

VECTOR_SIZE = 192


def parse_args(argv: list[str]) -> tuple[str | None, str]:
    """Return ``(audio_path, out_path)`` from spk-encoder-cli-shaped argv.

    Positionals are ``[model, out]`` (the usage puts ``<out.npy>`` after the
    ``--audio`` value); ``--dump-dir`` consumes its value, ``--gpu``/``--cpu``
    and any other bare flag is ignored.
    """
    audio: str | None = None
    positionals: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--audio":
            index += 1
            audio = argv[index] if index < len(argv) else None
        elif token == "--dump-dir":
            index += 1  # value is ours to ignore
        elif token.startswith("--"):
            pass
        else:
            positionals.append(token)
        index += 1
    out = positionals[-1] if positionals else ""
    return audio, out


def embedding_bytes(audio_data: bytes) -> bytes:
    """Deterministic (192,) float32 .npy buffer derived from sha256(audio).

    Halves 0..95 come from the clip digest itself, halves 96..191 from the
    digest of that digest — so the vector is a pure function of the clip
    and visibly differs between clips.
    """
    digest = hashlib.sha256(audio_data).digest()
    second = hashlib.sha256(digest).digest()
    values = [
        int.from_bytes(digest[i * 2 : i * 2 + 2], "little") / 65535.0 - 0.5
        for i in range(VECTOR_SIZE // 2)
    ] + [
        int.from_bytes(second[i * 2 : i * 2 + 2], "little") / 65535.0 - 0.5
        for i in range(VECTOR_SIZE // 2)
    ]
    payload = struct.pack(f"<{VECTOR_SIZE}f", *values)
    header_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (192,), }"
    # numpy pads the header so the data block starts at a 64-byte multiple.
    pad = 64 - (10 + len(header_dict) + 1) % 64
    header = (header_dict + " " * (pad - 1) + "\n").encode("latin-1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload


def main(argv: list[str]) -> int:
    counter = os.environ.get("STUB_SPK_COUNTER")
    if counter:
        with open(counter, "a", encoding="utf-8") as log:
            log.write("\x1f".join(argv) + "\n")
    audio, out = parse_args(argv)
    if os.environ.get("STUB_SPK_FAIL"):
        print("stub_spk_cli: forced failure", file=sys.stderr)
        return 2
    if os.environ.get("STUB_SPK_SLEEP"):
        time.sleep(float(os.environ["STUB_SPK_SLEEP"]))
    if not out:
        print("stub_spk_cli: missing <out.npy> positional", file=sys.stderr)
        return 2
    if os.environ.get("STUB_SPK_JUNK"):
        Path(out).write_bytes(b"not an npy at all")
        return 0
    if not audio or not os.path.isfile(audio):
        print(f"stub_spk_cli: audio input not found: {audio!r}", file=sys.stderr)
        return 2
    Path(out).write_bytes(embedding_bytes(Path(audio).read_bytes()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
