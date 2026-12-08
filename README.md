# SkyrimZonos — ZONOS3-Mini TTS (voice cloning, PL/EN) for the SkyrimNet mod

**Read this in your language:** [English](README.md) · [Polski](README.pl.md)

SkyrimZonos is a local text-to-speech server for the
[SkyrimNet](https://www.nexusmods.com/skyrimspecialedition) mod. It speaks NPC dialogue
with a *cloned* voice (Polish and English) using Zyphra's
[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) model, running fully offline on
your own NVIDIA GPU — no cloud API, no telemetry, no license fees.

It is two processes on one machine, wired together by PowerShell scripts:

1. **`zonos3-server.exe`** — the official ggml-CUDA engine from Zyphra (weights GGUF,
   downloaded locally), listens on `127.0.0.1:1919`;
2. **`skyrimzonos`** — a small Python 3.12 / Gradio wrapper on `127.0.0.1:7864` that
   presents itself to the mod as the **"Zonos (On a server you choose)"** engine, so the
   mod needs no changes at all.

The wrapper speaks the exact contract the mod expects (29 `generate_audio` slots,
`/gradio_api/call` + SSE), adds voice-cloning cache, text normalisation for Polish,
language-code translation (`en-us` → `en_us`), a VRAM pre-flight gate and a heartbeat
status file.

---

## Requirements

| Requirement | Why |
|---|---|
| NVIDIA GPU with ≥ 8 GB VRAM (developed and measured on an RTX 4090) | the TTS engine keeps ≈ 1.7 GiB of VRAM while loaded |
| CUDA Toolkit + MSVC (Visual Studio Build Tools, `vcvars64`) | building `zonos3.cpp` (ggml-CUDA, `sm_89`) |
| `git`, `cmake` ≥ 3.24, `cargo`+`rustc`, **`uv`**, Python 3.12 (`py -3.12`), **ffmpeg**, the `hf` client (Hugging Face CLI) | audited by `scripts\spike\env-check.ps1`, run by `Setup.ps1` |
| PowerShell 5+ (Windows 10/11) | the Setup/Start/Stop scripts |
| ≥ 15 GB free disk space in the project folder | GGUF weights + engine clone + build |

`Setup.ps1` audits all of these and tells you exactly what is missing.

## Quick start

```powershell
git clone <this-repo> SkyrimZonos
cd SkyrimZonos
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Setup.ps1
```

`Setup.ps1` is **resumable** — every step is skipped when already satisfied, so just run
it again after fixing a tool. It: audits the machine → downloads the GGUF weights
(`hf download Zyphra/ZONOS3-Mini …`, ≈ 1.2 GB + optional 2.2 GB full decoder) → clones
and builds the CUDA engine → creates the `.venv` with `uv` → generates the silence asset
→ writes `config.yaml` from the example. Log: `logs\setup.log`.

Then start everything:

```powershell
start.bat
```

`start.bat` opens a window, starts the engine (`:1919`), warms it up, then binds the
wrapper (`:7864`) **only after it is fully ready** — so the mod never sees a half-started
server. The window stays open and shows the logs; closing the window (or Ctrl+C) stops
**everything**, including the engine. A successful start prints `start: OK` and the
address. To stop from automation instead: `stop.bat`.

Non-interactive equivalents: `scripts\Start.ps1` / `scripts\Stop.ps1`.

## Hooking it up in SkyrimNet

1. Start the server until you see `start: OK`.
2. In the mod's voice settings, set **TTS Engine** to **Zonos (On a server you choose)**.
3. **Server address:** `http://127.0.0.1:7864`
4. **Language:** `PL` or `EN` (the wrapper translates the mod's `en-us` into the
   `en_us` code the engine requires; raw `en` is rejected by the engine).
5. Point the mod's **voice-samples** folder at your voice references — 16 kHz files are
   enough, the mod resamples anyway.
6. **Randomize Seed:** leave disabled; configure voices *before* loading a save.

## Adding a voice

1. Drop an audio file (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.opus`; reference
   ≤ 60 s) into `voices/` — that folder is your private voice archive (never committed).
2. Optional, to skip the first-run CLI computation:

   ```
   engine\servers\ggml\build-cuda\Release\spk-encoder-cli.exe gguf\spk-encoder.gguf --audio voices\<stem>.wav voices\<stem>.embedding.npy --cpu
   ```

   Without the sidecar the wrapper computes the embedding itself and caches it in
   `cache/embeddings/`.
3. In the game the voice arrives as a sample in the mod's voice-samples folder. For full
   bandwidth, also drop the **44.1 kHz original** into `samples/` under the **same file
   stem** (`samples/hero.wav` for the mod's `hero.wav`): the wrapper overrides the mod's
   16 kHz downsample with your full-quality file, which avoids the aliasing the mod's
   resample would otherwise push into the speaker embedding
   (`clone.samples_override: true`).

## Configuration

`config.yaml` (created by Setup from [`config.example.yaml`](config.example.yaml)); every
value can be overridden by an environment variable `SZ_<SECTION>__<KEY>`, e.g.:

```powershell
set SZ_SERVER__PORT=7999
set SZ_SPEED__MIN_FREE_VRAM_GB=6
start.bat
```

| Key | Default | Notes |
|---|---|---|
| `server.host` / `server.port` | `127.0.0.1` / `7864` | loopback only — nothing is exposed to the LAN |
| `engine.url` | `http://127.0.0.1:1919` | the ggml-CUDA engine |
| `engine.decoder` | `full_mr` | falls back to `keep2_plain` when `gguf/zac.gguf` is absent |
| `clone.samples_override` | `true` | `samples/` override by file stem |
| `clone.max_ref_seconds` | `60` | reference audio cap |
| `speed.min_free_vram_gb` | `2.0` | pre-flight VRAM gate; `0` disables it |
| `speed.speaker_cfg_scale` | `1.5` | reference CFG (mutually exclusive with `laci`) |
| `stability.laci` | `true` | LACI head: fixes tail gibberish / repetition |
| `text.strip_bracket_tags` | `true` | strips `[bracket]` tags from mod dialogue |
| `logging.dir` | `logs` | `skyrimzonos.log`, `status.json`, `pulse.log` |

## Measured, not promised

| Metric | Value | Source |
|---|---|---|
| TTFB after warm-up (2.87 s sentence) | 78–110 ms | live trial |
| Average RTF under GPU load | 0.079 (gate < 1.0) | SPIKE-C2 measurement |
| Warm-up on a cold decoder | 3.6 s | live trial |
| `Stop.ps1` until ports are free | 1.41 s / 1.09 s (gate ≤ 10 s) | live trial |
| VRAM held by the loaded engine | ≈ 1.7 GiB (1749 MB delta) | live trial |

Anything not in this table is not a promise.

## Tests

The repository ships a pytest suite (≈ 50 files) that runs against a fake engine — no
GPU, no weights, no download needed:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Troubleshooting

**Port 7864 (or 1919) already used.** `Start.ps1` never steals a port — it prints the
owner (`start: PORT 7864 (…) ZAJETY przez PID 12345 (python) …`) and exits 1. Kill that
process (`stop.bat` if it is ours) and start again.

**Start refuses to run because of VRAM.** The gate demands ≥ `speed.min_free_vram_gb`
free on the best GPU. Close other GPU apps, lower the value, or set it to `0` to disable
the gate; one-off override: `set SZ_SPEED__MIN_FREE_VRAM_GB=1.5` before `start.bat`.
Task Manager is often optimistic compared with `nvidia-smi` (WDDM reservations).

**Start takes 20–60 s and looks stuck.** That is the planned warm-up; the port is bound
only afterwards. Engine `health` answers after ≈ 12 s.

**Engine build fails.** `Setup.ps1` passes `-DCUDAToolkit_ROOT` from `SZ_CUDAToolkit_ROOT`
/ `CUDA_PATH` / the standard `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*`.
If your CUDA lives elsewhere: `set SZ_CUDAToolkit_ROOT=D:\CUDA\v13.x` and re-run Setup.
Build log: `logs\build-cuda.log`.

**422/502 while generating.** Check `logs/status.json` (`last_error`, `engine_health`,
`free_vram_gb`) and `logs/pulse.log`; full traces in `logs/skyrimzonos.log`, engine side
in `logs/engine.err.log` / `logs/wrapper.err.log`.

**The mod does not see the server.** Open `http://127.0.0.1:7864/health` in a browser
(should be 200 `status ok`) and re-check the address in the mod's UI.

## Repository layout

```
src/skyrimzonos/      wrapper (Gradio app, engine client, voices, textprep, status)
scripts/              Setup.ps1 · Start.ps1 · Stop.ps1 · build-engine.ps1 · probes
scripts/spike/        env and weight-check helpers called by Setup/Start
tests/                pytest suite against a fake engine (no GPU needed)
assets/               silence + warm-up reference audio
samples/              (yours) full-bandwidth overrides, matched by file stem
voices/               (yours) your voice archive
config.example.yaml   documented default configuration
```

## Licenses

Your code in this repository is MIT licensed (see [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE)). Third-party components are pulled in at build/run time and keep
their own licenses:

| Component | License |
|---|---|
| [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) code (`zonos3.cpp`) | MIT |
| ZONOS3-Mini weights (`gguf/`, downloaded by Setup) | Apache-2.0 (per the model card) |
| `gradio` 5.38.2 | Apache-2.0 |
| `httpx`, `numpy` | BSD-3-Clause |
| `pyyaml` | MIT |
| `ggml` (engine submodule) | MIT |
| `zyphra-textnorm`, `fusealign-multilingual` (engine submodules) | MIT / Apache-2.0 |

`espeak-ng` (GPL-3.0) is **not** used: the wrapper never calls the engine's phonemization
route, which is the only place it could be dlopen'd.

## Disclaimer

This is an unofficial, community-maintained integration made with Zyphra's permission for
personal use. Voice cloning of third-party voices is your responsibility — only clone
voices you have the rights to.
