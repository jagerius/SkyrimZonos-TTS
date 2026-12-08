# SkyrimZonos — lokalne TTS ZONOS3-Mini (klonowanie głosu, PL/EN) dla mody SkyrimNet

**Przeczytaj w twoim języku:** [English](README.md) · [Polski](README.pl.md)

SkyrimZonos to lokalny serwer tekst-na-mowę dla mody
[SkyrimNet](https://www.nexusmods.com/skyrimspecialedition). Postaci grają z
*klonowanego* głosu (polski i angielski) na modelu Zyphra
[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini), w całości offline na twojej
karcie NVIDIA — bez chmury, bez telemetrii, bez opłat.

To dwa procesy na jednej maszynie, spięte skryptami PowerShell:

1. **`zonos3-server.exe`** — oficjalny silnik ggml-CUDA od Zyphry (wagi GGUF pobierane
   lokalnie), słucha na `127.0.0.1:1919`;
2. **`skyrimzonos`** — mały wrapper Python 3.12 / Gradio na `127.0.0.1:7864`, który
   przedstawi się modowi jako silnik **„Zonos (On a server you choose)"**, więc mod nie
   potrzebuje żadnych zmian.

Wrapper mówi dokładnie tę umowę, której oczekuje mod (29 slotów `generate_audio`,
`/gradio_api/call` + SSE) i dodaje cache klonów głosu, normalizację polskiego tekstu,
tłumaczenie kodów języka (`en-us` → `en_us`), bramkę VRAM przed startem oraz plik statusu
z pulsem.

---

## Wymagania

| Wymóg | Po co |
|---|---|
| GPU NVIDIA z ≥ 8 GB VRAM (rozwijano i mierzono na RTX 4090) | silnik TTS trzyma ~1,7 GiB VRAM gdy jest załadowany |
| CUDA Toolkit + MSVC (Visual Studio Build Tools, `vcvars64`) | budowa `zonos3.cpp` (ggml-CUDA, `sm_89`) |
| `git`, `cmake` ≥ 3.24, `cargo`+`rustc`, **`uv`**, Python 3.12 (`py -3.12`), **ffmpeg**, klient `hf` (Hugging Face CLI) | audytuje je `scripts\spike\env-check.ps1`, wywoływany przez `Setup.ps1` |
| PowerShell 5+ (Windows 10/11) | skrypty Setup/Start/Stop |
| ≥ 15 GB wolnego na dysku w katalogu projektu | wagi GGUF + clone + build |

`Setup.ps1` sprawdzi wszystko i powie dokładnie, czego brakuje.

## Szybki start

```powershell
git clone <this-repo> SkyrimZonos
cd SkyrimZonos
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Setup.ps1
```

`Setup.ps1` jest **wznawialny** — każdy krok pomija się, gdy jest już spełniony, więc po
poprawieniu narzędzi po prostu odpal go ponownie. Kolejno: audyt maszyny → pobranie wag
GGUF (`hf download Zyphra/ZONOS3-Mini …`, ~1,2 GB + opcjonalny pełny dekoder 2,2 GB) →
clone i budowa silnika CUDA → venv przez `uv` → asset ciszy → `config.yaml` z przykładu.
Log: `logs\setup.log`.

Potem start całości:

```powershell
start.bat
```

`start.bat` otwiera okno, odpala silnik (`:1919`), robi warm-up, a port wrappera
(`:7864`) wiąże się **dopiero po pełnej gotowości** — mod nigdy nie zobaczy
pół-produkcyjnego serwera. Okno zostaje otwarte i pokazuje logi; zamknięcie okna (albo
Ctrl+C) zatrzymuje **wszystko**, łącznie z silnikiem (pilnuje go Windows Job Object).
Prawidłowy start drukuje `start: OK` i adres. Z automatyzacji zatrzymuj przez `stop.bat`.

Warianty nieinteraktywne: `scripts\Start.ps1` / `scripts\Stop.ps1`.

## Podłączenie w SkyrimNet

1. Uruchom serwer aż zobaczysz `start: OK`.
2. W ustawieniach głosów mody ustaw **TTS Engine** na **Zonos (On a server you choose)**.
3. **Adres serwera:** `http://127.0.0.1:7864`
4. **Język:** `PL` albo `EN` (wrapper sam tłumaczy `en-us` od mody na kod `en_us`,
   którego wymaga silnik; surowe `en` jest przez silnik odrzucane).
5. Wskaż mody katalog **voice-samples** na twoje próbki referencyjne — wystarczy 16 kHz,
   mod i tak resampluje.
6. **Randomize Seed:** zostaw wyłączone; głosy ustawiaj **przed** załadowaniem save'a.

## Jak dodać głos

1. Wrzuć plik audio (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.opus`; referencja ≤ 60 s)
   do `voices/` — to twoje prywatne archiwum głosów (nigdy nie trafia do repo).
2. Opcjonalnie, żeby pierwszy raz nie czekać na CLI:

   ```
   engine\servers\ggml\build-cuda\Release\spk-encoder-cli.exe gguf\spk-encoder.gguf --audio voices\<stem>.wav voices\<stem>.embedding.npy --cpu
   ```

   Bez sidecara wrapper sam liczy embedding i trzyma go w `cache/embeddings/`.
3. Do gry głos wchodzi próbką z katalogu voice-samples mody. Dla pełnego pasma wrzuć
   dodatkowo **oryginał 44,1 kHz** do `samples/` pod **tym samym stemem nazwy**
   (`samples/hero.wav` dla `hero.wav` z mody): wrapper nadpisuje 16-kHz-owy downsample
   mody twoim pełnej jakości plikiem, co wywala aliasing z downsamplingu z referencji
   (`clone.samples_override: true`).

## Konfiguracja

`config.yaml` (tworzony przez Setup z [`config.example.yaml`](config.example.yaml));
każdą wartość nadpiszesz zmienną środowiskową `SZ_<SEKCJA>__<KLUCZ>`, np.:

```powershell
set SZ_SERVER__PORT=7999
set SZ_SPEED__MIN_FREE_VRAM_GB=6
start.bat
```

| Klucz | Domyślnie | Uwagi |
|---|---|---|
| `server.host` / `server.port` | `127.0.0.1` / `7864` | tylko pętla lokalna — nic nie wystaje do LAN |
| `engine.url` | `http://127.0.0.1:1919` | silnik ggml-CUDA |
| `engine.decoder` | `full_mr` | przy braku `gguf/zac.gguf` degradacja do `keep2_plain` |
| `clone.samples_override` | `true` | nadpisywanie z `samples/` po stemie nazwy |
| `clone.max_ref_seconds` | `60` | limit referencji |
| `speed.min_free_vram_gb` | `2.0` | bramka VRAM przed startem; `0` ją wyłącza |
| `speed.speaker_cfg_scale` | `1.5` | reference CFG (wyklucza się z `laci`) |
| `stability.laci` | `true` | głowa LACI: naprawia ogon-belkot i zapetlenie |
| `text.strip_bracket_tags` | `true` | wycina `[tagi]` z tekstu kwestii |
| `logging.dir` | `logs` | `skyrimzonos.log`, `status.json`, `pulse.log` |

## Osiągi (wyłącznie liczby zmierzone)

| Metryka | Wartość | Skąd |
|---|---|---|
| TTFB po rozgrzaniu (zdanie 2,87 s audio) | 78–110 ms | próba żywa |
| RTF średni pod obciążeniem GPU | 0,079 (próg < 1,0) | pomiar SPIKE-C2 |
| Warm-up na zimnym dekoderze | 3,6 s | próba żywa |
| `Stop.ps1` do zwolnienia portów | 1,41 s i 1,09 s (brama ≤ 10 s) | próba żywa |
| VRAM trzymanego silnika | ~1,7 GiB (przyrost 1749 MB) | próba żywa |

Czegokolwiek spoza tej tabeli — nie obiecujemy.

## Testy

Repo ma suite pytest (~50 plików) liczony przeciw fałszywemu silnikowi — bez GPU, wag i
pobierania:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Rozwiązywanie problemów

**Port 7864 (albo 1919) już używany.** `Start.ps1` nigdy nie porywa niczyjego portu —
wypisuje właściciela (`start: PORT 7864 (…) ZAJETY przez PID 12345 (python) …`) i kończy
się 1. Zabij ten proces (`stop.bat`, jeśli to nasz zestaw) i odpal ponownie.

**Start odmawia przez VRAM.** Bramka żąda ≥ `speed.min_free_vram_gb` wolnego na
najlepszym GPU. Zamknij inne aplikacje GPU, obniż wartość albo ustaw `0`, żeby ją wyłączyć;
nadpisanie doraźne: `set SZ_SPEED__MIN_FREE_VRAM_GB=1.5` przed `start.bat`. Task Manager
bywa optymistyczny względem `nvidia-smi` (rezerwacje WDDM).

**Start trwa 20–60 s i wygląda na zacięty.** To planowany warm-up; port wiąże się dopiero
po nim. `health` silnika odpowiada po ~12 s.

**Budowa silnika nie przechodzi.** `Setup.ps1` podaje `-DCUDAToolkit_ROOT` z
`SZ_CUDAToolkit_ROOT` / `CUDA_PATH` / standardowego `C:\Program Files\NVIDIA GPU Computing
Toolkit\CUDA\v*`. Jeśli CUDA leży gdzie indziej: `set SZ_CUDAToolkit_ROOT=D:\CUDA\v13.x` i
powtórz Setup. Log budowy: `logs\build-cuda.log`.

**Błędy 422/502 przy generowaniu.** Zajrzyj do `logs/status.json` (`last_error`,
`engine_health`, `free_vram_gb`) i `logs/pulse.log`; pełne ślady w `logs/skyrimzonos.log`,
a po stronie silnika `logs/engine.err.log` / `logs/wrapper.err.log`.

**Mod nie widzi serwera.** Otwórz `http://127.0.0.1:7864/health` w przeglądarce (powinno
być 200 `status ok`) i sprawdz adres w UI mody.

## Układ repo

```
src/skyrimzonos/      wrapper (apka Gradio, klient silnika, głosy, textprep, status)
scripts/              Setup.ps1 · Start.ps1 · Stop.ps1 · build-engine.ps1 · probe
scripts/spike/        helpery audytu i wag, wywoływane przez Setup/Start
tests/                suite pytest na fałszywym silniku (bez GPU)
assets/               cisza + referencja warm-upu
samples/              (twoje) nadpisania pełnego pasma, dopasowanie po stemie
voices/               (twoje) archiwum głosów
config.example.yaml   udokumentowana konfiguracja domyślna
```

## Licencje

Kod w tym repo jest na licencji MIT (patrz [`LICENSE`](LICENSE) i [`NOTICE`](NOTICE)).
Komponenty zewnetrzne sa sciagane przy budowie/uruchomieniu i zostaja przy wlasnych
licencjach:

| Komponent | Licencja |
|---|---|
| kod [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (`zonos3.cpp`) | MIT |
| wagi ZONOS3-Mini (`gguf/`, pobierane przez Setup) | Apache-2.0 (wg karty modelu) |
| `gradio` 5.38.2 | Apache-2.0 |
| `httpx`, `numpy` | BSD-3-Clause |
| `pyyaml` | MIT |
| `ggml` (submodul silnika) | MIT |
| `zyphra-textnorm`, `fusealign-multilingual` (submodule silnika) | MIT / Apache-2.0 |

`espeak-ng` (GPL-3.0) **nie jest używany**: wrapper nigdy nie woła trasy fonemizacji
silnika, a to ona ewentualnie dlopen'uje GPL-owy binarnik.

## Zastrzeżenie

To nieoficjalna, społecznościowa integracja, do użytku osobistego. Klonowanie cudzych
głosów jest na twojej odpowiedzialności — klonuj tylko głosy, do których masz prawa.
