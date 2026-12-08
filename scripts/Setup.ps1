#Requires -Version 5.1
<#
.SYNOPSIS
    Setup SkyrimZonos: audyt + wagi + clone + build CUDA + venv + assety + config (resume-friendly, E4.T1.M1+M2).
.DESCRIPTION
    Wzorcow higgs3: kazdy krok jest pomijany, gdy warunek jest juz speliony, wiec
    skrypt wolno powtarzac dowolna liczbe razy. Kroki M1+M2:
      1) audyt narzedzi - wywoluje istniejacy scripts/spike/env-check.ps1 (jego logika),
      2) wykrycie klienta `hf` (brak = komunikat co zainstalowac, NIE instalujemy sami),
      3) wagi GGUF - scripts/spike/weights-check.ps1; przy braku/damazu `hf download`
         (hf sam wznawia przerwane pobieranie) i ponowna weryfikacja,
      4) clone engine/ - TYLKO gdy katalogu brak (resume nie naprawia polklapanek),
      5) build CUDA + generowany scripts/engine-paths.ps1 - skrypt build-engine.ps1
         (pelny skip, gdy executale juz sa; nie buduje przy kazdym starcie),
      6) venv - skip, gdy scripts/probe-gradio.ps1 przechodzi (probe plikowy, bo
         `python -c` blokowane); inaczej uv venv 3.12.10 + uv pip install -e ".[dev]",
      7) asset assets/silence_250ms.wav przez ffmpeg (E1.T5), gdy pliku brak,
      8) config.yaml = kopia config.example.yaml, gdy config.yaml nie istnieje,
      9) (E4.U9.M1) walidacja glow LACI (engine\assets\laci_heads\*.json: plik +
         pole "model") - brak = TYLKO WARN,Setup NIGDY nie pada z tego powodu.
    Linie krokow dopisuje z timestampem do logs/setup.log. Setup NIE startuje zadnych
    procesow ani niczego z GPU (to Start.ps1 / E4.T2). Dziala wywolany z dowolnego
    katalogu: wszystkie sciezki z $PSScriptRoot; cd wylacznie lokalne (Push/Pop wokol uv).
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Setup.ps1
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Set-PSDebug -Strict

# config.ps1 trzyma stale (repo root, porty, katalogi, HF_REPO, GGUF_FILES).
. (Join-Path $PSScriptRoot 'config.ps1')

$SetupLogPath = Join-Path $LogsDir 'setup.log'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Write-LogLine {
    # Dopisuje jedna linie do logs/setup.log z timestampem (UTF-8 bez BOM).
    param([string]$Message)
    if (-not (Test-Path -LiteralPath $LogsDir)) {
        New-Item -ItemType Directory -Path $LogsDir | Out-Null
    }
    $line = "{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    [System.IO.File]::AppendAllText($SetupLogPath, $line + "`r`n", $utf8NoBom)
}

function Write-Step {
    param([string]$Message)
    Write-Output "[STEP] $Message"
    Write-LogLine $Message
}

function Write-Ok {
    param([string]$Message)
    Write-Output "[OK]   $Message"
    Write-LogLine $Message
}

function Write-Fail {
    param([string]$Message)
    Write-Output "[FAIL] $Message"
    Write-LogLine $Message
}

function Write-Warn {
    # E4.U6.M1: linia WARN (setup.log + wypis) dla degradacji opcjonalnych.
    param([string]$Message)
    Write-Output "[WARN] $Message"
    Write-LogLine $Message
}

# --- Krok 1: audyt maszyny (logika zyje w scripts/spike/env-check.ps1 - nie powtarzac jej) ---
Write-Step 'audyt: scripts/spike/env-check.ps1'
& (Join-Path $PSScriptRoot 'spike\env-check.ps1')
if ($LASTEXITCODE -ne 0) {
    Write-Fail ('audyt: env-check.ps1 exit {0} - napraw narzedzia (raport: docs/spike-c1-env.md) i powtorz Setup' -f $LASTEXITCODE)
    exit 1
}
Write-Ok 'audyt: satisfied'

# --- Krok 2: klient hf (wymagany do pobrania wag; przy braku - tylko instrukcja) ---
Write-Step 'wykrycie: hf (huggingface_hub CLI)'
$hfCmd = Get-Command hf -ErrorAction SilentlyContinue
if (-not $hfCmd) {
    Write-Fail 'wykrycie: brak hf w PATH. Zainstaluj recznie: uv tool install hf (skrypt tego nie odpala) i powtorz Setup'
    exit 1
}
Write-Ok ('wykrycie: satisfied ({0})' -f $hfCmd.Source)

# --- Krok 3: wagi GGUF (E4.U6.M1: pelny dekoder gguf/zac.gguf jest OPCJONALNY;
#     jego brak/uszkodzenie to degradacja wrapper do keep2_plain, nie blad Setup) ---
$weightsCheck = Join-Path $PSScriptRoot 'spike\weights-check.ps1'
Write-Step 'wagi: scripts/spike/weights-check.ps1'
& $weightsCheck
if ($LASTEXITCODE -eq 0) {
    if (Test-Path -LiteralPath $ZacGguf) {
        Write-Ok 'wagi: satisfied (wymagane GGUF + pelny dekoder OK - pobieranie pominieta)'
    } else {
        Write-Step 'wagi: hf download gguf/zac.gguf (opcjonalny pelny dekoder; hf sam wznawia)'
        $zacArgs = @('download', $HfRepo, 'gguf/zac.gguf', '--local-dir', $RepoRoot)
        & $hfCmd.Source @zacArgs
        if ($LASTEXITCODE -eq 0) {
            Write-Ok 'wagi: pelny dekoder gguf/zac.gguf pobrany i zweryfikowany przez hf'
        } else {
            Write-Warn ('wagi: WARN hf download gguf/zac.gguf exit {0} - Setup KONTYNUUJE, wrapper spadnie na keep2_plain' -f $LASTEXITCODE)
        }
    }
} else {
    Write-Step ('wagi: pobieranie hf download {0} (hf sam wznawia przerwane transfer)' -f $HfRepo)
    $hfArgs = @('download', $HfRepo)
    foreach ($w in $GgufFiles) { $hfArgs += $w.HfPath }
    $hfArgs += @('--local-dir', $RepoRoot)
    & $hfCmd.Source @hfArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Fail ('wagi: hf download exit {0} - powtorz Setup (hf wznawia od miejsca przerwania)' -f $LASTEXITCODE)
        exit 1
    }
    # weights-check padl mogl rowniez uszkodzony zac.gguf - tu go naprawiamy;
    # awaria tego pobrania = WARN (degradacja), nie blad instalacji (karta U6).
    Write-Step 'wagi: hf download gguf/zac.gguf (opcjonalny pelny dekoder)'
    $zacArgs = @('download', $HfRepo, 'gguf/zac.gguf', '--local-dir', $RepoRoot)
    & $hfCmd.Source @zacArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Warn ('wagi: WARN hf download gguf/zac.gguf exit {0} - wrapper spadnie na keep2_plain' -f $LASTEXITCODE)
    }
    Write-Step 'wagi: ponowna weryfikacja weights-check.ps1'
    & $weightsCheck
    if ($LASTEXITCODE -ne 0) {
        Write-Fail ('wagi: weights-check.ps1 exit {0} po pobraniu - plik zly/uszkodzony, usun go i powtorz Setup' -f $LASTEXITCODE)
        exit 1
    }
    Write-Ok 'wagi: pobrane i zweryfikowane'
}

# --- Krok 4 (PLAN sekcja 5): clone silnika (resume: brak katalogu = clone; nie naprawiamy) ---
Write-Step 'clone: engine/'
if (Test-Path -LiteralPath $EngineDir) {
    Write-Ok 'clone: satisfied (engine/ istnieje - pominieta)'
} else {
    Write-Step ('clone: git clone --recurse-submodules {0} -> engine/' -f $EngineRepo)
    $cloneLog = Join-Path $LogsDir 'clone-engine.log'
    & $env:ComSpec /c "git clone --recurse-submodules ""$EngineRepo"" ""$EngineDir"" >> ""$cloneLog"" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-Fail ('clone: git clone exit {0} (log: logs/clone-engine.log) - usun katalog engine/ i powtorz Setup (resume nie naprawia polklapanego clone)' -f $LASTEXITCODE)
        exit 1
    }
    Write-Ok 'clone: engine/ gotowy'
}

# --- Krok 5 (PLAN sekcja 6): build CUDA + generowany scripts/engine-paths.ps1 ---
Write-Step 'build: scripts/build-engine.ps1'
& (Join-Path $PSScriptRoot 'build-engine.ps1')
if ($LASTEXITCODE -ne 0) {
    Write-Fail ('build: build-engine.ps1 exit {0} - patrz linie [FAIL] wyzej oraz logs/build-cuda.log' -f $LASTEXITCODE)
    exit 1
}
Write-Ok 'build: satisfied (executale silnika na dysku, scripts/engine-paths.ps1 aktualny)'

# --- Krok 6 (PLAN sekcja 7): venv (skip, gdy probe gradio przechodzi) ---
Write-Step 'venv: scripts/probe-gradio.ps1'
$probePs1 = Join-Path $PSScriptRoot 'probe-gradio.ps1'
$probeOut = & $probePs1
$probeRc  = $LASTEXITCODE
if ($probeRc -eq 0) {
    Write-Ok ('venv: satisfied ({0})' -f (($probeOut | Out-String).Trim() -replace "`r?`n", ' | '))
} else {
    Write-Step 'venv: uv venv --python 3.12 .venv + uv pip install -e ".[dev]"'
    $VenvDir = Join-Path $RepoRoot '.venv'
    $VenvPy  = Join-Path $VenvDir 'Scripts\python.exe'
    Push-Location $RepoRoot
    try {
        if (-not (Test-Path -LiteralPath $VenvPy)) {
            # 3.12 without a patch-level pin: uv pobierze najnowszy dostepny 3.12.
            & $env:ComSpec /c 'uv venv --python 3.12 .venv 2>&1'
            if ($LASTEXITCODE -ne 0) {
                Write-Fail ('venv: uv venv exit {0}' -f $LASTEXITCODE)
                exit 1
            }
        }
        & $env:ComSpec /c "uv pip install --python ""$VenvPy"" -e "".[dev]"" 2>&1"
        if ($LASTEXITCODE -ne 0) {
            Write-Fail ('venv: uv pip install exit {0} - powtorz Setup (uv sam wznawia pobieranie)' -f $LASTEXITCODE)
            exit 1
        }
        # Udokumentowana pulapka (E1.T3.M1): gradio 5.38.2 importuje `requests`, mimo ze
        # METADATA go nie deklaruje (migracja na httpx) - czysty venv padal na ModuleNotFoundError.
        & $env:ComSpec /c "uv pip install --python ""$VenvPy"" requests 2>&1"
        if ($LASTEXITCODE -ne 0) {
            Write-Fail ('venv: uv pip install requests exit {0}' -f $LASTEXITCODE)
            exit 1
        }
    }
    finally {
        Pop-Location
    }
    Write-Step 'venv: ponowny probe-gradio.ps1'
    $probeOut = & $probePs1
    $probeRc  = $LASTEXITCODE
    if ($probeRc -ne 0) {
        Write-Fail 'venv: probe gradio wciaz pada po instalacji - patrz linie probe powyzej oraz docs/spike-c1.md'
        exit 1
    }
    Write-Ok ('venv: utworzony i probe przechodzi ({0})' -f (($probeOut | Out-String).Trim() -replace "`r?`n", ' | '))
}

# --- Krok 7 (PLAN sekcja 8): assety - silence wav przez ffmpeg (polecenie z E1.T5) ---
$silenceWav = Join-Path $RepoRoot 'assets\silence_250ms.wav'
Write-Step 'assets: assets/silence_250ms.wav'
if (Test-Path -LiteralPath $silenceWav) {
    Write-Ok 'assets: satisfied (silence_250ms.wav istnieje)'
} else {
    $assetsDir = Split-Path -Parent $silenceWav
    if (-not (Test-Path -LiteralPath $assetsDir)) {
        New-Item -ItemType Directory -Path $assetsDir | Out-Null
    }
    & $env:ComSpec /c "ffmpeg -y -f lavfi -i anullsrc=r=44100:cl=mono -t 0.25 -c:a pcm_s16le ""$silenceWav"" > nul 2>&1"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $silenceWav)) {
        Write-Fail ('assets: ffmpeg exit {0} - silence_250ms.wav nie powstal (polecenie E1.T5)' -f $LASTEXITCODE)
        exit 1
    }
    Write-Ok 'assets: silence_250ms.wav wygenerowany (0,25 s, 44100 Hz mono PCM16)'
}

# --- Krok 8 (PLAN sekcja 9): config.yaml jako kopia config.example.yaml ---
$configYaml    = Join-Path $RepoRoot 'config.yaml'
$configExample = Join-Path $RepoRoot 'config.example.yaml'
Write-Step 'config: config.yaml'
if (Test-Path -LiteralPath $configYaml) {
    Write-Ok 'config: satisfied (config.yaml istnieje)'
} elseif (-not (Test-Path -LiteralPath $configExample)) {
    Write-Fail 'config: brak config.example.yaml w korzeniu repo - drzewo repo niekompletne'
    exit 1
} else {
    Copy-Item -LiteralPath $configExample -Destination $configYaml
    if (-not (Test-Path -LiteralPath $configYaml)) {
        Write-Fail 'config: kopiowanie config.yaml nie dalo pliku'
        exit 1
    }
    Write-Ok 'config: config.yaml utworzony (kopia config.example.yaml)'
}

# --- Krok 8.5 (E4.U9.M1): glowy LACI - walidacja plikow, NIE pobieranie ---
# Glowy to male JSON w engine\assets\laci_heads\ (commit GH @96d9e0e, raport
# docs/dok-laci-raport.md) - nie ma ich gdzie sciagnac, wiec Setup pilnuje ich
# obecnosci: plik istnieje + ma pole "model" (to walidacja, NIE bramka SHA256).
# Brak glowy = WARN + exit 0: Start.ps1 wystartuje wtedy bez --laci-heads, a
# wrapper sam zdegraduje do zadan bez 'laci' (start nigdy nie pada).
foreach ($laciHead in @(
    (Join-Path $RepoRoot 'engine\assets\laci_heads\zonos3_mini_heads_pl.json'),
    (Join-Path $RepoRoot 'engine\assets\laci_heads\zonos3_mini_heads.json')
)) {
    $laciName = Split-Path -Leaf $laciHead
    if (-not (Test-Path -LiteralPath $laciHead)) {
        Write-Warn ('assets: WARN glowa LACI ' + $laciName + ' nie istnieje - serwer wystartuje bez tej glowy (Setup kontynuuje, exit 0)')
        continue
    }
    $laciModel = $null
    try {
        $laciJson = Get-Content -LiteralPath $laciHead -Raw | ConvertFrom-Json
        if ($null -ne $laciJson.PSObject.Properties['model']) {
            $laciModel = [string]$laciJson.model
        }
    } catch {
        # JSON nieczytelny = ponizej ten sam WARN co przy braku pola model.
        Write-LogLine ('assets: glowa LACI ' + $laciName + ' - JSON nierozpoznany: ' + $_.Exception.Message)
    }
    if ($laciModel) {
        Write-Ok ('assets: glowa LACI ' + $laciName + ' OK (model=' + $laciModel + ')')
    } else {
        Write-Warn ('assets: WARN glowa LACI ' + $laciName + ' nie ma pola "model" - Start.ps1 dolaczy ja mimo to, ale serwer moze ja odrzucic; odswiez engine/assets/laci_heads z repo engine/ (raport LACI)')
    }
}

# --- Krok 9: domykajaca linia calosci ---
Write-Ok 'Setup: wszystkie sekcje OK'
exit 0
