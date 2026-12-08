#Requires -Version 5.1
<#
.SYNOPSIS
    Start Zonos engine (:1919) and SkyrimZonos wrapper (:7864), then KEEP THE
    WINDOW ALIVE - closing it stops everything (E4.U3 lifecycle revision).
.DESCRIPTION
    Plan E4.T2.M1 + E4.U3 (user rule: "okno z wypisem, X = stop"), in order:
      1. dot-source config.ps1 + engine-paths.ps1;
      2. port guard for 7864/1919 - an occupied port is reported with its owner
         PID, the window PAUSES with the SZ_SPEED__MIN_FREE_VRAM_GB hint and
         this script exits 1 (hijacking is forbidden by the card);
      3. asserts: probe-gradio.ps1 (venv+gradio) and weights-check.ps1 exit 0 -
         same pause-with-message path on failure;
      4. zonos3-server.exe through scripts\run_in_job.py: the child lives in a
         Windows Job Object armed with KILL_ON_JOB_CLOSE. The job handle dies
         with its holder (run_in_job python, a child of THIS console), so
         window-close (X) / Ctrl+C / taskkill of the tree all make Windows
         kill the engine instantly - no orphan, no PID race. engine.pid holds
         the real engine PID (helper writes it before resuming the child);
         stdout/err of the helper - and thus of the engine - go to engine logs;
      5. poll /v2/health == 200 up to 300 s (owner = engine.pid);
      6. .venv python -m skyrimzonos.app via Start-Process -NoNewWindow
         (E4.U5: one window in total) and WITHOUT -WindowStyle or any
         -Redirect (PS 5.1 rejects NoNewWindow+WindowStyle as
         AmbiguousParameterSet): the child shares this console, so its
         warm-up and job logs are the visible "what is happening" output;
      7. poll /health == 200 up to 120 s (real warm-up is 20-60 s), then print
         address / decoder / text-norm languages from GET /v2/capabilities.
    THEN (E4.U3): the script does NOT exit. It waits until the wrapper or the
    engine-job dies; Ctrl+C (or window X) unwinds the finally-block: taskkill
    /T every tree started by this run + delete PID files. Window X kills the
    whole console tree outright; the engine is then guaranteed dead by the
    kernel itself via KILL_ON_JOB_CLOSE - graceful handlers are best-effort,
    the job handle is the contract.
    stop.bat/Stop.ps1 remain the headless control path (no window involved).
    Any failure after a process was started kills exactly that tree and removes
    its PID file - the card rule is zero processes left behind on failure.
    Source is ASCII-only: Windows PowerShell 5.1 reads BOM-less .ps1 as ANSI.
.EXAMPLE
    start.bat          ' interactive: window stays open, X = everything stops
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Start.ps1
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'config.ps1')

$EnginePathsFile = Join-Path $PSScriptRoot 'engine-paths.ps1'
if (-not (Test-Path -LiteralPath $EnginePathsFile)) {
    Write-Output 'start: BRAK scripts\engine-paths.ps1 - odpisz najpierw scripts\Setup.ps1 (E4.T1.M2)'
    exit 1
}
. $EnginePathsFile

$startedAt = Get-Date
$startedProcesses = @()   # PID-y drzewa zalozone przez TEN przebieg (rollback)

# --- (0) komunikat + pauza: okno NIE znika bez wypisu (E4.U3 'START-PAUSE') ---
function Stop-WithPause {
    param([string]$Message)
    Write-Output $Message
    Write-Output 'start: PODPOWIEDZ: jesli brak wolnego VRAM - zamknij aplikacje GPU albo:'
    Write-Output 'start:   set SZ_SPEED__MIN_FREE_VRAM_GB=1.5  &&  start.bat'
    # stdin okna (dwuklik start.bat) = interaktywny: czekamy na ENTER.
    # Przejscie bezokienkowe (testy, bash) ma stdin przekierowany: nie wisi.
    if (-not [Console]::IsInputRedirected) {
        Write-Output 'start: ENTER zamyka okno'
        Read-Host | Out-Null
    }
    exit 1
}

# --- (2) port guard: nigdy nie porywamy czyjego portu (karta 'Nie rob') ---
function Get-PortOwnerPids {
    param([int]$Port)
    @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
}

foreach ($probe in @(
        @{ Port = $PortEngine; Name = 'silnik zonos3 (:1919)' },
        @{ Port = $PortWebApp; Name = 'wrapper Gradio (:7864)' })) {
    $owners = Get-PortOwnerPids -Port $probe.Port
    if ($owners.Count -gt 0) {
        $lines = foreach ($ownerPid in $owners) {
            $owner = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
            $ownerName = if ($owner) { $owner.ProcessName } else { '<wlasnie zniknal>' }
            "  PID {0} ({1})" -f $ownerPid, $ownerName
        }
        Stop-WithPause ("start: PORT {0} ({1}) ZAJETY:`n{2}`nzatrzymaj wlasciciela (stop.bat?) i sprouj ponownie" -f $probe.Port, $probe.Name, ($lines -join "`n"))
    }
}

# --- (3) aserty srodowiska. '&' nadaje LASTEXITCODE bez konca tej sesji
#        (semantyka zweryfikowana na PS 5.1 w karcie E4.T2.M1). ---
& (Join-Path $PSScriptRoot 'probe-gradio.ps1')
if ($LASTEXITCODE -ne 0) {
    Stop-WithPause "start: ASERT NIEUDANY probe-gradio (exit $LASTEXITCODE) - odpisz scripts\Setup.ps1"
}
& (Join-Path $PSScriptRoot 'spike\weights-check.ps1')
if ($LASTEXITCODE -ne 0) {
    Stop-WithPause "start: ASERT NIEUDANY weights-check (exit $LASTEXITCODE) - odpisz scripts\Setup.ps1"
}

# --- shared helpers ---------------------------------------------------------
function Stop-StartedProcesses {
    # Drzewo wlasne przez taskkill /T /F (ten sam kontrakt co resources.kill_tree);
    # cmd.exe scala strumienie, wiec PS 5.1 nie podnosi stderr do wyjatkow.
    foreach ($p in $startedProcesses) {
        cmd.exe /c "taskkill /PID $($p.Id) /T /F 2>&1" | Out-Null
    }
    $script:startedProcesses = @()
}

function Wait-HttpOk {
    param(
        [string]$Url,
        [int]$TimeoutS,
        [int]$OwnerPid
    )
    # 503 (ladowanie) i refus/timeout (port jeszcze niewiazany) to dla nas to
    # samo: retry co 2 s. Zmarly wlasciciel = szybkie nie zamiast czekania
    # pelnego timeoutu (zla flage silnika zobaczymy od razu w logu).
    $deadline = (Get-Date).AddSeconds($TimeoutS)
    while ($true) {
        try {
            $resp = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 5
            if ($resp.StatusCode -eq 200) { return $true }
        } catch {
            # health mowi 'jeszcze nie' - ponawiamy az do deadline
        }
        if (-not (Get-Process -Id $OwnerPid -ErrorAction SilentlyContinue)) { return $false }
        if ((Get-Date) -ge $deadline) { return $false }
        Start-Sleep -Seconds 2
    }
}

function Set-HighPriority {
    param([System.Diagnostics.Process]$Proc)
    try {
        $Proc.PriorityClass = 'High'
    } catch {
        Write-Output "start: priority High odrzucona (PID $($Proc.Id)): $($_.Exception.Message)"
    }
}

function Wait-PidFilePid {
    param([string]$Path, [int]$TimeoutS = 30)
    # run_in_job.py zapisuje wlasciwy PID dziecka jeszcze przed wznowieniem;
    # tu tylko czekamy na sam plik (start pythona to ~1-2 s).
    $deadline = (Get-Date).AddSeconds($TimeoutS)
    while ((Get-Date) -lt $deadline) {
        $raw = Get-Content -LiteralPath $Path -Raw -ErrorAction SilentlyContinue
        $value = 0
        if ($raw -and [int]::TryParse(("" + $raw).Trim(), [ref]$value) -and $value -gt 0) {
            return $value
        }
        Start-Sleep -Milliseconds 400
    }
    return 0
}

foreach ($dir in @($LogsDir, $PidsDir)) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

# --- (4) silnik przez Job Object (run_in_job.py): flagi zweryfikowane ze
#        zrodlem server/main.cpp + run-server.bat. Pomocnik pythonowy czyta
#        config.yaml (engine_flags.py); argv dziecka jedzie plikiem JSON, zeby
#        cytaty Start-Process nie zjadly spacji w sciezkach.
#        E4.U5: holder to console-app - bez stylu Start-Process wyskakuje mu
#        wlasne okno; -WindowStyle Hidden + oba przekierowania = zero nowych
#        okien (ukryta konsola ma gdzie pisac, a i tak wszystko trafia do
#        logs\engine.*.log).
$flagsRaw = & $VenvPy (Join-Path $PSScriptRoot 'engine_flags.py')
if ($LASTEXITCODE -ne 0) {
    Stop-WithPause "start: engine_flags.py exit $LASTEXITCODE - config.yaml nieczytelny lub .venv zepsuty"
}
$speedFlags = ($flagsRaw | Select-Object -Last 1) | ConvertFrom-Json

$engineArgs = New-Object System.Collections.Generic.List[string]
$engineArgs.Add($BackboneGguf)          # argv[1] = sciezka modelu (usage silnika)
$engineArgs.Add('--gpu')
$engineArgs.Add('--port');  $engineArgs.Add([string]$PortEngine)
$engineArgs.Add('--tts-default-voices-dir'); $engineArgs.Add($DefaultVoicesDir)
$engineArgs.Add('--spk-encoder');          $engineArgs.Add($SpkEncoderGguf)
if ($speedFlags.zac_cpu) {
    $engineArgs.Add('--zac-cpu')
}
if ($null -ne $speedFlags.zac_threads) {
    $engineArgs.Add('--zac-threads'); $engineArgs.Add([string]$speedFlags.zac_threads)
}
if (Test-Path -LiteralPath $ZacGguf) {
    # E4.U6.M1: pelen dekoder full_mr + jawne dodanie keep2_plain obok niego.
    # Serwer przyjmuje --zac wielokrotnie; bez tego przy ladowaniu pelnego
    # capabilities moze nie pokazac keep2_plain, na ktory degradacja wrappera
    # spada (brak pliku = stary stan: tylko backbone, jak dotad).
    $engineArgs.Add('--zac'); $engineArgs.Add($ZacGguf)
    $engineArgs.Add('--zac'); $engineArgs.Add($ZacKeep2Gguf)
}

# E4.U9.M1: glowy LACI (docs/dok-laci-raport.md) - powtarzalna flaga
# --laci-heads LANG=PATH TYLKO dla plikow, ktore realnie istnieja (walidacja
# Setup.ps1: istnienie + pole "model", bez bramki SHA256). Brak glowy = start
# BEZ LACI + WARN (to NIE jest blad startu); wrapper czyta laci_languages z
# GET /v2/capabilities i dla jezykow bez glowy nie wysyla 'laci' (serwer bez
# glowy odrzucilby takie zadanie 400).
$LaciHeads = [ordered]@{
    'pl'    = (Join-Path $RepoRoot 'engine\assets\laci_heads\zonos3_mini_heads_pl.json')
    'en_us' = (Join-Path $RepoRoot 'engine\assets\laci_heads\zonos3_mini_heads.json')
}
foreach ($laciLang in $LaciHeads.Keys) {
    $laciPath = $LaciHeads[$laciLang]
    if (Test-Path -LiteralPath $laciPath) {
        $engineArgs.Add('--laci-heads'); $engineArgs.Add($laciLang + '=' + $laciPath)
    } else {
        Write-Output ("start: WARN LACI: brak glowy " + $laciLang + " (" + $laciPath + ") - serwer startuje bez niej (ogon-belkot niechroniony; patrz Setup.ps1)")
    }
}

# JSON listy argv: konwersja per element (ConvertTo-Json na 1-elementowej
# tablicy PS 5.1 rozpakowuje ja do skalara - obchodzimy to jawnie).
$engineArgsJsonPath = Join-Path $LogsDir 'engine-args.json'
$engineArgsJson = '[' + ((@($engineArgs) | ForEach-Object { ConvertTo-Json -InputObject $_ -Compress }) -join ',') + ']'
Set-Content -LiteralPath $engineArgsJsonPath -Value $engineArgsJson -Encoding ASCII

# ggml*. DLL-e rezyduja w EngineBinDir, OBOK exe ich nie ma (engine-paths.ps1) -
# bez PATH silnik umiera, nim cokolwiek wydrukuje do logu.
$env:PATH = "$EngineBinDir;$env:PATH"

$EnginePidFile = Join-Path $PidsDir 'engine.pid'
Write-Output ("start: silnik {0} port {1} w JOBIE (max {2}s, wypis -> logs\engine.*.log)" -f $Zonos3ServerExe, $PortEngine, $EngineHealthTimeoutS)
$engineJob = Start-Process -FilePath $VenvPy -ArgumentList @(
    (Join-Path $PSScriptRoot 'run_in_job.py'),
    '--exe', $Zonos3ServerExe,
    '--args-file', $engineArgsJsonPath,
    '--pid-file', $EnginePidFile,
    '--high-priority'
) -PassThru -WindowStyle Hidden -WorkingDirectory $RepoRoot -RedirectStandardOutput $EngineOutLog -RedirectStandardError $EngineErrLog
$startedProcesses += $engineJob
$enginePid = Wait-PidFilePid -Path $EnginePidFile
if ($enginePid -le 0) {
    Write-Output 'start: run_in_job.py NIE zapisal engine.pid - ogon engine.err.log:'
    Get-Content -LiteralPath $EngineErrLog -Tail 20 -ErrorAction SilentlyContinue
    Stop-StartedProcesses
    Stop-WithPause 'start: asystent Job Object nie wystartowal - patrz logs\engine.err.log'
}
if (-not (Wait-HttpOk -Url $EngineHealthUrl -TimeoutS $EngineHealthTimeoutS -OwnerPid $enginePid)) {
    Write-Output 'start: HEALTH SILNIKA NIEUDANY - ogon engine.err.log:'
    Get-Content -LiteralPath $EngineErrLog -Tail 20 -ErrorAction SilentlyContinue
    Stop-StartedProcesses
    Remove-Item -LiteralPath $EnginePidFile -Force -ErrorAction SilentlyContinue
    Stop-WithPause 'start: silnik nie objal :1919 - patrz logs\engine.err.log'
}
Write-Output ("start: silnik PID {0} (job holder PID {1}) health 200 ({2:N0}s)" -f $enginePid, $engineJob.Id, (((Get-Date) - $startedAt).TotalSeconds))

# --- (6) wrapper Gradio: to samo widmo startu, inny proces i pids.
#        SZ_PIDS_DIR = wspolny mianownik z resources.write_pid i Stop.ps1 (E3.T4.M1).
#        E4.U5: -NoNewWindow sprawi, ze dziecko NAPRAWDE dzieli TE konsole
#        (bez niego Start-Process i tak zrobil nowe okno); zadnych -Redirect
#        ani -WindowStyle w tym wywolaniu - wypis (warm-up, generacje) plynie
#        do okna launchera, a PS 5.1 i tak laczy NoNewWindow+WindowStyle bled.
$env:SZ_PIDS_DIR = $PidsDir
Write-Output ("start: wrapper {0} -m skyrimzonos.app port {1} (max {2}s; warm-up 20-60s) - logi W TYM OKNIE" -f $VenvPy, $PortWebApp, $WrapperHealthTimeoutS)
$wrapper = Start-Process -FilePath $VenvPy -ArgumentList @('-m', 'skyrimzonos.app') `
    -NoNewWindow -PassThru -WorkingDirectory $RepoRoot
$startedProcesses += $wrapper
Set-Content -LiteralPath (Join-Path $PidsDir 'wrapper.pid') -Value $wrapper.Id -Encoding ASCII
Set-HighPriority -Proc $wrapper
if (-not (Wait-HttpOk -Url $WrapperHealthUrl -TimeoutS $WrapperHealthTimeoutS -OwnerPid $wrapper.Id)) {
    Write-Output 'start: HEALTH WRAPPERA NIEUDANY - komunikat (np. assert VRAM) jest w wypisie okna powyzej'
    Stop-StartedProcesses
    foreach ($pidFile in @('engine.pid', 'wrapper.pid')) {
        Remove-Item -LiteralPath (Join-Path $PidsDir $pidFile) -Force -ErrorAction SilentlyContinue
    }
    Stop-WithPause 'start: wrapper nie objal :7864 - patrz wypis powyzej + logs\engine.err.log'
}

# --- (7) wydruk: adres + dekoder + jezyki z /v2/capabilities (bez wymyslania) ---
$addr = "http://127.0.0.1:$PortWebApp"
Write-Output "start: ADRES: $addr"
try {
    $cap = (Invoke-WebRequest -UseBasicParsing -Uri $EngineCapabilitiesUrl -TimeoutSec 5).Content | ConvertFrom-Json
    $decoderIds = @($cap.decoders | ForEach-Object { $_.id }) -join ', '
    $langs = @($cap.text_norm_languages)
    $hasPl = $langs -contains 'pl'
    Write-Output ("start: DEKODER: {0} (dostepne: {1})" -f $cap.decoders[0].id, $decoderIds)
    Write-Output ("start: JEZYKI normalizacji tekstu: {0} (w tym pl: {1})" -f $langs.Count, $hasPl)
} catch {
    Write-Output "start: /v2/capabilities nieodczytane ($($_.Exception.Message)) - patrz docs/spike-c1.md"
}
Write-Output ("start: OK w {0:N1}s - silnik PID {1}, wrapper PID {2}" -f (((Get-Date) - $startedAt).TotalSeconds), $enginePid, $wrapper.Id)

# --- (8) E4.U3: okno zostaje. Czekamy az wrapper LUB job silnika umrze;
#        Ctrl+C / zamkniecie okna (X) i tak przechodzi przez finally.
$shutdownReason = 'interrupted'
try {
    Write-Output 'start: okno zostaje otwarte. X lub Ctrl+C = ZATRZYMUJE WSZYSTKO (wrapper + silnik)'
    while ($true) {
        Start-Sleep -Seconds 2
        if (-not (Get-Process -Id $wrapper.Id -ErrorAction SilentlyContinue)) {
            $shutdownReason = 'wrapper zakonczyl sie'
            break
        }
        if (-not (Get-Process -Id $engineJob.Id -ErrorAction SilentlyContinue)) {
            $shutdownReason = 'job silnika zakonczyl sie (ogon: logs\engine.err.log)'
            break
        }
    }
} catch {
    # Ctrl+C w tej sesji = PipelineStoppedException: sciezka normalnego stopu.
    $shutdownReason = 'Ctrl+C'
} finally {
    Write-Output "start: $shutdownReason - pozegnanie: taskkill drzew + sprzatanie PID-ow"
    Stop-StartedProcesses
    foreach ($pidFile in @('engine.pid', 'wrapper.pid')) {
        Remove-Item -LiteralPath (Join-Path $PidsDir $pidFile) -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $engineArgsJsonPath -Force -ErrorAction SilentlyContinue
    Write-Output 'start: WSZYSTKO ZATRZYMANE'
    # Okno interaktywne: zostawiamy wypis do odczytu przed zamknieciem.
    if ($shutdownReason -ne 'Ctrl+C' -and -not [Console]::IsInputRedirected) {
        Write-Output 'start: ENTER zamyka okno'
        Read-Host | Out-Null
    }
}
exit 0
