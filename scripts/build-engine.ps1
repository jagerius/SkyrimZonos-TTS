#Requires -Version 5.1
<#
.SYNOPSIS
    Sekcja (6) Setup (E4.T1.M2): pewnosc co do executali ggml CUDA + pisanie scripts/engine-paths.ps1.
.DESCRIPTION
    Resume-friendly (wielokrotne wywolanie bezpieczne):
      1) znajdz zonos3-server.exe + spk-encoder-cli.exe w engine/ (wzorzec z E0:
         rekursywnie, z pominieciem katalogow *badarch*),
      2) oba sa -> (od)swiez scripts/engine-paths.ps1 i exit 0 (pelny skip, zero cmake),
      3) ktoregos brak, build-cuda skonfigurowany (CMakeCache.txt) -> tani przyrostowy
         cmake --build build-cuda --config Release -j (vcvars64 + MSBuild),
      4) ktoregos brak, build-cuda niekonfigurowany -> vcvars64 + cmake configure
         (-DGGML_CUDA=ON -DCUDAToolkit_ROOT=F:\AI\CUDA (13.3) -DCMAKE_CUDA_ARCHITECTURES=89
         -- fakty ze SPIKE C1) + cmake --build.
         Prz C1060 (MSVC out of heap) probe: ten sam build z -j 2; notatka do logs/setup.log.
    Executale trafia do engine\servers\ggml\build-cuda\Release, DLL-e ggml do
    build-cuda\bin\Release (sciezka PATH dla Start.ps1). scripts/engine-paths.ps1 jest
    GENEROWANY i gitignored -- Start.ps1 go dot-sourcuje po config.ps1.
    Wyjscie cmake leci do logs/build-cuda.log (nadpisywane per probe), linie krokow
    do logs/setup.log. Odpalany niezaleznie lub przez Setup.ps1.
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-engine.ps1
#>
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
Set-PSDebug -Strict

# config.ps1 daje $RepoRoot/$EngineDir/$LogsDir; silnik ggml mieszka w podkatalogu engine/.
. (Join-Path $PSScriptRoot 'config.ps1')

$GgmlDir         = Join-Path $EngineDir 'servers\ggml'
$BuildDir        = Join-Path $GgmlDir 'build-cuda'
$CacheFile       = Join-Path $BuildDir 'CMakeCache.txt'
$PathsFile       = Join-Path $PSScriptRoot 'engine-paths.ps1'
$AttemptBat      = Join-Path $LogsDir 'build-cuda-attempt.bat'
$BuildLog        = Join-Path $LogsDir 'build-cuda.log'
# CUDA toolkit root do -DCUDAToolkit_ROOT. Kolejnosc: SZ_CUDAToolkit_ROOT, SZ_CUDA_ROOT,
# CUDA_PATH (i CUDA_PATH_V13_3 / V12_8), potem standardowe 'NVIDIA GPU Computing
# Toolkit\CUDA\v*' (najnowszy). Ustaw SZ_CUDAToolkit_ROOT, jesli twoja instalacja CUDA
# lezy gdzie indziej (sprawdzony przebieg uzyl CUDA 13.3 z katalogu developerskiego).
function Find-CudaToolkitRoot {
    foreach ($v in @('SZ_CUDAToolkit_ROOT', 'SZ_CUDA_ROOT', 'CUDA_PATH', 'CUDA_PATH_V13_3', 'CUDA_PATH_V12_8')) {
        $val = [Environment]::GetEnvironmentVariable($v)
        if ($val -and (Test-Path -LiteralPath (Join-Path $val 'bin\nvcc.exe'))) { return (Get-Item -LiteralPath $val).FullName }
    }
    $std = Join-Path ${env:ProgramFiles} 'NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path -LiteralPath $std) {
        $hit = Get-ChildItem -LiteralPath $std -Directory -Filter 'v*' -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'bin\nvcc.exe') } |
            Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}
$CudaToolkitRoot = Find-CudaToolkitRoot
$CudaArch        = '89'              # RTX 4090 = Ada sm_89 (auto-detekcja CMake myli sie na 90)
$ServerExeName   = 'zonos3-server.exe'
$SpkExeName      = 'spk-encoder-cli.exe'
$utf8NoBom       = New-Object System.Text.UTF8Encoding($false)

function Write-Note {
    # Jedna linia do logs/setup.log (granice krokow buildu + fallback C1060).
    param([string]$Message)
    if (-not (Test-Path -LiteralPath $LogsDir)) {
        New-Item -ItemType Directory -Path $LogsDir | Out-Null
    }
    $line = "{0} build: {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    [System.IO.File]::AppendAllText((Join-Path $LogsDir 'setup.log'), $line + "`r`n", $utf8NoBom)
}

function Find-EngineExe {
    param([string]$Name)
    # Wzorzec znajdz z E0 (scripts/spike/find-exes.ps1): rekursywnie po engine/, pomin badarch.
    $hit = Get-ChildItem -LiteralPath $EngineDir -Recurse -Filter $Name -File -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notlike '*badarch*' } |
        Select-Object -First 1
    if ($hit) { return $hit.FullName }
    return $null
}

function Find-Vcvars64 {
    # vswhere (wzorzec audytu E0) z fallbackiem na sprawdzona sciezke VS18 BuildTools (SPIKE C1).
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $install = (& $vswhere -latest -products * -property installationPath | Select-Object -First 1)
        if ($install) {
            $candidate = Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path -LiteralPath $candidate) { return $candidate }
        }
    }
    $fallback = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
    if (Test-Path -LiteralPath $fallback) { return $fallback }
    return $null
}

function Write-AttemptBat {
    # Generuje bat przebiegu buildu w logs/ (gitignored), lustrzanie do sprawdzonych
    # skryptow run-cuda-configure/compile.bat (SPIKE C1): vcvars64 + cargo PATH + cd ggml.
    # Sciezki w $LogsDir/repo bez spacji, wiec cmd /c "bat > log 2>&1" idzie bez cyt.
    param([string]$Vcvars, [switch]$Configure, [ValidateRange(0, 99)][int]$Jobs)
    $lines = @('@echo off')
    $lines += ('call "{0}" || exit /b 2' -f $Vcvars)
    $lines += 'set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"'
    $lines += ('cd /d "{0}" || exit /b 1' -f $GgmlDir)
    if ($Configure) {
        $lines += ('cmake -B build-cuda -S . -A x64 -DGGML_CUDA=ON -DCUDAToolkit_ROOT="{0}" -DCMAKE_CUDA_ARCHITECTURES={1} || exit /b 3' -f $CudaToolkitRoot, $CudaArch)
    }
    $jobsArg = if ($Jobs -gt 0) { "-j $Jobs" } else { '-j' }
    $lines += ('cmake --build build-cuda --config Release {0}' -f $jobsArg)
    $lines += 'exit /b %ERRORLEVEL%'
    [System.IO.File]::WriteAllText($AttemptBat, ($lines -join "`r`n") + "`r`n", $utf8NoBom)
}

function Invoke-Attempt {
    # Odpala bat; strumienie laczy cmd na poziomie pliku (pulapka PS 5.1 stderr/Stop --
    # wzorzec sprawdzony w Stop.ps1/sim-clone.ps1), wiec $LASTEXITCODE zycje.
    cmd.exe /c "$AttemptBat > $BuildLog 2>&1"
    return $LASTEXITCODE
}

# --- (a) znajdz executale: pelny skip, gdy oba sa ---
$server = Find-EngineExe $ServerExeName
$spk    = Find-EngineExe $SpkExeName

if (-not $server -or -not $spk) {
    if (-not (Test-Path -LiteralPath $GgmlDir)) {
        Write-Output '[FAIL] build: brak engine/servers/ggml - powtorz Setup (sekcja clone) lub git clone --recurse-submodules'
        exit 1
    }
    $vcvars = Find-Vcvars64
    if (-not $vcvars) {
        Write-Output '[FAIL] build: nie znaleziono vcvars64.bat (vswhere + znana sciezka VS18) - powtorz audyt srodowiska'
        exit 1
    }

    $configure = -not (Test-Path -LiteralPath $CacheFile)
    if ($configure -and -not $CudaToolkitRoot) {
        Write-Output '[FAIL] build: nie znaleziono CUDA toolkit (brak nvcc.exe w SZ_CUDAToolkit_ROOT / CUDA_PATH / standardowym katalogze NVIDIA). Zainstaluj CUDA Toolkit albo ustaw: set SZ_CUDAToolkit_ROOT=C:\sciezka\do\CUDA\v13.x'
        exit 1
    }
    if ($configure) {
        Write-Output ('[STEP] build: cmake configure (GGML_CUDA=ON, CUDAToolkit_ROOT={0}, sm_89) + build -j' -f $CudaToolkitRoot)
        Write-Note 'configure+build -j (brak exe i brak CMakeCache)'
    } else {
        Write-Output '[STEP] build: przyrostowy cmake --build build-cuda --config Release -j (build-cuda skonfigurowany)'
        Write-Note 'przyrostowy build -j (exe brak, CMakeCache jest)'
    }
    Write-AttemptBat -Vcvars $vcvars -Configure:$configure -Jobs 0
    $rc = Invoke-Attempt
    if ($rc -ne 0) {
        if ((Test-Path -LiteralPath $BuildLog) -and (Select-String -LiteralPath $BuildLog -Pattern 'C1060' -SimpleMatch -Quiet)) {
            Write-Note 'C1060 (out of heap) -- fallback: cmake --build -j 2'
            Write-Output '[STEP] build: C1060 -- fallback -j 2 (ten sam katalog buildu)'
            Write-AttemptBat -Vcvars $vcvars -Configure:$false -Jobs 2
            $rc = Invoke-Attempt
        }
    }
    if ($rc -ne 0) {
        Write-Output ('[FAIL] build: cmake exit {0} - see log: logs/build-cuda.log' -f $rc)
        exit 1
    }
    Write-Note ('build zakonczony rc=0 (configure={0})' -f [bool]$configure)

    $server = Find-EngineExe $ServerExeName
    $spk    = Find-EngineExe $SpkExeName
    if (-not $server -or -not $spk) {
        Write-Output '[FAIL] build: po buildu nadal brak ktoregos exe (zonos3-server/spk-encoder-cli) - logs/build-cuda.log'
        exit 1
    }
    Write-Output '[OK]   build: executale znalezione/wybudowane'
}

# --- (b) scripts/engine-paths.ps1: GENEROWANY, idempotentnie (tylko gdy sie zmienia) ---
$exeDir = Split-Path -Parent $server                      # build-cuda\Release
$dllDir = Join-Path $BuildDir 'bin\Release'               # ggml*.dll dla PATH (wzorzec run-server.bat)
if (-not (Test-Path -LiteralPath (Join-Path $dllDir 'ggml.dll'))) {
    $dllDir = $exeDir                                      # awaryjnie: DLL-e obok exe
}
$text = @"
# GENEROWANY przez scripts/build-engine.ps1 (E4.T1.M2) -- NIE REDAGOWAC, gitignored.
# Dot-sourcowany przez Start.ps1 po scripts/config.ps1. Sciezki realne na tej maszynie.
# `$EngineBinDir = katalog z ggml*.dll, ktory Start.ps1 dokleja do PATH przed startem serwera.
`$Zonos3ServerExe = '$server'
`$SpkCliExe       = '$spk'
`$EngineExeDir    = '$exeDir'
`$EngineBinDir    = '$dllDir'
"@
$text = $text + "`r`n"
if ((-not (Test-Path -LiteralPath $PathsFile)) -or ((Get-Content -Raw -LiteralPath $PathsFile) -cne $text)) {
    [System.IO.File]::WriteAllText($PathsFile, $text, $utf8NoBom)
    Write-Output ('OK   build: scripts/engine-paths.ps1 zapisany ({0}, {1})' -f $server, $dllDir)
} else {
    Write-Output 'OK   build: scripts/engine-paths.ps1 aktualny'
}
exit 0
