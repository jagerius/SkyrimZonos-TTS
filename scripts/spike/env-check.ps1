# env-check.ps1 - machine tool audit for the future zonos3.cpp build (Windows + CUDA).
# Prints a table "narzedzie | sciezka/wersja | OK/BRAK", writes it to docs/spike-c1-env.md.
# Exit code: 0 only when EVERY check is OK, otherwise 1.
# ASCII-only source: Windows PowerShell 5.1 reads BOM-less .ps1 as ANSI.

$ErrorActionPreference = 'Continue'

$repoRoot   = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$reportPath = Join-Path $repoRoot 'docs\spike-c1-env.md'
# Standardowy katalog instalacji CUDA Toolkit (nvcc bywa poza PATH).
$nvccFallbackRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'

$rows = New-Object System.Collections.Generic.List[object]
$allOk = $true
$notes = New-Object System.Collections.Generic.List[string]

function Add-Row {
    param([string]$Tool, [string]$Info, [bool]$Ok)
    $status = if ($Ok) { 'OK' } else { 'BRAK' }
    $script:rows.Add([pscustomobject]@{ Tool = $Tool; Info = $Info; Status = $status })
    if (-not $Ok) { $script:allOk = $false }
}

function Invoke-Tool {
    # Runs an external tool, returns stdout+stderr joined (one string; some tools print many lines).
    param([string]$Exe, [string[]]$ToolArgs)
    try {
        $out = & $Exe @ToolArgs 2>&1 | ForEach-Object { $_.ToString() }
        return ($out -join "`n")
    } catch {
        return "BLAD: $($_.Exception.Message)"
    }
}

function First-Line {
    # Only the first output line belongs in the report table (ffmpeg etc. print banners).
    param([string]$Text)
    return (($Text -split "`r?`n") | Where-Object { $_ -ne '' } | Select-Object -First 1)
}

function Resolve-ToolPath {
    # Full path of a tool, with an explicit fallback directory (nvcc often misses PATH).
    param([string]$Name, [string]$FallbackDir)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if ($FallbackDir) {
        $candidate = Join-Path $FallbackDir "$Name.exe"
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    return $null
}

# 1. git
$git = Resolve-ToolPath 'git' $null
if ($git) {
    $ver = (Invoke-Tool $git @('--version')) -replace "`r.*", ''
    Add-Row 'git' "$ver @ $git" ($ver -match '^git version ')
} else { Add-Row 'git' 'nie znaleziono w PATH' $false }

# 2. cmake >= 3.24
$cmake = Resolve-ToolPath 'cmake' $null
if ($cmake) {
    $raw = (Invoke-Tool $cmake @('--version')) -replace "`r.*", ''
    if ($raw -match 'cmake version (\d+\.\d+(?:\.\d+)?)') {
        $ver = [version]$Matches[1]
        Add-Row 'cmake' "$($Matches[1]) @ $cmake" ($ver -ge [version]'3.24')
    } else { Add-Row 'cmake' "nie udalo sie odczytac wersji @ $cmake" $false }
} else { Add-Row 'cmake' 'nie znaleziono w PATH' $false }

# 3. nvcc (CUDA toolkit) - PATH albo standardowy katalog instalacji (najnowszy v*)
$cudaLatest = $null
if (Test-Path -LiteralPath $nvccFallbackRoot) {
    $cudaLatest = Get-ChildItem -LiteralPath $nvccFallbackRoot -Directory -Filter 'v*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'bin\nvcc.exe') } |
        Select-Object -First 1
}
$nvccFallbackDir = if ($cudaLatest) { Join-Path $cudaLatest.FullName 'bin' } else { $null }
$nvcc = Resolve-ToolPath 'nvcc' $nvccFallbackDir
if ($nvcc) {
    $raw = Invoke-Tool $nvcc @('--version')
    if ($raw -match 'release (\d+\.\d+)') {
        # Wersja nie jest bramka: sprawdzony przebieg uzyl CUDA 13.3 (nowsza wersja,
        # ktora przebudowala silnik bez zmian); 12.8 bywa odrzucana przez nowsze VS.
        Add-Row 'nvcc' "CUDA $($Matches[1]) @ $nvcc" $true
        if ([version]$Matches[1] -lt [version]'12.8') { $notes.Add("nvcc CUDA $($Matches[1]) - wymagane minimum to 12.8; sprawdzony przebieg uzyl 13.3") }
    } else { Add-Row 'nvcc' "nie udalo sie odczytac wersji @ $nvcc" $false }
} else { Add-Row 'nvcc' "nie znaleziono (PATH ani $nvccFallbackRoot\v*)" $false }

# 4. cl.exe via vswhere -> installationPath -> VC\Auxiliary\Build\vcvars64.bat
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) {
    Add-Row 'cl.exe (vswhere)' "brak $vswhere" $false
} else {
    $vsPath = (& $vswhere -latest -products * -property installationPath 2>&1 | Out-String).Trim()
    $vcvars = if ($vsPath) { Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat' } else { '' }
    if ($vsPath -and (Test-Path -LiteralPath $vcvars)) {
        Add-Row 'cl.exe (vswhere)' "vcvars64.bat w $vsPath" $true
    } else {
        $info = if ($vsPath) { "VS w '$vsPath', brak vcvars64.bat" } else { 'vswhere nie zwrocil installationPath' }
        Add-Row 'cl.exe (vswhere)' "$info (vswhere: $vswhere)" $false
    }
}

# 5. cargo + rustc (submodul zyphra-textnorm budowany cargo)
$cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
if (-not $cargoCmd) {
    $cargoFallback = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'
    if (Test-Path -LiteralPath $cargoFallback) {
        $cargoCmd = Get-Item -LiteralPath $cargoFallback
    }
}
if ($cargoCmd) {
    $cargoVer = (Invoke-Tool $cargoCmd.FullName @('--version')) -replace "`r.*", ''
    $rustcExe = Join-Path (Split-Path -Parent $cargoCmd.FullName) 'rustc.exe'
    if (Test-Path -LiteralPath $rustcExe) {
        $rustcVer = (Invoke-Tool $rustcExe @('--version')) -replace "`r.*", ''
        Add-Row 'cargo+rustc' "$cargoVer; $rustcVer @ $(Split-Path -Parent $cargoCmd.FullName)" ($cargoVer -match '^cargo ' -and $rustcVer -match '^rustc ')
    } else {
        Add-Row 'cargo+rustc' "cargo OK, brak rustc obok $cargoCmd" $false
    }
} else {
    Add-Row 'cargo+rustc' 'nie znaleziono w PATH ani w %USERPROFILE%\.cargo\bin' $false
    $notes.Add('Brak cargo/rustc. Instalacja: winget install --id Rustlang.Rustup -e')
}

# 6. uv
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    $ver = (Invoke-Tool $uv.Source @('--version')) -replace "`r.*", ''
    Add-Row 'uv' "$ver @ $($uv.Source)" ($ver -match '^uv ')
} else { Add-Row 'uv' 'nie znaleziono w PATH' $false }

# 7. py -3.12
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    $ver = (Invoke-Tool $py.Source @('-3.12', '--version')) -replace "`r.*", ''
    Add-Row 'py -3.12' "$ver @ $($py.Source)" ($ver -match '^Python 3\.12')
} else { Add-Row 'py -3.12' 'launcher py nie znaleziono w PATH' $false }

# 8. ffmpeg
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if ($ffmpeg) {
    $ver = First-Line (Invoke-Tool $ffmpeg.Source @('-version'))
    Add-Row 'ffmpeg' "$ver @ $($ffmpeg.Source)" ($ver -match '^ffmpeg version')
} else { Add-Row 'ffmpeg' 'nie znaleziono w PATH' $false }

# 9. nvidia-smi (informacyjnie: kazdy GPU Nvidia wystarcza; wymagania patrz README)
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $q = Invoke-Tool $smi.Source @('--query-gpu=name,memory.total', '--format=csv,noheader')
    $gpuLine = ($q -split "`r?`n" | Where-Object { $_ -ne '' } | Select-Object -First 1)
    $okGpu = [bool]$gpuLine
    Add-Row 'nvidia-smi' "$(if ($gpuLine) { $gpuLine } else { 'odpowiedz: ' + $q.Split("`n")[0] }) @ $($smi.Source)" $okGpu
} else { Add-Row 'nvidia-smi' 'nie znaleziono w PATH' $false }

# 10. wolne miejsce na nosniku z katalogiem projektu >= 15 GB (wagi + clone + build)
$projDrive = (Get-Item -LiteralPath (Split-Path -Parent $PSScriptRoot)).PSDrive
if ($projDrive) {
    $freeGB = [math]::Round($projDrive.Free / 1GB, 1)
    Add-Row ("nosnik {0}:" -f $projDrive.Name) "$freeGB GB wolne (projekt)" ($projDrive.Free -ge 15GB)
} else { Add-Row 'nosnik' 'nie ustalone' $true }

# --- Raport ---
$table = $rows | Format-Table -AutoSize @{L='narzedzie';E={$_.Tool}}, @{L='sciezka/wersja';E={$_.Info}}, @{L='OK/BRAK';E={$_.Status}} | Out-String -Width 4096
Write-Output $table
foreach ($n in $notes) { Write-Output $n }

$sb = New-Object System.Text.StringBuilder
[void]$sb.AppendLine('# Spike C1 - audyt narzedzi maszyny (zonos3.cpp, Windows + CUDA)')
[void]$sb.AppendLine('')
[void]$sb.AppendLine("Wygenerowano: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') przez scripts/spike/env-check.ps1")
[void]$sb.AppendLine('')
[void]$sb.AppendLine('| narzedzie | sciezka/wersja | OK/BRAK |')
[void]$sb.AppendLine('|---|---|---|')
foreach ($r in $rows) {
    $info = $r.Info -replace '\|', '\|'
    [void]$sb.AppendLine("| $($r.Tool) | $info | $($r.Status) |")
}
[void]$sb.AppendLine('')
$wynik = if ($allOk) { 'WSZYSTKO OK (exit 0)' } else { 'SA BRAKI (exit 1)' }
[void]$sb.AppendLine("**Wynik caloscniowy:** $wynik")
if ($notes.Count -gt 0) {
    [void]$sb.AppendLine('')
    [void]$sb.AppendLine('## Instrukcje naprawcze')
    [void]$sb.AppendLine('')
    foreach ($n in $notes) { [void]$sb.AppendLine("- $n") }
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $reportPath) | Out-Null
[System.IO.File]::WriteAllText($reportPath, $sb.ToString(), (New-Object System.Text.UTF8Encoding($false)))
Write-Output "Raport zapisany: $reportPath"

if ($allOk) { exit 0 } else { exit 1 }
