#Requires -Version 5.1
<#
.SYNOPSIS
    Zatrzymuje drzewa SkyrimZonos z plikow PID i dowodzi, ze oba porty milcza (E4.T2.M1, v2).
.DESCRIPTION
    v1 (E3.T4.M1) tylko pilowal <name>.pid. v2 doklada wymog PLANU E4:
    po taskkill /T /F calych drzew (engine.pid + wrapper.pid) skrypt odpytuje
    `Get-NetTCPConnection -State Listen`, az porty 7864 i 1919 na niczym nie
    sluza (do 10 s), i wypisuje sluchaczy (PID wlasciciela), jesli zostali.
    Exit 0 TYLKO gdy zadne taskkill nie padlo ORAZ oba porty milcza; 1 inaczej.
    TIME_WAIT gniazda wlasnych curl-i to NIE LISTEN i nie blokuja (lekcja E2.T3.M2).
    Report lines (contract frozen by the E3 card): `stopped: <name> <pid>`,
    `dead: <name>`, `failed: <name> <pid>`; plik .pid znika po skutecznym
    zabiciu albo gdy wlasciciel juz nie zyje.
.PARAMETER PidsDir
    Katalog plikow .pid; default: SZ_PIDS_DIR albo <repo>/logs/pids.
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Stop.ps1
#>
[CmdletBinding()]
param(
    [string]$PidsDir = ''
)

$ErrorActionPreference = 'Stop'

# Parametr najpierw do lokalnej kopii: config.ps1 (dot-source ponizej) sam
# definiuje $PidsDir i nadpisalby wartosc z wywolania (priorytet: parametr >
# SZ_PIDS_DIR > domyslna z configu).
$RequestedPidsDir = $PidsDir
. (Join-Path $PSScriptRoot 'config.ps1')   # $PortWebApp / $PortEngine / domyslna $PidsDir
if ($RequestedPidsDir) {
    $PidsDir = $RequestedPidsDir
} elseif ($env:SZ_PIDS_DIR) {
    $PidsDir = $env:SZ_PIDS_DIR
}

# Timeout ciszy portow to sprawa tego skryptu, nie stale projektu.
$PortSilenceTimeoutS = 10

$failed = 0
if (-not (Test-Path -LiteralPath $PidsDir)) {
    # Brak katalogu = nic nigdy nie startowalo albo juz posprzatane;
    # porty i tak dostana swoja szanse ponizej (plan: exit 0 TYLKO gdy milcza).
    Write-Output "no pids dir: $PidsDir"
} else {
    foreach ($file in Get-ChildItem -LiteralPath $PidsDir -Filter '*.pid' -File) {
        $name = $file.BaseName
        $raw = Get-Content -LiteralPath $file.FullName -Raw -ErrorAction SilentlyContinue
        $targetPid = 0
        if (-not [int]::TryParse(("$raw").Trim(), [ref]$targetPid)) {
            Write-Output "dead: $name"
            Remove-Item -LiteralPath $file.FullName -Force
            continue
        }
        $proc = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
        if ($null -eq $proc) {
            Write-Output "dead: $name"
            Remove-Item -LiteralPath $file.FullName -Force
            continue
        }
        # cmd.exe scala stdout/stderr taskkill na poziomie pliku, wiec PS 5.1 nie
        # podnosi nieistotnych linii stderr do NativeCommandError; $LASTEXITCODE zyje.
        cmd.exe /c "taskkill /PID $targetPid /T /F 2>&1" | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Write-Output "stopped: $name $targetPid"
            Remove-Item -LiteralPath $file.FullName -Force
        } else {
            Write-Output "failed: $name $targetPid"
            $failed++
        }
    }
}

# --- raport portow (PLAN E4): exit 0 tylko gdy 7864 i 1919 nie SLUCHAJA ---
$ports = @($PortWebApp, $PortEngine)
$deadline = (Get-Date).AddSeconds($PortSilenceTimeoutS)
while ($true) {
    # Pelna lista sluchaczy + filtr po porcie (a nie -LocalPort 7864,1919):
    # cmdlet rzuca blad NotFound, gdy zadany zestaw portowy jest pusty - a
    # pusta lista to wlasnie nasz sukces, wiec nie prosimy o blad na sciezce
    # szczesliwej.
    $listeners = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
        Where-Object { $ports -contains [int]$_.LocalPort })
    if ($listeners.Count -eq 0 -or (Get-Date) -ge $deadline) { break }
    Start-Sleep -Milliseconds 500
}

if ($listeners.Count -eq 0) {
    Write-Output ("stop: porty {0} i {1} milcza (zero LISTEN)" -f $PortWebApp, $PortEngine)
    if ($failed -gt 0) { exit 1 }
    exit 0
}

foreach ($l in $listeners) {
    $owner = Get-Process -Id $l.OwningProcess -ErrorAction SilentlyContinue
    $ownerName = if ($owner) { $owner.ProcessName } else { '<wlasnie zniknal>' }
    Write-Output ("stop: port {0} NADAL SLUCHA (PID {1} {2})" -f $l.LocalPort, $l.OwningProcess, $ownerName)
}
exit 1
