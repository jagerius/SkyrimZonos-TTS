# weights-check.ps1 - verify downloaded GGUF weights: exact byte size + SHA256 hash.
# On success appends a "## Wagi" section with "SHA256 <hash> <file>" lines to docs/spike-c1.md
# (regenerated idempotently on every run - old SHA256 lines are replaced, never duplicated).
# Exit code: 0 only when all three required files exist with the expected byte size;
# the OPTIONAL gguf\zac.gguf (E4.U6.M1) exits 0 when absent and must match size+sha256 when present.
# ASCII-only source: Windows PowerShell 5.1 reads BOM-less .ps1 as ANSI.

$ErrorActionPreference = 'Stop'

# config.ps1 = jedyne zrodlo prawdy o sciezkach i oczekiwanych wartosciach
# (RepoRoot, ZacGguf, ZacGgufSize, ZacGgufSha256); dot-source nie wykonuje akcji.
. (Join-Path (Split-Path -Parent $PSScriptRoot) 'config.ps1')
$reportPath = Join-Path $RepoRoot 'docs\spike-c1.md'

# Expected sizes confirmed against the HuggingFace API for Zyphra/ZONOS3-Mini (card E0.T1.M2).
# Correction: the card quoted 663491840 B for backbone-ptq - that is the size of the DIFFERENT
# file backbone-ptq-edit.gguf. Live API (tree/main/gguf, commit d2d142a8) gives 663150624 B for
# backbone-ptq.gguf, and its LFS sha256 matches the downloaded file exactly (see docs/spike-c1.md).
$expected = @(
    [pscustomobject]@{ File = 'gguf\backbone-ptq.gguf'; Size = 663150624 },
    [pscustomobject]@{ File = 'gguf\zac-keep2.gguf';    Size = 452325440 },
    [pscustomobject]@{ File = 'gguf\spk-encoder.gguf';  Size = 45385728 }
)

$failures = New-Object System.Collections.Generic.List[string]
$verified = New-Object System.Collections.Generic.List[object]

foreach ($w in $expected) {
    $path = Join-Path $RepoRoot $w.File
    if (-not (Test-Path -LiteralPath $path)) {
        $failures.Add("BRAK PLIKU: $($w.File)")
        continue
    }
    $actual = (Get-Item -LiteralPath $path).Length
    if ($actual -ne $w.Size) {
        # A wrong size means a torn/corrupt download: the operator must delete it
        # and run "hf download" again (it resumes/re-fetches on its own).
        $failures.Add("$($w.File): rozmiar $actual B, oczekiwano $($w.Size) B - plik usuniety i pobrany ponownie (usun plik i powtorz hf download)")
        continue
    }
    $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower()
    $verified.Add([pscustomobject]@{ Name = (Split-Path -Leaf $w.File); Size = $actual; Hash = $hash })
    Write-Output ("OK  {0}  {1} B  sha256={2}" -f $w.File, $actual, $hash)
}

# gguf\zac.gguf (E4.U6.M1): pelny dekoder full_mr jest OPCJONALNY. Brak =
# normalna degradacja wrappera do keep2_plain (exit 0); obecny = musi sie
# zgadzac co do bajta i lfs.oid (pobranych zywo z API HF, patrz config.ps1).
if (-not (Test-Path -LiteralPath $ZacGguf)) {
    Write-Output ("OK  {0}  (opcjonalny, brak - degradacja keep2_plain)" -f 'gguf\zac.gguf')
} else {
    $zacActual = (Get-Item -LiteralPath $ZacGguf).Length
    if ($zacActual -ne $ZacGgufSize) {
        $failures.Add("gguf\zac.gguf: rozmiar $zacActual B, oczekiwano $($ZacGgufSize) B - plik usuniety i pobrany ponownie (usun plik i powtorz hf download)")
    } else {
        $zacHash = (Get-FileHash -LiteralPath $ZacGguf -Algorithm SHA256).Hash.ToLower()
        if ($zacHash -ne $ZacGgufSha256.ToLower()) {
            $failures.Add("gguf\zac.gguf: sha256 $zacHash, oczekiwano $($ZacGgufSha256) (lfs.oid HF) - usun plik i powtorz hf download")
        } else {
            $verified.Add([pscustomobject]@{ Name = 'zac.gguf'; Size = $zacActual; Hash = $zacHash })
            Write-Output ("OK  {0}  {1} B  sha256={2}" -f 'gguf\zac.gguf', $zacActual, $zacHash)
        }
    }
}

if ($failures.Count -gt 0) {
    foreach ($f in $failures) { Write-Output ("BLAD {0}" -f $f) }
    exit 1
}

# Report: replace any previous "## Wagi" block, then append the freshly computed one.
$docsDir = Split-Path -Parent $reportPath
if (-not (Test-Path -LiteralPath $docsDir)) { New-Item -ItemType Directory -Path $docsDir | Out-Null }
$existing = @()
if (Test-Path -LiteralPath $reportPath) {
    $existing = @(Get-Content -LiteralPath $reportPath |
        Where-Object { $_ -notmatch '^SHA256 ' -and $_ -ne '## Wagi' })
}
$section = @('', '## Wagi', '')
$section += @($verified | ForEach-Object { "SHA256 $($_.Hash) $($_.Name)" })
Set-Content -LiteralPath $reportPath -Value ($existing + $section) -Encoding UTF8

Write-Output ("WPISANO {0} linii SHA256 do {1}" -f $verified.Count, $reportPath)
exit 0
