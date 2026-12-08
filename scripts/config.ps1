# config.ps1 - stale statyczne skryptow setup SkyrimZonos (E4.T1.M1).
# Dot-sourcowany przez Setup.ps1: definiuje tylko wartosci, zero akcji i zero wypisu.
# Zrodlo ASCII-only: Windows PowerShell 5.1 czyta .ps1 bez BOM jako ANSI.
#
# Uwaga pathowania: katalog projektu liczymy z $PSScriptRoot (katalog tego pliku = scripts/),
# NIE z $MyInvocation.MyCommand.Path (ta rozjezdza sie o poziom przy bat-wrapperach).

# Korzen repo = katalog nadrzedny nad scripts/.
$RepoRoot = Split-Path -Parent $PSScriptRoot

# --- Porty ---
$PortWebApp = 7864   # interfejs SkyrimZonos (Gradio)
$PortEngine = 1919   # serwer zonos3.cpp (zonos3-server, pelne Zonos HTTP API)

# --- Katalogi (wszystkie absolutne, zero cd gdziekolwiek) ---
$GgufDir   = Join-Path $RepoRoot 'gguf'
$LogsDir   = Join-Path $RepoRoot 'logs'
$EngineDir = Join-Path $RepoRoot 'engine'    # wypelniany w E4.T1.M2 (clone + build)
$PidsDir   = Join-Path $LogsDir 'pids'       # pliki .pid Start/Stop (E3.T4.M1)

# --- Zrodla ---
$EngineRepo = 'https://github.com/Zyphra/ZONOS3-Mini'
$HfRepo     = 'Zyphra/ZONOS3-Mini'

# Wagi GGUF: sciezki w repo HF (z prefiksem 'gguf/') + oczekiwane rozmiary co do bajta.
# Rozmiary potwierdzone z API HF i lfs.oid sha256 w docs/spike-c1.md (commit d2d142a8);
# 663491840 B z karty to INNY plik (backbone-ptq-edit.gguf) - nie uzywac.
# Lokalnie pliki trafia do <repo>\gguf\ dzieki temu prefiksowi + '--local-dir $RepoRoot'
# (dokladnie ta komende pobrano realnie: hf download Zyphra/ZONOS3-Mini gguf/... --local-dir .).
$GgufFiles = @(
    [pscustomobject]@{ HfPath = 'gguf/backbone-ptq.gguf'; Size = 663150624 },
    [pscustomobject]@{ HfPath = 'gguf/zac-keep2.gguf';    Size = 452325440 },
    [pscustomobject]@{ HfPath = 'gguf/spk-encoder.gguf';  Size = 45385728 }
)

# Pelen dekoder full_mr (E4.U6.M1): gguf/zac.gguf jest OPCJONALNY - Setup go
# pobiera, ale jego brak to degradacja wrapper do keep2_plain, nie blad Setup.
# Size i SHA256 (= lfs.oid) pobrane ZYWO z API HF tree/main/gguf 17.11.2026
# (rev d2d142a8) komenda z karty: curl -s huggingface.co/api/models/Zyphra/
# ZONOS3-Mini/tree/main/gguf. weights-check.ps1 porownuje z nimi obecnosc pliku.
$ZacGgufSize   = 2199903264
$ZacGgufSha256 = '9dc8e29cb681dae320bd77329c0f7a39806ad5de6c231ad111adab1a1f6774d8'

# --- Start/Stop (E4.T2.M1): stale flag serwera i health, tylko wartosci ---

# Interpreter venva dla wrappera i helperow; sciezka wspolna z probe-gradio.ps1.
$VenvPy = Join-Path $RepoRoot '.venv\Scripts\python.exe'

# Wagi na dysku (sciezki lokalne, nie nazwy HF). $ZacGguf jest OPCJONALNY:
# pelny dekoder full_mr; Start.ps1 podaje wowczas OBA --zac (pelny + keep2),
# bo bez tego capabilities moze nie pokazac keep2_plain, na ktory degradacja
# wrappera spada (E4.U6.M1).
$BackboneGguf     = Join-Path $GgufDir 'backbone-ptq.gguf'
$ZacKeep2Gguf     = Join-Path $GgufDir 'zac-keep2.gguf'
$ZacGguf          = Join-Path $GgufDir 'zac.gguf'
$SpkEncoderGguf   = Join-Path $GgufDir 'spk-encoder.gguf'
$DefaultVoicesDir = Join-Path $EngineDir 'assets\default_voices'

# Health (PLAN E4: silnik do 300 s, wrapper do 120 s - warm-up realny 20-60 s,
# NIE skracac). Capabilities sluzy tylko wydruku adresu/dekodera/jezykow.
$EngineHealthUrl       = "http://127.0.0.1:$PortEngine/v2/health"
$EngineCapabilitiesUrl = "http://127.0.0.1:$PortEngine/v2/capabilities"
$WrapperHealthUrl      = "http://127.0.0.1:$PortWebApp/health"
$EngineHealthTimeoutS  = 300
$WrapperHealthTimeoutS = 120

# Przekierowania Start-Process. Start-Process nie laczy obu strumieni w jeden
# plik (blad StreamReadRedirection), wiec stdout i err trafiaja do osobnych
# plikow; Defender: powtarzane '>>' = 'file in use', Start-Process nadpisuje.
# E4.U3: wrapper NIE ma przekierowan - jego wypis idzie do konsoli okna start.
$EngineOutLog  = Join-Path $LogsDir 'engine.out.log'
$EngineErrLog  = Join-Path $LogsDir 'engine.err.log'
