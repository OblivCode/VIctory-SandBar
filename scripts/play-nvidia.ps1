# Starts your own copy of the title on VIctory-SandBar through `victory.exe play` (apps\victory\src\play.rs), so it
# plays with the same switches as victory.exe started by hand: play.rs holds them all, this script adds only its
# options on top. Play-VIctory.cmd starts this; its options are this script's. Series X on a card with 12 GB of
# memory or more, else Series S (see -Console); 2560x1440 output, DLSS Quality when NVIDIA's files are there.
#
#   .\scripts\play-nvidia.ps1                               the game remembered (asked for in a window the first time)
#   .\scripts\play-nvidia.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe'   another game folder (remembered)
#   .\scripts\play-nvidia.ps1 -Console series-s             Series S (1280x720 inside, faster, softer); series-x, auto
#   .\scripts\play-nvidia.ps1 -RT on                        ray tracing on (off, on, hardware, software); saved as F1's
#   .\scripts\play-nvidia.ps1 -Exe ... -Dlss off            the title's own upscaling, no DLSS
#   .\scripts\play-nvidia.ps1 -Exe ... -Dlss balanced -FrameGen
#   .\scripts\play-nvidia.ps1 -Exe ... -Build diag          diagnostics build (slower; captures, timelines)
#   .\scripts\play-nvidia.ps1 -Exe ... -FrameGen -ForceMfg   3x DLSS frame generation on an RTX 40 through MFG Unlocker (a mod)
#   .\scripts\play-nvidia.ps1 -Exe ... -FgType fsr4 -FrameGen   AMD FSR 4 upscaling (quality) and FSR 4 frame generation (experimental)
#   .\scripts\play-nvidia.ps1 -Exe ... -WarmUsed            warm pipelines seen in earlier runs, then exit
#   .\scripts\play-nvidia.ps1 -Exe ... -More @{VICTORY_AMBIENT_SPECULAR='0'}   add or override switches
#   .\scripts\play-nvidia.ps1 -Exe ... -Preload             every shader and pipeline made first, with a progress
#                                                             window over the title's splash screen (-Splash <file or
#                                                             URL> for another picture, -NoPreloadWindow for none)
#   .\scripts\play-nvidia.ps1 -Exe ... -More VICTORY_AMBIENT_SPECULAR=0     the same where a hashtable
#       cannot be written (Steam's launch options); several pairs, comma-separated, in one -More
#
# In the game, F1 opens a settings menu (arrow keys pick and change, Enter does it). What it saves goes to
# sandbar-settings.txt in VICTORY_HOME, else %LOCALAPPDATA%\victory, the one file victory.exe play reads at every
# start, over this script's options. (A sandbar-settings.txt this script kept in the repository's folder before is
# moved there at the first start.)
#
# Build first (README). Run from a normal window, not as administrator. victory.exe play writes each run's log to
# the logs folder under VICTORY_HOME (default %LOCALAPPDATA%\victory); the preload's lines go to a log there too.
# Every VICTORY_... switch is described in a comment where the code reads it.
param(
    # The title. Remembered after the first start (VICTORY_GAME_EXE in sandbar-settings.txt); -Exe changes it.
    # Without either: game_scarlett_master.exe in VICTORY_GAME_DIR, beside this folder (the release zip's place),
    # in victory.toml's game_dir, or in ..\NVIDIA.Xbox.v1.0.2.1; else a window asks for it.
    [string]$Exe = '',
    [ValidateSet('diag', 'release')][string]$Build = 'release',
    # Which console the title runs as. auto (the default): a console chosen in F1 before, else Series X on a card
    # with 12 GB of memory or more and Series S below. The Series X profile renders 2560x1440 with the title's
    # full-size render targets and textures, and needs more card memory than a card under 12 GB has to spare;
    # Series S renders 1280x720 inside and fits.
    # series-x / series-s (or x / s): that one, saved as F1's CONSOLE row, so it stays until F1 or this changes it;
    # -Console auto given: the saved one is forgotten, the card's memory decides again.
    [ValidateSet('auto', 'series-x', 'series-s', 'x', 's')][string]$Console = 'auto',
    # The same as -Console series-s.
    [switch]$SeriesS,
    # Ray tracing, saved as F1's RAY TRACING row (it stays until F1 or this changes it); not given: as F1 has it
    # (off at first). on: ray tracing, on the card's ray tracing cores where it has them (DXR 1.1), else in
    # shaders; hardware: on the cores only; software: as on (F1's name for it); off: none.
    [ValidateSet('', 'off', 'on', 'software', 'hardware')][string]$RT = '',
    # 1440: output and scene 2560x1440 (Series X, the image is patched); 1080to1440: scene 1920x1080 upscaled by
    # the title; 4k: the stock Series X output (3840x2160).
    [ValidateSet('1440', '1080to1440', '4k')][string]$Res = '1440',
    # DLSS Super Resolution in place of the title's upscaling; needs NVIDIA Streamline (README).
    [ValidateSet('off', 'dlaa', 'quality', 'balanced', 'performance', 'ultraperformance')][string]$Dlss = 'quality',
    # DLSS Frame Generation (RTX 40 or later, hardware-accelerated GPU scheduling on); needs DLSS.
    [switch]$FrameGen,
    # Frames shown for each one rendered with -FrameGen: 2 to 6 (more than 2 needs an RTX 50).
    [ValidateRange(2, 6)][int]$FrameGenX = 2,
    # Frame generation made ready but off, so that the F1 menu switches it while playing (`--framegen-ready`).
    [switch]$FrameGenReady,
    # (The default now; still taken.)
    [switch]$NoFrameGenReady,
    # Which frame generation (`--fg-type`): auto, dlss, fsr (FSR 3), or fsr4 (experimental). AMD's FidelityFX DLLs:
    # VICTORY_FIDELITYFX_DIR, else amd-sdk\FidelityFX\bin here (Get-AMD-FSR.cmd), else victory.exe's own.
    [ValidateSet('auto', 'dlss', 'fsr', 'fsr4')][string]$FgType = 'auto',
    # Frames a second at most (`--fps`; 30: the title's own rate, 1000: no cap).
    [ValidateRange(1, 1000)][int]$Fps = 1000,
    # (No longer used: the frame pacing is victory.exe play's own. Still taken, so older shortcuts start.)
    [switch]$FixedStep,
    [switch]$ForceMfg,
    # Every shader and the loading pipelines made first (`victory preload`), then the game; the F1 menu's
    # PRELOAD SHADERS starts this again with it.
    [switch]$Preload,
    # The preload shows its progress in a window (scripts\preload-window.ps1) over the title's own splash screen
    # (SplashScreenImage in MicrosoftGame.config beside -Exe), or over the picture -Splash names: a file, or an
    # http(s) URL fetched once into %LOCALAPPDATA%\victory\splash. -NoPreloadWindow: in this window only.
    [string]$Splash = '',
    [switch]$NoPreloadWindow,
    # The start screen (console, resolution, Preload shaders or Play) is left out; the F1 menu's restarts leave it
    # out too.
    [switch]$NoStartScreen,
    [switch]$WarmUsed,
    # (No longer used: what the F1 menu saved always applies; change it in F1. Still taken, so older shortcuts
    # start.)
    [switch]$NoMenu,
    # Switches to add or override (`--set`): a hashtable (`-More @{VICTORY_X='1'}`), or, where a hashtable
    # cannot be written — Steam's launch options hand every argument over as it was typed, and
    # anything else starting this with -File does too, and no parameter can be given twice —
    # `NAME=VALUE`, several of them comma-separated in one `-More`.
    [object[]]$More = @()
)
$repo = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'preload-window.ps1')
$preloadWindow = $null
# The F1 menu's "PRELOAD SHADERS" asks for a preload with VICTORY_PRELOAD=1, its "CLEAR SHADER CACHE" for a clear
# with VICTORY_CLEAR_SHADERS=1: read here, before victory.exe play clears the switches left in this window.
$preload = $Preload -or $env:VICTORY_PRELOAD -eq '1'
$clearShaders = $env:VICTORY_CLEAR_SHADERS -eq '1'
if ($NoMenu) { Write-Host '-NoMenu is no longer used: what the F1 menu saved applies (change it in F1).' }
if ($FixedStep) { Write-Host "-FixedStep is no longer used: the frame pacing is victory.exe play's own." }

# The F1 menu's file: the one victory.exe play reads. Before, this script kept it in the repository's folder when
# VICTORY_HOME was not set; such a file is moved to the home once, so its choices stay.
$homeDir = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
$menuFile = Join-Path $homeDir 'sandbar-settings.txt'
$oldMenu = Join-Path $repo 'sandbar-settings.txt'
if (-not $env:VICTORY_HOME -and (Test-Path -LiteralPath $oldMenu) -and -not (Test-Path -LiteralPath $menuFile)) {
    New-Item -ItemType Directory -Force -Path $homeDir | Out-Null
    Move-Item -LiteralPath $oldMenu -Destination $menuFile
    Write-Host "F1 settings moved to $menuFile (victory.exe play's file)."
}

# -More: a hashtable from a PowerShell window, or NAME=VALUE strings where one cannot be written.
$set = [ordered]@{}
foreach ($item in $More) {
    if ($item -is [System.Collections.IDictionary]) {
        foreach ($k in $item.Keys) { $set["$k"] = "$($item[$k])" }
        continue
    }
    # A comma inside a value is left alone (VICTORY_LEAVE_OUT has one): only a comma in front of another NAME=
    # separates.
    foreach ($pair in ("$item" -split ',(?=\s*VICTORY_[A-Z0-9_]+\s*=)')) {
        if ($pair -match '^\s*(VICTORY_[A-Z0-9_]+)\s*=(.*)$') { $set[$Matches[1]] = $Matches[2].Trim() }
        elseif ("$pair") { Write-Host "Ignoring -More `"$pair`": not NAME=VALUE." }
    }
}

# NVIDIA's and AMD's files where this repository's Get-NVIDIA-DLSS.cmd and Get-AMD-FSR.cmd put them, unless named
# already: victory.exe play keeps VICTORY_STREAMLINE_DIR and VICTORY_FIDELITYFX_DIR and looks in its own places
# otherwise.
$sl = Join-Path $repo 'nvidia-sdk\Streamline\bin\x64'
if (-not $env:VICTORY_STREAMLINE_DIR -and (Test-Path (Join-Path $sl 'sl.interposer.dll'))) { $env:VICTORY_STREAMLINE_DIR = (Resolve-Path -LiteralPath $sl).ProviderPath }
$fx = Join-Path $repo 'amd-sdk\FidelityFX\bin'
if (-not $env:VICTORY_FIDELITYFX_DIR -and (Test-Path -LiteralPath $fx)) { $env:VICTORY_FIDELITYFX_DIR = (Resolve-Path -LiteralPath $fx).ProviderPath }

$victory = Join-Path $repo "target\$Build\victory.exe"
# VICTORY_PLAY_EXE=<path>: that victory.exe instead (never built here). The driver keeps its compiled pipelines by
# the program's path, so another build started from a path played before does not make them again.
if ($env:VICTORY_PLAY_EXE -and (Test-Path -LiteralPath $env:VICTORY_PLAY_EXE)) { $victory = $env:VICTORY_PLAY_EXE }
# The release zip's victory.exe, beside this folder, where nothing is built.
if (-not (Test-Path $victory) -and (Test-Path (Join-Path $repo 'victory.exe'))) { $victory = Join-Path $repo 'victory.exe' }
# Built here when it is not, and again when the checkout's commit is not the one it was built from (a git pull):
# the commit of the last build is kept beside it (victory.commit). Edits not committed do not count.
$stamp = Join-Path (Split-Path $victory -Parent) 'victory.commit'
$head = ''
if ((Test-Path (Join-Path $repo '.git')) -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $head = "$(git -C $repo rev-parse HEAD 2>$null)".Trim()
}
$builtFrom = if (Test-Path -LiteralPath $stamp) { (Get-Content -LiteralPath $stamp -Raw).Trim() } else { '' }
$stale = $head -and (Test-Path $victory) -and $builtFrom -ne $head -and $victory -like (Join-Path $repo 'target\*')
if (-not (Test-Path $victory) -or $stale) {
    $have = Test-Path $victory
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        if (-not $have) { Write-Host "No $victory, and no cargo to build it with: install Rust (README), then start this again."; exit 1 }
        Write-Host "victory.exe was built from another commit, and there is no cargo to build it again: starting it as it is."
    } else {
        Write-Host $(if ($have) { "Building the layer again: the checkout is at $($head.Substring(0, 8)), victory.exe was built from $(if ($builtFrom) { $builtFrom.Substring(0, [Math]::Min(8, $builtFrom.Length)) } else { 'an unknown commit' }) ..." } else { 'Building the layer (a few minutes the first time) ...' })
        Push-Location $repo
        try {
            if ($Build -eq 'diag') { cargo build --locked --profile diag -p victory --features diagnostics }
            else { cargo build --release --locked -p victory }
            $built = $LASTEXITCODE -eq 0
        } finally { Pop-Location }
        if (-not (Test-Path $victory)) { Write-Host "The build did not make $victory."; exit 1 }
        if ($built -and $head) { Set-Content -LiteralPath $stamp -Value $head -Encoding ASCII }
        elseif (-not $built) { Write-Host 'The build failed (see above): starting the victory.exe built before.' }
    }
}
# sandbar-settings.txt: F1's file. A line of it, or '' (the last one wins, as victory.exe play reads it).
function Get-SettingsLine([string]$Name) {
    if (-not (Test-Path -LiteralPath $menuFile)) { return '' }
    $value = ''
    foreach ($line in [IO.File]::ReadAllLines($menuFile)) {
        if ($line -match '^\s*([A-Z0-9_]+)\s*=(.*)$' -and $Matches[1] -eq $Name) { $value = $Matches[2].Trim() }
    }
    return $value
}
# Sets one line of it (others as they are; the F1 menu keeps lines it does not know); -Remove: no such line (an
# empty value is not the same: `VICTORY_MENU_CONSOLE=` reads as Series X).
function Set-SettingsLine([string]$Name, [string]$Value, [switch]$Remove) {
    $lines = [Collections.Generic.List[string]]::new()
    if (Test-Path -LiteralPath $menuFile) { $lines.AddRange([string[]][IO.File]::ReadAllLines($menuFile)) }
    else { $lines.Add('# Saved by the F1 menu; applied over the play settings at every start (an empty value: unset).') }
    $kept = [Collections.Generic.List[string]]::new()
    foreach ($line in $lines) { if (-not ($line -match '^\s*([A-Z0-9_]+)\s*=' -and $Matches[1] -eq $Name)) { $kept.Add($line) } }
    if (-not $Remove) { $kept.Add("$Name=$Value") }
    New-Item -ItemType Directory -Force -Path $homeDir | Out-Null
    [IO.File]::WriteAllLines($menuFile, [string[]]$kept, [Text.UTF8Encoding]::new($false))
}

# The title (see -Exe): absolute before the folder changes below.
$saved = Get-SettingsLine 'VICTORY_GAME_EXE'
$candidates = @()
if ($Exe) { $candidates += $Exe }
else {
    if ($saved) { $candidates += $saved }
    if ($env:VICTORY_GAME_DIR) { $candidates += $env:VICTORY_GAME_DIR }
    $candidates += $repo
    $toml = Join-Path $repo 'victory.toml'
    if ((Test-Path -LiteralPath $toml) -and ((Get-Content -LiteralPath $toml -Raw) -match "(?m)^\s*game_dir\s*=\s*['""]([^'""]+)['""]")) { $candidates += $Matches[1] }
    $candidates += (Join-Path $repo '..\NVIDIA.Xbox.v1.0.2.1')
}
$found = $null
foreach ($c in $candidates) {
    if ($c -and (Test-Path -LiteralPath $c -PathType Container)) { $c = Join-Path $c 'game_scarlett_master.exe' }
    if ($c -and (Test-Path -LiteralPath $c -PathType Leaf)) { $found = (Resolve-Path -LiteralPath $c).ProviderPath; break }
}
if (-not $found) {
    $why = if ($Exe) { "Not found: $Exe" } else { '' }
    $picked = Select-GameExe $why
    if (-not $picked) { $picked = (Read-Host 'Path to your own dump''s game_scarlett_master.exe (or its folder; Enter: stop)').Trim('"', ' ') }
    if ($picked -and (Test-Path -LiteralPath $picked -PathType Container)) { $picked = Join-Path $picked 'game_scarlett_master.exe' }
    if ($picked -and (Test-Path -LiteralPath $picked -PathType Leaf)) { $found = (Resolve-Path -LiteralPath $picked).ProviderPath }
    if (-not $found) { Write-Host 'No game_scarlett_master.exe: give it with -Exe, or set VICTORY_GAME_DIR.'; exit 2 }
}
$Exe = $found
if ($saved -ne $Exe) { Set-SettingsLine 'VICTORY_GAME_EXE' $Exe; Write-Host "Game: $Exe (remembered in $menuFile)" }

# -Console and -RT given: saved as F1's rows, which win over victory.exe play's options at every start.
if ($SeriesS) { $Console = 'series-s' }
switch ($Console) { 'x' { $Console = 'series-x' } 's' { $Console = 'series-s' } }
if ($Console -ne 'auto') { Set-SettingsLine 'VICTORY_MENU_CONSOLE' $Console }
elseif ($PSBoundParameters.ContainsKey('Console')) { Set-SettingsLine 'VICTORY_MENU_CONSOLE' -Remove }
if ($RT) { Set-SettingsLine 'VICTORY_MENU_RT' $(if ($RT -eq 'on') { 'software' } else { $RT }) }
# auto: a console F1 saved stands; else victory.exe play picks it by the card's memory (12 GB, see -Console) and
# says which.
$chosen = Get-SettingsLine 'VICTORY_MENU_CONSOLE'

# The start screen (scripts\preload-window.ps1, Show-StartScreen): the console, its resolution, upscaling, ray
# tracing, frame generation, the game's pools in video memory, and Preload shaders or Play, saved as F1's rows. Not on the F1 menu's restarts (they say what to do), nor with -Preload, -WarmUsed or
# -NoStartScreen. The card's memory here only names what auto picks; victory.exe play picks it itself.
if (-not $NoStartScreen -and -not $preload -and -not $WarmUsed -and -not $clearShaders) {
    $cardGb = 0
    try {
        $m = [uint64]0
        foreach ($k in (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue)) {
            $v = $k.'HardwareInformation.qwMemorySize'
            if ($v -is [byte[]]) { $v = [BitConverter]::ToUInt64($v, 0) }
            if ($v -and [uint64]$v -gt $m) { $m = [uint64]$v }
        }
        $cardGb = [int][math]::Floor(($m + 512MB) / 1GB)
    } catch { }
    $xRes = Get-SettingsLine 'VICTORY_MENU_RES'; if (-not $xRes) { $xRes = $Res }
    $sRes = Get-SettingsLine 'VICTORY_MENU_S_RES'; if (-not $sRes) { $sRes = '720' }
    # F1's DLSS, RAY TRACING, FRAME GENERATION and GAME POOLS IN VIDEO MEMORY rows as saved; else -Dlss, off,
    # -FrameGen, and both pools (pool A alone on a card under 12 GB).
    $sDlss = Get-SettingsLine 'VICTORY_MENU_DLSS'; if (-not $sDlss) { $sDlss = $Dlss }
    $sRt = Get-SettingsLine 'VICTORY_MENU_RT'; if (-not $sRt) { $sRt = 'off' }
    $sPools = Get-SettingsLine 'VICTORY_MENU_CARD_POOLS'; if (-not $sPools) { $sPools = if ($cardGb -gt 0 -and $cardGb -lt 12) { 'a' } else { 'both' } }
    # (The Series X profile's own pick: none unless picked.)
    $xPools = Get-SettingsLine 'VICTORY_MENU_X_CARD_POOLS'; if (-not $xPools) { $xPools = 'none' }
    # (F1's FRAME GENERATION row: 0 off, 2 to 6 frames shown for each one rendered; an older file's 1 is 2.)
    $sFg = Get-SettingsLine 'VICTORY_MENU_FRAMEGEN'; if ($sFg -eq '1') { $sFg = '2' }
    if ($sFg -notin '0', '2', '3', '4', '5', '6') { $sFg = if ($FrameGen) { [string]$FrameGenX } else { '0' } }
    $picked = Show-StartScreen (Get-SplashImage $Exe $Splash) $cardGb $(if ($chosen) { $chosen } else { 'auto' }) $xRes $sRes $sDlss $sRt $sPools $sFg $xPools
    if ($picked) {
        if ($picked.Action -eq 'quit') { Write-Host 'Quit from the start screen.'; exit 0 }
        if ($picked.Console -eq 'auto') { if ($chosen) { Set-SettingsLine 'VICTORY_MENU_CONSOLE' -Remove } }
        else { Set-SettingsLine 'VICTORY_MENU_CONSOLE' $picked.Console }
        $runsS = $picked.Console -eq 'series-s' -or ($picked.Console -eq 'auto' -and $cardGb -lt 12)
        Set-SettingsLine $(if ($runsS) { 'VICTORY_MENU_S_RES' } else { 'VICTORY_MENU_RES' }) $picked.Res
        # Saved only when changed here: a row F1 never saved keeps following victory.exe play's own default.
        if ($picked.Dlss -and $picked.Dlss -ne $sDlss) { Set-SettingsLine 'VICTORY_MENU_DLSS' $picked.Dlss }
        if ($picked.Rt -and $picked.Rt -ne $sRt) { Set-SettingsLine 'VICTORY_MENU_RT' $picked.Rt }
        if ($picked.Pools -and $picked.Pools -ne $(if ($runsS) { $sPools } else { $xPools })) {
            Set-SettingsLine $(if ($runsS) { 'VICTORY_MENU_CARD_POOLS' } else { 'VICTORY_MENU_X_CARD_POOLS' }) $picked.Pools
        }
        if ($picked.Fg -and $picked.Fg -ne $sFg) { Set-SettingsLine 'VICTORY_MENU_FRAMEGEN' $picked.Fg }
        $chosen = Get-SettingsLine 'VICTORY_MENU_CONSOLE'
        if ($picked.Action -eq 'preload') { $preload = $true }
    }
}
if ($chosen) { Write-Host "Console: $chosen (saved; -Console or F1 changes it)" }

# -ForceMfg: MFG Unlocker (github.com/dashdogy/MFG-Unlocker, someone else's MIT mod) fetched by `victory get-mfg`
# and loaded by victory.exe play, and 3x where frame generation would be 2x.
if ($ForceMfg) {
    & $victory get-mfg
    $set['VICTORY_MFG_UNLOCKER'] = '1'; $set['VICTORY_FORCE_MFG_RTX40'] = '1'
    if ($FrameGenX -eq 2) { $FrameGenX = 3 }
}

# The optional ReShade host has its own application directory. DXGI and its add-ons are discovered next to that
# executable, including at process start. For an RTX 40, install the full add-on edition of ReShade and the
# optional mavismmg/MFGAdaUnlock-RenoDx add-on in target/<build>/ada-mfg. In a new PowerShell session set
# $env:NVIDIA_ADA_MFG='1', then start this with -FrameGen -FrameGenX 4 (2 through 6).
if ($env:NVIDIA_ADA_MFG -eq '1') {
    $hostDir = Join-Path $repo "target\$Build\ada-mfg"
    foreach ($file in 'dxgi.dll', 'renodx-mfgunlock.addon64') {
        if (-not (Test-Path -LiteralPath (Join-Path $hostDir $file) -PathType Leaf)) {
            throw "The optional Ada MFG host is missing $file in $hostDir"
        }
    }
    $hostExe = Join-Path $hostDir 'victory.exe'
    if (-not (Test-Path -LiteralPath $hostExe) -or (Get-FileHash $victory).Hash -ne (Get-FileHash $hostExe).Hash) {
        Copy-Item -LiteralPath $victory -Destination $hostExe -Force -ErrorAction Stop
    }
    $victory = $hostExe
}

# victory.exe play's options; -More as --set.
$playArgs = @('play', $Exe, '--res', $Res, '--dlss', $Dlss, '--fg-type', $FgType, '--fps', [string]$Fps)
if ($FrameGen) { $playArgs += @('--framegen', [string]$FrameGenX) }
elseif ($FrameGenReady -and -not $NoFrameGenReady) { $playArgs += '--framegen-ready' }
foreach ($k in $set.Keys) { $playArgs += @('--set', "$k=$($set[$k])") }
# The F1 menu's restarts (PRELOAD SHADERS, CLEAR SHADER CACHE, a new console) come back through this script, so a
# preload shows its window: this script and its own options, the title as $env:VICTORY_MENU_EXE (play.rs
# set_restart, menu.rs restart_as).
$q = { param($v) "'" + ("$v" -replace "'", "''") + "'" }
$again = @('-Exe', '$env:VICTORY_MENU_EXE', '-NoStartScreen')
foreach ($name in $PSBoundParameters.Keys) {
    # -Console and -RT are saved already; given again they would undo what F1 changed before its restart.
    if ($name -in 'Exe', 'Preload', 'WarmUsed', 'More', 'NoMenu', 'FixedStep', 'Console', 'SeriesS', 'RT', 'NoStartScreen') { continue }
    $v = $PSBoundParameters[$name]
    if ($v -is [System.Management.Automation.SwitchParameter]) { if ($v.IsPresent) { $again += "-$name" } }
    else { $again += @("-$name", (& $q $v)) }
}
$mores = @($set.Keys | Where-Object { $_ -notlike 'VICTORY_MENU_*' } | ForEach-Object { "$_=$($set[$_])" })
if ($mores) { $again += @('-More', (& $q ($mores -join ','))) }
$playArgs += @('--set', "VICTORY_MENU_SCRIPT=$PSCommandPath", '--set', "VICTORY_MENU_SCRIPT_ARGS=$($again -join ' ')")

# The preload's and the warm-up's lines go to a log of their own; victory.exe play writes the game's.
$logs = Join-Path $homeDir 'logs'; New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ('victory-sandbar-script-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date))
$writer = [IO.StreamWriter]::new($log, $false, [Text.UTF8Encoding]::new($false)); $writer.AutoFlush = $true
$writer.WriteLine("# build=$Build preload=$preload warm-used=$WarmUsed victory.exe " + ($playArgs -join ' '))
Push-Location $repo   # victory.toml is read from here
try {
    # `victory preload` and `victory warm` put victory.exe play's switches (and the F1 menu's) into their own
    # environment (main.rs, play::apply_defaults), so what they make is what the game looks for; -More's switches
    # are given to them too, as --set gives them to the game.
    foreach ($k in $set.Keys) { Set-Item "Env:$k" $set[$k] }
    if ($clearShaders) {
        & $victory clear-shaders 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine("# clear-shaders: $line"); $line }
    }
    if ($WarmUsed) {
        $warmArgs = @('warm', '--used')
        if ($set['VICTORY_PRELOAD_JOBS'] -match '^[1-9][0-9]*$') { $warmArgs += @('--jobs', $set['VICTORY_PRELOAD_JOBS']) }
        & $victory @warmArgs 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine($line); $line }
        exit $LASTEXITCODE
    }
    if ($preload) {
        Write-Host 'Preloading shaders before the game starts. This takes a while (see the lines below).'
        $began = Get-Date
        if (-not $NoPreloadWindow) {
            $preloadWindow = Start-PreloadWindow -Splash (Get-SplashImage $Exe $Splash) -Icon (Get-SplashIcon $Exe) `
                -StateFile (Join-Path $env:LOCALAPPDATA 'victory\preload-last.txt')
        }
        # (Split-Path -LiteralPath with -Parent: no such parameter set in Windows PowerShell 5.1.)
        & $victory preload ([IO.Path]::GetDirectoryName($Exe)) 2>&1 | ForEach-Object {
            $line = "$_"; $writer.WriteLine("# preload: $line"); Update-PreloadWindow $preloadWindow $line; $line
        }
        $code = $LASTEXITCODE
        $minutes = ((Get-Date) - $began).TotalMinutes
        $how = if ($preloadWindow -and $preloadWindow.Skipped) { 'skipped (what it did is kept)' } elseif ($code -eq 0) { 'done' } else { "ended with code $code" }
        $said = 'Preload {0} after {1:N1} min. Starting the game.' -f $how, $minutes
        $writer.WriteLine("# $said"); Write-Host $said
        Complete-PreloadWindow $preloadWindow ('Preload {0} after {1:N1} min.' -f $how, $minutes) ($code -eq 0)
    }
    # Done here: not asked of the game's start again.
    Remove-Item Env:VICTORY_PRELOAD, Env:VICTORY_CLEAR_SHADERS -ErrorAction SilentlyContinue
    # DLSS Enabler (winmm.dll beside victory.exe) stays off in a process with a console window or console output,
    # so the layer runs without a window and its output comes through a pipe.
    $env:VFG_BIN = $victory
    $quotedArgs = ($playArgs | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join ' '
    $psi = [Diagnostics.ProcessStartInfo]::new('cmd.exe', ('/d /s /c ""%VFG_BIN%" {0} 2>&1"' -f $quotedArgs))
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true; $psi.RedirectStandardOutput = $true
    $psi.StandardOutputEncoding = [Text.UTF8Encoding]::new($false); $psi.WorkingDirectory = $repo
    $p = [Diagnostics.Process]::Start($psi)
    while ($null -ne ($line = $p.StandardOutput.ReadLine())) { $writer.WriteLine($line); $line }
    $p.WaitForExit()
    $global:LASTEXITCODE = $p.ExitCode
}
finally { Pop-Location; $writer.Dispose(); Close-PreloadWindow $preloadWindow }
# What `victory play` returned: a title that failed is a failed start for whoever called this script.
exit $LASTEXITCODE
