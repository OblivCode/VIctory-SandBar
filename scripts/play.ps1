# Starts the title through `victory.exe play` (apps\victory\src\play.rs, where every default switch is set) as the
# Series S, at 1280x720.
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Build        target\diag (the default, the build all measurements are of) or target\release
# -More         other settings: -More @{VICTORY_PANEL='1'} (given to victory.exe play as --set)
# Device-removed data keeps page faults only (VICTORY_D3D12_DRED=faults, play.rs): for a device loss,
# -More @{VICTORY_D3D12_DRED='light'}.
# What the F1 menu saved (sandbar-settings.txt in VICTORY_HOME, else %LOCALAPPDATA%\victory) applies at every start.
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{}
)
$set = [ordered]@{ VICTORY_DISPLAY_MODE = '1280x720' }
if ($Safe) { $set.VICTORY_UNDER_WIDE = '0'; $set.VICTORY_LAND_ECHO = '0' }
if ($RayTracing) { $set.VICTORY_BVH_BUILDER = '1' }
foreach ($k in $More.Keys) { $set[$k] = "$($More[$k])" }

$victory = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
if (-not (Test-Path $victory)) { Write-Host "No $victory. Build it first (README.md)."; exit 1 }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; exit 1 }
$Exe = (Resolve-Path $Exe).Path
$playArgs = @('play', $Exe, '--series-s')
foreach ($k in $set.Keys) { $playArgs += @('--set', "$k=$($set[$k])") }
Push-Location (Join-Path $PSScriptRoot '..')   # victory.toml is looked for here
try { & $victory @playArgs } finally { Pop-Location }
exit $LASTEXITCODE
