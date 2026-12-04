@echo off
rem Double click: starts your own copy of the title through scripts\play-nvidia.ps1 and victory.exe play
rem (apps\victory\src\play.rs holds every default switch; F1 in the game changes them, saved in
rem sandbar-settings.txt, and F1's choices win over this file's). A preload (F1's PRELOAD SHADERS, or -Preload)
rem shows its progress in a window; a window asks for game_scarlett_master.exe when it is not found. ASCII only.
rem   Play-VIctory.cmd                   Series X with 12 GB of card memory or more, Series S below
rem   Play-VIctory.cmd -Preload          any of scripts\play-nvidia.ps1's options as well (-Res 1440, -Dlss off, ...)
setlocal EnableExtensions DisableDelayedExpansion
set "PS1=%~dp0scripts\play-nvidia.ps1"
if not exist "%PS1%" (
  echo Not found: %PS1% 1>&2
  pause
  exit /b 2
)
rem The largest card's memory in whole GB (the display adapters' qwMemorySize); 0 when it cannot be read.
set "cardgb=0"
for /f "delims=" %%G in ('powershell -NoProfile -Command "$m=[uint64]0; foreach ($k in (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue)) { $v=$k.'HardwareInformation.qwMemorySize'; if ($v -is [byte[]]) { $v=[BitConverter]::ToUInt64($v, 0) }; if ($v -and [uint64]$v -gt $m) { $m=[uint64]$v } }; [math]::Floor($m / 1GB)" 2^>nul') do set "cardgb=%%G"
set "console="
set "pick=Series X"
if %cardgb% LSS 12 (set "console=-SeriesS" & set "pick=Series S")
echo %* | findstr /i /c:"-SeriesS" >nul && (set "console=" & set "pick=Series S")
echo Card memory %cardgb% GB: %pick% (a console chosen in F1 wins over this)
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %console% %*
set "code=%errorlevel%"
if not "%code%"=="0" pause
exit /b %code%
