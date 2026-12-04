@echo off
rem Double click: starts your own copy of the title through victory.exe play (apps\victory\src\play.rs holds
rem every default switch; F1 in the game changes them, saved in sandbar-settings.txt, and F1's choices win
rem over this file's). ASCII only.
rem   Play-VIctory.cmd                   Series X with 12 GB of card memory or more, Series S below
rem   Play-VIctory.cmd --res 1440        any of victory.exe play's options as well (victory.exe play --help)
rem The title: game_scarlett_master.exe beside this file, else in VICTORY_GAME_DIR, else in
rem ..\NVIDIA.Xbox.v1.0.2.1.
setlocal EnableExtensions DisableDelayedExpansion
set "game=%~dp0game_scarlett_master.exe"
if not exist "%game%" if defined VICTORY_GAME_DIR set "game=%VICTORY_GAME_DIR%\game_scarlett_master.exe"
if not exist "%game%" set "game=%~dp0..\NVIDIA.Xbox.v1.0.2.1\game_scarlett_master.exe"
if not exist "%game%" (
  echo Put this next to game_scarlett_master.exe in your own dump, or set VICTORY_GAME_DIR to its folder. 1>&2
  pause
  exit /b 2
)
set "runner=%~dp0victory.exe"
if not exist "%runner%" set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" (
  echo Extract the Windows release here or run cargo build --release --locked -p victory. 1>&2
  pause
  exit /b 2
)
rem The largest card's memory in whole GB (the display adapters' qwMemorySize); 0 when it cannot be read.
set "cardgb=0"
for /f "delims=" %%G in ('powershell -NoProfile -Command "$m=[uint64]0; foreach ($k in (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue)) { $v=$k.'HardwareInformation.qwMemorySize'; if ($v -is [byte[]]) { $v=[BitConverter]::ToUInt64($v, 0) }; if ($v -and [uint64]$v -gt $m) { $m=[uint64]$v } }; [math]::Floor($m / 1GB)" 2^>nul') do set "cardgb=%%G"
set "console="
set "pick=Series X"
if %cardgb% LSS 12 (set "console=--series-s" & set "pick=Series S")
echo %* | findstr /i /c:"--series-s" >nul && (set "console=" & set "pick=Series S")
echo Card memory %cardgb% GB: %pick% (a console chosen in F1 wins over this)
"%runner%" play "%game%" %console% %*
exit /b %errorlevel%
