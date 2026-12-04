@echo off
rem Double click: starts your own copy of the title through victory.exe play (apps\victory\src\play.rs holds
rem every default switch; F1 in the game changes them, saved in sandbar-settings.txt). ASCII only.
rem   Play-VIctory.cmd                   the Series S profile
rem   Play-VIctory.cmd --res 1440        any of victory.exe play's options instead (victory.exe play --help)
setlocal EnableExtensions DisableDelayedExpansion
if not defined VICTORY_GAME_DIR set "VICTORY_GAME_DIR=%~dp0..\NVIDIA.Xbox.v1.0.2.1"
if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" (
  echo Set VICTORY_GAME_DIR to your own dump folder containing game_scarlett_master.exe. 1>&2
  exit /b 2
)
set "runner=%~dp0victory.exe"
if not exist "%runner%" set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" (
  echo Extract the Windows release here or run cargo build --release --locked -p victory. 1>&2
  exit /b 2
)
if "%~1"=="" (
  "%runner%" play "%VICTORY_GAME_DIR%\game_scarlett_master.exe" --series-s
) else (
  "%runner%" play "%VICTORY_GAME_DIR%\game_scarlett_master.exe" %*
)
exit /b %errorlevel%
