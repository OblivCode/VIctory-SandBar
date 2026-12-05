@echo off
rem The launcher. Double click: starts your own copy of the title through scripts\play-nvidia.ps1 and
rem victory.exe play (apps\victory\src\play.rs holds every default switch; F1 in the game changes them, saved in
rem sandbar-settings.txt). The first start asks for game_scarlett_master.exe in a window, then remembers it.
rem A start screen picks the console and resolution, and Preload shaders (its progress in a window) or Play.
rem ASCII only.
rem   Play-VIctory.cmd                        Series X with 12 GB of card memory or more, else Series S
rem   Play-VIctory.cmd -Console series-s      Series S, saved (series-x: Series X; auto: by card memory again)
rem   Play-VIctory.cmd -RT on                 ray tracing on, saved (off, on, hardware, software)
rem   Play-VIctory.cmd -Preload               every shader made first; any of scripts\play-nvidia.ps1's options
rem Series X needs 12 GB of card memory or more: its profile renders 2560x1440 with the title's full-size render
rem targets and textures, more than a smaller card has to spare; Series S renders 1280x720 inside and fits.
setlocal EnableExtensions DisableDelayedExpansion
set "PS1=%~dp0scripts\play-nvidia.ps1"
if not exist "%PS1%" (
  echo Not found: %PS1% 1>&2
  pause
  exit /b 2
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %*
set "code=%errorlevel%"
if not "%code%"=="0" pause
exit /b %code%
