@echo off
rem SkyrimZonos - launcher (odpalic silnik :1919 + wrapper :7864)
rem E4.U3: to okno zostaje otwarte; zamkniecie okna (X) lub Ctrl+C = STOP
rem calego TTS (wrapper AND silnik - silnik gwarantuje Windows Job Object).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Start.ps1"
if errorlevel 1 (
  echo.
  echo START NIEUDANY - patrz logi w katalogu logs\
  echo.
  echo Jesli brak wolnego VRAM: zamknij aplikacje GPU lub uzyc
  echo   set SZ_SPEED__MIN_FREE_VRAM_GB=1.5 ^&^& start.bat
)
