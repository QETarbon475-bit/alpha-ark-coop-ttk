@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "..\runtime\python.exe" (
  echo [X] ..\runtime\python.exe not found.
  echo     Put this whole folder next to ArkHarness.exe, then run this file again.
  pause
  exit /b 1
)
"..\runtime\python.exe" -B -X utf8 install.py --remove
pause
