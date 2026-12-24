@echo off
rem Starts GlaucFusion and opens it in the browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The Python environment is missing. See "Install" in README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m glaucfusion.api.app --open
if errorlevel 1 pause
