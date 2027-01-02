@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run setup.cmd once to create the Python environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -B app.py
if errorlevel 1 (
  echo The editor could not start. See the error above or run setup.cmd.
  pause
  exit /b 1 
)
exit /b 0
