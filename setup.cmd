@echo off
setlocal
cd /d "%~dp0"
uv venv --allow-existing --python 3.12 .venv
if errorlevel 1 goto fail
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 goto fail
echo Ready. Open start.cmd. See README.md for Blender, CHORD and Ollama setup.
pause
exit /b 0
:fail
echo Check that uv is installed. Read the error above before trying again.
pause
exit /b 1
