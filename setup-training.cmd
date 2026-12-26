@echo off
setlocal
cd /d "%~dp0"
uv venv --allow-existing --python 3.12 .training
if errorlevel 1 goto fail
uv pip install --python .training\Scripts\python.exe --no-deps --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
if errorlevel 1 goto fail
uv pip install --python .training\Scripts\python.exe "transformers==5.27.1" "accelerate==1.16.0" "peft==0.22.0" "safetensors==0.8.0" filelock typing-extensions sympy networkx jinja2 fsspec "setuptools==81.0.0"
if errorlevel 1 goto fail
uv pip check --python .training\Scripts\python.exe
if errorlevel 1 goto fail
".training\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-2B',allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model'],max_workers=3)"
if errorlevel 1 goto fail
".training\Scripts\python.exe" -B train_worker.py --check
if errorlevel 1 goto fail
echo Ready. Reopen Material Studio to see the training controls.
pause
exit /b 0
:fail
echo Setup stopped. Check the message above. The main editor still works separately.
pause
exit /b 1
