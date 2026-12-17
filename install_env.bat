@echo off
chcp 936 >nul
cd /d "%~dp0"

REM ============================================================
REM  live-faceswap one-click environment setup (Windows / NVIDIA)
REM  Usage:   install_env.bat  [proxy]
REM  Example: install_env.bat  http://127.0.0.1:7897
REM
REM  IMPORTANT: torch MUST be the CUDA build.
REM    The default PyPI wheel is torch 2.11.0+cpu (CPU only!) ->
REM    onnxruntime-gpu falls back to CPU EP and the pipeline drops to ~2 FPS.
REM    So torch is installed FIRST from the cu128 index.
REM ============================================================

set PIP_EXTRA=
if not "%~1"=="" set PIP_EXTRA=--proxy %~1

if not exist ".venv\Scripts\python.exe" (
  echo [install] creating venv with python 3.12 ...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo [install] FAILED: cannot create venv. Install Python 3.12 x64 first.
    pause
    exit /b 1
  )
)

echo [install] 1/3  upgrading pip ...
".venv\Scripts\python.exe" -m pip install -U pip %PIP_EXTRA%
if errorlevel 1 goto :fail

echo [install] 2/3  installing torch 2.11.0+cu128 (GPU build, ~2.5 GB, takes a while) ...
REM  --force-reinstall --no-deps : PyPI's torch 2.11.0 is "+cpu"; pip sees the version
REM  as already satisfied and keeps the CPU build -> CUDA EP silently falls back to CPU.
".venv\Scripts\python.exe" -m pip uninstall -y torch
".venv\Scripts\python.exe" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps %PIP_EXTRA%
if errorlevel 1 goto :fail

echo [install] 3/3  installing the rest of the requirements ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt %PIP_EXTRA%
if errorlevel 1 goto :fail

echo.
echo [install] verifying ...
".venv\Scripts\python.exe" scripts\selfcheck.py
echo.
echo [install] done. Start the console with:  start_webui.bat
pause
exit /b 0

:fail
echo [install] FAILED - see the error above.
pause
exit /b 1
