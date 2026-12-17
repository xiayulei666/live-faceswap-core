@echo off
chcp 936 > nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [webui] venv python not found: %PY%
  pause
  exit /b 2
)
REM clean previous run (frees port 13008 and the camera)
"%PY%" "scripts\stop_webui.py" > nul 2>&1
start "live-faceswap webui" /min "%PY%" "scripts\webui.py"
REM wait a bit for the service (ping instead of timeout: timeout fails when stdin is redirected)
ping -n 4 127.0.0.1 > nul
start "" "http://127.0.0.1:13008/"
echo [webui] console started: http://127.0.0.1:13008/
echo [webui] to stop: run stop_webui.bat
exit /b 0
