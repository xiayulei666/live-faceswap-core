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
"%PY%" "scripts\stop_webui.py"
echo [webui] stopped (pipeline + vcam pusher + camera released)
ping -n 2 127.0.0.1 > nul
exit /b 0
