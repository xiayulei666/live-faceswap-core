@echo off
chcp 936 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [stop] ?????.venv\Scripts\python.exe
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0scripts\stop_webui.py"
echo [stop] stopped (pipeline + vcam pusher + device loopback + camera released)
pause
exit /b 0