@echo off
chcp 936 > nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [live-faceswap] venv python not found: %PY%
  pause
  exit /b 2
)
echo [live-faceswap] starting live faceswap + MJPEG outlet on port 13005 ...
echo [live-faceswap] OBS browser source url: http://127.0.0.1:13005/stream
"%PY%" "scripts\faceswap.py" --source assets\source_face_front.jpg --input camera:0 --mode both --seconds 0 --width 1280 --height 720 --backend msmf --display 1280x720 --enhance --mjpeg-port 13005 --out outputs\live_mjpeg.mp4 %*
set "RC=%ERRORLEVEL%"
echo [live-faceswap] exited with code %RC%
pause
exit /b %RC%
