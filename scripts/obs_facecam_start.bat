@echo off
chcp 936 >nul
setlocal
set ROOT=C:\AI\live-faceswap
set PY=%ROOT%\.venv\Scripts\python.exe

echo ============================================================
echo  live-faceswap  一键启动（OBS 驱动虚拟摄像头版）
echo ============================================================
echo.

REM 1) 先体检，看当前状态
"%PY%" "%ROOT%\scripts\obs_vcam_doctor.py"
echo.

REM 2) 切到 OBS 驱动（论坛里 QQ 能用的那个配置）
"%PY%" "%ROOT%\scripts\obs_vcam_switch.py" on
if errorlevel 1 (
  echo.
  echo [失败] OBS 虚拟摄像头没出画面，先看上面的诊断信息。
  pause
  exit /b 1
)

echo.
echo ============================================================
echo  已就绪：虚拟摄像头 "OBS Virtual Camera" 现在由 OBS 本体驱动，
echo  输出 640x480（和 QQ 的采集分辨率一致）。
echo.
echo  下一步：在 QQ 视频通话里选「OBS Virtual Camera」，发起通话，
echo  看**对方**画面是不是换脸人像。
echo.
echo  回滚：运行 scripts\obs_vcam_switch.py off
echo  体检：运行 scripts\obs_vcam_doctor.py
echo ============================================================
echo.
pause
