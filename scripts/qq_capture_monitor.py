"""监控 QQ 到底有没有在真的采集摄像头帧。

判据（用 QQ 自己进程的数字，不靠猜）：
  - QQ 的 `video_capture.mojom.VideoCaptureService` 进程是采集的执行者；
  - 它**真的在拉流**时 CPU 会持续上涨（1280x720@30 的转换开销很明显）；
  - 它打开 OBS Virtual Camera 时进程里会加载 `obs-virtualcam-module64.dll`；
  - 两者同时成立 = QQ 真的在从这个虚拟摄像头取帧。

用法：
    python scripts\\qq_capture_monitor.py --seconds 60 --interval 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

PS = "powershell"


def ps_json(script: str) -> list:
    out = subprocess.run(
        [PS, "-NoProfile", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    ).stdout
    out = out.strip()
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    # ConvertTo-Json 单个对象时返回 dict，多个时返回 list —— 统一成 list
    if data is None:
        return []
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return data
    return [data]


def video_capture_pids() -> list[int]:
    rows = ps_json(
        "Get-CimInstance Win32_Process -Filter \"Name='QQ.exe'\" | "
        "Where-Object { $_.CommandLine -match 'video_capture' } | "
        "ForEach-Object { $_.ProcessId }"
    )
    return [int(r) for r in rows if str(r).strip().isdigit()]


def has_obs_module(pid: int) -> bool:
    rows = ps_json(
        f"try {{ @((Get-Process -Id {pid} -ErrorAction Stop).Modules | "
        "Where-Object { $_.ModuleName -match 'obs-virtualcam' } | "
        "Select-Object -ExpandProperty ModuleName) | ConvertTo-Json -Compress } catch { '[]' }"
    )
    return any("obs-virtualcam" in str(r) for r in rows)


def call_window_exists() -> bool:
    rows = ps_json(
        "Add-Type -Namespace W -Name L -MemberDefinition "
        "'[DllImport(\"user32.dll\")] public static extern bool EnumWindows(EnumWindowsProc cb, IntPtr l); "
        "public delegate bool EnumWindowsProc(IntPtr h, IntPtr l); "
        "[DllImport(\"user32.dll\")] public static extern int GetWindowText(IntPtr h, System.Text.StringBuilder s, int n);' "
        "-ErrorAction SilentlyContinue; "
        "$r=@(); [W.L]::EnumWindows({param($h,$l) $sb=New-Object System.Text.StringBuilder 512; "
        "[W.L]::GetWindowText($h,$sb,512)|Out-Null; if($sb.ToString() -eq '视频通话'){$script:r+=1}; return $true},[IntPtr]::Zero)|Out-Null; "
        "$r.Count"
    )
    try:
        return int(str(rows[0]).strip()) > 0
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    print("监控 QQ 视频采集（Ctrl+C 停）")
    prev_cpu: dict[int, float] = {}
    prev_t = time.time()
    deadline = time.time() + args.seconds
    while time.time() < deadline:
        pids = video_capture_pids()
        now = time.time()
        dt = max(now - prev_t, 1e-6)
        parts = []
        for pid in pids:
            cpu = ps_json(
                f"try {{ (Get-Process -Id {pid} -ErrorAction Stop).CPU }} catch {{ 0 }}"
            )
            try:
                c = float(str(cpu[0]).strip())
            except Exception:
                c = 0.0
            delta = c - prev_cpu.get(pid, c)
            prev_cpu[pid] = c
            obs = has_obs_module(pid)
            parts.append(
                f"pid={pid} cpuΔ={delta / dt * 100:5.1f}%/s obs模块={'有' if obs else '无'}"
            )
        prev_t = now
        call = call_window_exists()
        verdict = "通话中" if call else "无通话窗口"
        print(f"[{time.strftime('%H:%M:%S')}] {verdict} | " + " | ".join(parts), flush=True)
        time.sleep(args.interval)

    print("\n判读：")
    print("  cpuΔ 持续 >1%/s  且  obs模块=有  → QQ 真的在从虚拟摄像头取帧")
    print("  cpuΔ ≈ 0（即使 obs模块=有）        → 设备开着但没收到帧（黑屏根因）")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
