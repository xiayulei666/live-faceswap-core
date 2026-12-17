# -*- coding: utf-8 -*-
"""组合监控：换脸管线的帧数 + QQ 各进程 CPU —— 用来判定腾讯到底在用哪条摄像头。

判读（2026-12-16 实测）：
    腾讯 QQ 的采集是自研 AVSDK，会**独占**打开真实摄像头「Web Camera」。
    · 如果腾讯用的是**虚拟摄像头** → 真实摄像头空闲 → **管线 frames 继续增长**
    · 如果腾讯用的是**真实摄像头** → 管线读不到帧 → **frames 停住 / 掉到 0**
    所以「管线帧数」就是一个**不用问对方就能定性**的客观信号。

用法：
    python scripts\\vcam_conflict_monitor.py --seconds 600
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "outputs" / "live_stats.json"
PS = "powershell"


def sh(cmd):
    return subprocess.run([PS, "-NoProfile", "-Command", cmd],
                          capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def qq_procs():
    out = sh("Get-CimInstance Win32_Process -Filter \"Name='QQ.exe'\" | "
             "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    try:
        data = json.loads(out)
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    rows = []
    for d in data:
        cl = (d.get("CommandLine") or "")
        if "video_capture" in cl:
            kind = "capture"
        elif "ppapi" in cl:
            kind = "ppapi(AVSDK)"
        elif "gpu-process" in cl:
            kind = "gpu"
        else:
            continue
        pid = int(d.get("ProcessId"))
        try:
            cpu = float(sh("(Get-Process -Id %d -ErrorAction SilentlyContinue).CPU" % pid).strip())
        except Exception:
            cpu = 0.0
        rows.append((pid, kind, cpu))
    return rows


def pipe_stats():
    try:
        return json.loads(STATS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()

    print("=== 换脸/QQ 争抢摄像头 组合监控（每 %.0fs）===" % a.interval)
    print("  判读：管线 frames 继续增长 → 腾讯用的是虚拟设备 ✅｜停住 → 腾讯在抢真实摄像头 ❌")
    prev = {}
    prev_frames = None
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        st = pipe_stats()
        frames = st.get("frames")
        cam_lost = st.get("camera_lost")
        fps = st.get("fps")
        parts = []
        for pid, kind, cpu in qq_procs():
            d = cpu - prev.get(pid, cpu)
            prev[pid] = cpu
            if abs(d) > 0.005:
                parts.append("%s(%d) +%.2fs" % (kind, pid, d))
        grow = ""
        if frames is not None and prev_frames is not None:
            grow = " (%+d 帧)" % (int(frames) - int(prev_frames))
        if frames is not None:
            prev_frames = frames
        print("[%s] 管线 frames=%s%s fps=%s camera_lost=%s | QQ: %s"
              % (time.strftime("%H:%M:%S"), frames, grow, fps, cam_lost,
                 "; ".join(parts) or "无活动"), flush=True)
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
