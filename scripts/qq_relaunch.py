# -*- coding: utf-8 -*-
"""一键重启 QQ 并自动体检「QQ 到底有没有在采集摄像头」。

为什么需要它（2026-12-16 实测）：
    QQ 的 video_capture 采集服务是 Chromium 的子进程，QQ 主进程从 01:48 起一直没重启，
    采集会话是在「设备坏着」的时候建立的 → 之后再切设备、重建采集子进程都无效
    （实测：采集进程 CPU 常年 0.0~0.5%，即根本没拉帧）。
    唯一还没试过、且能真正重建采集栈的动作 = **重启 QQ 主进程**。

流程：
    1. 记录重启前各 QQ 进程的 pid
    2. 完全退出 QQ（taskkill /IM QQ.exe /F）
    3. 等待端口/进程清空
    4. 重新启动 QQ.exe
    5. 等 QQ 起来 → 找到新的 video_capture 采集进程
    6. 连续采样它的 CPU：如果明显上升 = QQ 真的在采集；一直 0 = 还是没在采集

用法：
    python qq_relaunch.py              # 重启 + 体检
    python qq_relaunch.py --no-restart # 只体检，不重启
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

QQ_EXE = r"C:\Program Files\Tencent\QQNT\QQ.exe"
PS = "powershell"


def sh(cmd):
    return subprocess.run([PS, "-NoProfile", "-Command", cmd],
                          capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def capture_pids():
    out = sh("Get-CimInstance Win32_Process -Filter \"Name='QQ.exe'\" | "
             "Where-Object { $_.CommandLine -match 'video_capture' } | "
             "ForEach-Object { $_.ProcessId }")
    return [int(x) for x in out.split() if x.strip().isdigit()]


def qq_pids():
    out = sh("Get-CimInstance Win32_Process -Filter \"Name='QQ.exe'\" | ForEach-Object { $_.ProcessId }")
    return [int(x) for x in out.split() if x.strip().isdigit()]


def cpu_sec(pid):
    out = sh("(Get-Process -Id %d -ErrorAction SilentlyContinue).CPU" % pid)
    try:
        return float(out.strip())
    except Exception:
        return None


def has_obs(pid):
    out = sh("try { @((Get-Process -Id %d -ErrorAction Stop).Modules | "
             "Where-Object { $_.ModuleName -match 'obs-virtualcam' } | "
             "Select-Object -ExpandProperty ModuleName) | ConvertTo-Json -Compress } catch { '[]' }" % pid)
    return "obs-virtualcam" in out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--wait", type=int, default=45, help="重启后等待采集进程出现的秒数")
    ap.add_argument("--sample", type=int, default=40, help="采样观察秒数")
    a = ap.parse_args()

    print("=== 重启前 ===")
    print("  QQ 进程:", qq_pids())
    print("  采集进程:", capture_pids())

    if not a.no_restart:
        print("\n=== 完全退出 QQ ===")
        subprocess.run(["taskkill", "/IM", "QQ.exe", "/F"], capture_output=True, text=True)
        time.sleep(5)
        for _ in range(20):
            if not qq_pids():
                break
            time.sleep(1)
        print("  剩余 QQ 进程:", qq_pids() or "（已全部退出）")

        print("\n=== 重新启动 QQ ===")
        subprocess.Popen([QQ_EXE], cwd=os.path.dirname(QQ_EXE))
        t0 = time.time()
        pids = []
        while time.time() - t0 < a.wait:
            time.sleep(2)
            pids = capture_pids()
            if pids:
                print("  新的采集进程出现: %s（用时 %.0fs）" % (pids, time.time() - t0))
                break
        if not pids:
            print("  ⚠️ %ds 内没看到采集进程" % a.wait)
            return 2

    print("\n=== 采样 %d 秒，看 QQ 采集进程有没有真的在拉帧 ===" % a.sample)
    pids = capture_pids()
    if not pids:
        print("  没有采集进程")
        return 2
    prev = {}
    for pid in pids:
        prev[pid] = cpu_sec(pid)
        print("  pid=%d  obs模块=%s  CPU基线=%s" % (pid, "有" if has_obs(pid) else "无", prev[pid]))

    t0 = time.time()
    last = prev
    while time.time() - t0 < a.sample:
        time.sleep(5)
        cur = {}
        for pid in capture_pids():
            c = cpu_sec(pid)
            if c is None:
                continue
            cur[pid] = c
            base = prev.get(pid, c)
            d = c - base
            print("  [%5.0fs] pid=%-6d CPU累计 %.2fs  本轮 +%.2fs  -> %s"
                  % (time.time() - t0, pid, c, d,
                     "【在采集】" if d / 5 > 0.05 else "（没在采集）"))
        prev = cur
    return 0


if __name__ == "__main__":
    sys.exit(main())
