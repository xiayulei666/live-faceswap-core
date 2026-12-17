# -*- coding: utf-8 -*-
"""重启 WebUI 并按「改名后的设备名」把整条链拉起来，然后做端到端验证。

做四件事：
  1. 杀掉旧 WebUI（连带它的推流/回路/管线子进程）
  2. 用新代码启动 WebUI（scripts\webui.py）
  3. 依次起：Voicemeeter → 换脸管线 → 虚拟摄像头（推流）
  4. 端到端验证：
     · 推流有没有用新设备名打开设备
     · 回路（读回设备）有没有帧
     · 回路里的画面是不是真画面（占位帧应为 0%）

用法：
    python scripts\\relaunch_stack.py --source ComfyUI_00017.png
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
BASE = "http://127.0.0.1:13008"
PYTHONW = ROOT / ".venv" / "Scripts" / "pythonw.exe"
LOOPBACK = "http://127.0.0.1:13007/stream"


def api(path, body=None, timeout=180):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def kill_webui():
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*live-faceswap*webui.py*' } | "
         "ForEach-Object { $_.ProcessId }"],
        capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    pids = [int(x) for x in out.split() if x.strip().isdigit()]
    for p in pids:
        subprocess.run(["taskkill", "/PID", str(p), "/T", "/F"], capture_output=True)
    print("  杀掉的 WebUI 进程:", pids or "（没有）")
    return pids


def wait_up(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            api("/api/state", timeout=5)
            return True
        except Exception:
            time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="ComfyUI_00017.png")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-voice", action="store_true", help="不碰变声/Voicemeeter")
    a = ap.parse_args()

    sys.path.insert(0, str(SCRIPTS))
    import vcam_device
    dev = vcam_device.device_name()          # 外部枚举名（腾讯看到的）
    prod = vcam_device.PRODUCER_NAME        # 生产者名（pyvirtualcam 只认这个）
    print("虚拟摄像头 外部枚举名:", dev, " 生产者名:", prod)

    print("\n[1] 停旧 WebUI")
    kill_webui()
    time.sleep(3)

    print("\n[2] 起新 WebUI")
    log = open(ROOT / "logs" / "webui_stdout.log", "ab", buffering=0)
    subprocess.Popen([str(PYTHONW), str(SCRIPTS / "webui.py")], cwd=str(ROOT),
                     stdout=log, stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if not wait_up(60):
        print("❌ WebUI 60 秒内没起来")
        return 2
    print("  WebUI 已就绪")

    if not a.no_voice:
        print("\n[2b] Voicemeeter（变声链的母线）")
        try:
            print("  ", api("/api/voice/voicemeeter/start", {}, timeout=60).get("message", "")[:100])
        except Exception as e:
            print("  (起不来:", e, ")")

    print("\n[3] 起换脸管线")
    r = api("/api/pipeline/start", {"source": a.source, "enhance": False, "trt": False,
                                    "width": a.width, "height": a.height}, timeout=240)
    print("  ok=%s %s" % (r.get("ok"), r.get("message", "")[:140]))

    print("\n[4] 起虚拟摄像头（生产者名=%s，外部枚举名=%s）" % (prod, dev))
    r = api("/api/vcam/start", {"device": prod, "width": a.width, "height": a.height,
                                "fps": 30}, timeout=120)
    print("  ok=%s %s" % (r.get("ok"), r.get("message", "")[:140]))

    time.sleep(8)
    st = api("/api/state", timeout=15)
    print("\n[5] 状态")
    print("  管线: running=%s frames=%s fps=%s" % (
        st["pipeline"]["running"], st["pipeline"]["stats"].get("frames"),
        st["pipeline"]["stats"].get("fps")))
    vs = st["vcam"]["stats"]
    print("  推流: running=%s device=%s frames_sent=%s real=%s held=%s slate=%s fps=%s" % (
        st["vcam"]["running"], vs.get("device"), vs.get("frames_sent"), vs.get("real_frames"),
        vs.get("held_frames"), vs.get("slate_frames"), vs.get("fps")))
    ls = st.get("loopback", {}).get("stats", {})
    print("  回路: running=%s device=%s frames=%s fps=%s" % (
        st.get("loopback", {}).get("running"), ls.get("device"), ls.get("frames"), ls.get("fps")))

    print("\n[6] 端到端：回路抓 4 秒，看是不是真画面（占位帧应为 0）")
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(LOOPBACK)
    n = slate = 0
    samples = []
    t0 = time.time()
    while time.time() - t0 < 4:
        ok, fr = cap.read()
        if not ok:
            continue
        n += 1
        h, w = fr.shape[:2]
        band = fr[max((h - max(h // 12, 8)) // 2, 0):max((h - max(h // 12, 8)) // 2, 0) + max(h // 12, 8), :].astype(np.int16)
        bg = fr[0:max((h - max(h // 12, 8)) // 2, 1), :].astype(np.int16)
        # 占位帧特征 = 亮带**和**底色**都**命中（AND）
        # ⚠ 写成 OR 会把真画面全判成占位（2026-12-16 踩过）
        if np.abs(band - np.array([200, 120, 40])).sum(axis=2).mean() < 30 and \
           np.abs(bg - np.array([90, 40, 20])).sum(axis=2).mean() < 30:
            slate += 1
        elif len(samples) < 1:
            samples.append(fr)
    cap.release()
    print("  读到 %d 帧，占位帧 %d 帧（%.1f%%）" % (n, slate, (slate / n * 100) if n else 0))
    if samples:
        p = ROOT / "outputs" / "_oneshot_20261215" / "renamed_device_frame.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), samples[0])
        print("  画面样本 ->", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
