# -*- coding: utf-8 -*-
"""一键开「全屏纯画面」窗口 —— QQ 屏幕共享的保底方案。

为什么需要（2026-12-16 实测）：
    腾讯 QQ 的视频采集是**自研 AVSDK**，它会**独占**打开真实摄像头「Web Camera」，
    而我们的换脸管线也要读同一条 → 互抢 → 两边都读不到帧 →
      · 对方黑屏
      · 换脸「启动不起来」（管线读不到摄像头）
    这条死锁在摄像头这条链路上解不开（腾讯就是不肯用虚拟摄像头）。
    → 退路：**不用摄像头**，改用 QQ 的「屏幕共享」把画面发过去。

怎么做：
    开一个 Chrome 全屏（kiosk）窗口，里面只有一个 <img> 指向管线的 MJPEG 出口
    （13005/stream）。<img> 指向 multipart MJPEG 会持续刷新 → 就是实时画面。
    然后在 QQ 通话里选「屏幕共享 → 选这个 Chrome 窗口」→ 对方就看到画面。

注意：
    · 对方会知道这是屏幕共享（QQ 会有提示），不是摄像头画面 —— 这是退路的代价
    · 画面分辨率受限于共享分辨率，但 1280x720 没问题
    · 画面帧率 = 管线帧率（本机实测 ~10fps，因为换脸本身是 105ms/帧）

用法：
    python scripts\\vcam_screen_share.py            # 开窗口
    python scripts\\vcam_screen_share.py --pipe 13005 --port 13008
    python scripts\\vcam_screen_share.py --url "http://127.0.0.1:13005/stream"
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ROOT = Path(__file__).resolve().parent.parent


def wait_http(url, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                return r.status == 200
        except Exception:
            time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipe-port", type=int, default=13005, help="管线的 MJPEG 端口")
    ap.add_argument("--webui-port", type=int, default=13008)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--url", default="", help="直接指定画面流 URL（默认用 WebUI 的 popup 页）")
    ap.add_argument("--no-kiosk", action="store_true")
    a = ap.parse_args()

    pipe = "http://127.0.0.1:%d/stream" % a.pipe_port
    if not wait_http(pipe, 8):
        print("⚠️ 画面源 %s 连不上 —— 先把换脸管线起起来（WebUI 或 relaunch_stack.py）" % pipe)
        return 1

    if a.url:
        page = a.url
    else:
        page = "http://127.0.0.1:%d/popup?src=pipe" % a.webui_port

    profile = os.path.join(os.environ.get("TEMP", r"C:\Windows\Temp"),
                           "vcam_share_%d" % int(time.time()))
    args = [CHROME, f"--user-data-dir={profile}", "--no-first-run",
            "--no-default-browser-check", "--autoplay-policy=no-user-gesture-required",
            "--window-position=0,0"]
    if not a.no_kiosk:
        args.append("--kiosk")
    args += [f"--window-size={a.width},{a.height}", page]

    print("开全屏画面窗口：", page)
    print("  → 在 QQ 通话里选「屏幕共享」，选中这个 Chrome 窗口")
    subprocess.Popen(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
