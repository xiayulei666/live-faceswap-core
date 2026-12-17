#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""试听链路浏览器端测试台（2026-12-15 新增）。

为什么要有它：
  「服务端送得平」不等于「浏览器播得平」。中间还隔着
  fetch → 主线程 → postMessage → AudioWorklet → 声卡。
  Electron 面板那个标签页会被节流（实测队列水位恒为 0、欠载一直涨），
  拿它当尺子是不准的 —— 所以这里用**独立的 Chrome**跑同一套播放代码，
  拿到的数字才是可信的。

做法：
  ① 本脚本起一个本地 HTTP 服务器（端口 13077）：
       GET  /               → 测试页面
       GET  /audio-worklet.js → **WebUI 服务的那一份** worklet 代码（代理过来，
                                保证测的就是产品代码）
       POST /report         → 页面每 2 秒回报一次统计
  ② 起一个无头 Chrome（--autoplay-policy=no-user-gesture-required，
     免得没有用户手势就不出声），打开测试页面。
  ③ 等页面跑满 --seconds，把最后一份报告打出来。

用法：
    python run_monitor_jitter_test.py [--seconds 60] [--port 13006] [--keep]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "monitor_jitter_test.html")
WEBUI = "http://127.0.0.1:13008"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

REPORTS: list[dict] = []
REPORTS_LOCK = threading.Lock()


def fetch_worklet() -> bytes:
    """从 WebUI 取那份 worklet 代码（保证测的是产品代码）。"""
    with urllib.request.urlopen(f"{WEBUI}/audio-worklet.js", timeout=10) as r:
        return r.read()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body = open(PAGE, "rb").read()
            ctype = "text/html; charset=utf-8"
        elif path == "/audio-worklet.js":
            body = fetch_worklet()
            ctype = "text/javascript; charset=utf-8"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            data = {}
        with REPORTS_LOCK:
            REPORTS.append(data)
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self._cors()
        self.end_headers()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--port", type=int, default=13006, help="监听服务端口（被测对象）")
    ap.add_argument("--page-port", type=int, default=13077)
    ap.add_argument("--keep", action="store_true", help="结束后不关 Chrome")
    a = ap.parse_args()

    if not os.path.exists(CHROME):
        print(f"找不到 Chrome：{CHROME}")
        return

    srv = ThreadingHTTPServer(("127.0.0.1", a.page_port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"测试页：http://127.0.0.1:{a.page_port}/   被测监听：http://127.0.0.1:{a.port}/pcm")

    profile = tempfile.mkdtemp(prefix="monjit_")
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--autoplay-policy=no-user-gesture-required",
        "--disable-features=CalculateNativeWinOcclusion",
        f"--user-data-dir={profile}",
        "--window-size=900,700",
        f"http://127.0.0.1:{a.page_port}/?port={a.port}",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    try:
        last = None
        while time.time() - t0 < a.seconds + 30:
            with REPORTS_LOCK:
                if REPORTS:
                    last = REPORTS[-1]
            if last and last.get("t", 0) >= a.seconds:
                break
            time.sleep(1.0)
        if not last:
            print("!! 没收到页面回报（Chrome 可能起不来，或页面被拦）")
            return
        print("\n==== 浏览器端试听体检 ====")
        print(f"  窗口              {last.get('t', 0):.0f} 秒")
        print(f"  浏览器收到        {last.get('received')} 样本 = "
              f"{last.get('rate', 0):.0f} 样本/秒   （应 = 48000）")
        print(f"  worklet 水位      {last.get('lagMs')} ms（{last.get('queued')} 样本）")
        print(f"  欠载(断流)次数    {last.get('underruns')}")
        print(f"  丢弃样本          {last.get('dropped')}")
        print(f"  浏览器采样率      {last.get('ctxRate')}   上下文状态 {last.get('ctxState')}")
        ur = last.get("underruns", 0)
        print("\n结论：" + ("通过 —— 窗口内没有断流" if ur == 0
                          else f"未通过 —— 仍有 {ur} 次欠载"))
        hist = last.get("hist") or []
        if hist:
            print("\n时间序列（t / 欠载累计 / 水位ms / 收到速率）：")
            prev_u = None
            for h in hist:
                mark = ""
                if prev_u is not None and h["u"] != prev_u:
                    mark = f"  ← 欠载 +{h['u'] - prev_u}（水位 {h['lag']}ms）"
                prev_u = h["u"]
                if mark or h["t"] % 5 < 0.25:
                    print(f"  t={h['t']:6.2f}s  欠载={h['u']:5d}  水位={h['lag']:5d}ms  "
                          f"收到={h['r']}/秒  丢弃={h.get('dropped', 0)}{mark}")
            lags = [h["lag"] for h in hist]
            print(f"  水位范围 {min(lags)} ~ {max(lags)} ms")
            rates = [h["r"] for h in hist if h["t"] > 3]
            if rates:
                print(f"  收到速率范围 {min(rates)} ~ {max(rates)} 样本/秒")
    finally:
        if not a.keep:
            try:
                proc.terminate()
                proc.wait(timeout=8)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            shutil.rmtree(profile, ignore_errors=True)
        srv.shutdown()


if __name__ == "__main__":
    main()
