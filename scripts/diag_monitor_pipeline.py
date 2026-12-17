#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断：监听链路的三个速率对不对得上。

  ① 设备送来（in）    —— 麦克风实际送来的样本/秒
  ② 重采样后（out）  —— 服务端校正后的样本/秒（应该正好 48000）
  ③ 发出（sent）     —— 服务端**真的写到网络**的样本/秒（每个客户端各算一份）
  ④ 客户端收到       —— 浏览器/客户端实际收到的样本/秒

2026-12-15 实测到的怪事：浏览器只收到 **26 k/s**（应该 48 k）→ 少了近一半。
   这个脚本把四个数并排打出来，看是"服务端没发够"还是"浏览器没收到"。

用法：python diag_monitor_pipeline.py [--seconds 12]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request

PORT = 13016


def get_state(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=12.0)
    a = ap.parse_args()

    py = r"C:\AI\ai-avatar-live\.venv-rvc\Scripts\python.exe"
    log = r"C:\AI\live-faceswap\logs\diag_mon_pipe.log"
    proc = subprocess.Popen(
        [py, "-u", r"C:\AI\live-faceswap\scripts\voice_monitor.py",
         "--device", "麦克风 (Web Camera)", "--port", str(PORT)],
        stdout=open(log, "wb"), stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                get_state(PORT)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.4)
        time.sleep(3.0)     # 让速率估计收敛
        s0 = get_state(PORT)
        t0 = time.perf_counter()
        got = 0
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/pcm", timeout=30) as resp:
            while time.perf_counter() - t0 < a.seconds:
                b = resp.read(4096)
                if not b:
                    break
                got += len(b) // 2
        dt = time.perf_counter() - t0
        s1 = get_state(PORT)
        print(f"（{dt:.1f} 秒窗口，客户端 = 1 个）")
        print(f"  ① 设备送来      in  = {(s1['samples'] - s0['samples']) / dt:9.0f} 样本/秒")
        print(f"  ② 重采样后      out = {(s1['out_samples'] - s0['out_samples']) / dt:9.0f} 样本/秒")
        print(f"  ③ 服务端发出    sent= {(s1['sent_samples'] - s0['sent_samples']) / dt:9.0f} 样本/秒")
        print(f"  ④ 客户端收到         = {got / dt:9.0f} 样本/秒   <-- 应该等于 ②")
        print(f"  设备实测速率 in_rate = {s1.get('in_rate')} Hz（声明 {s1.get('rate')} Hz）")
    finally:
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
