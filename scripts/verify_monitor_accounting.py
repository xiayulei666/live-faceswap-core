#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""精确对账：服务端产出 / 服务端发出 / 客户端收到，三个速率必须严丝合缝。

为什么要对账（2026-12-15）：
  浏览器缓冲水位 70 秒里从 390 ms 掉到 155 ms —— 说明**发得比收的慢一点**，
  差一点点，缓冲就会被慢慢抽干，最后还是抖。
  这个脚本在同一时间窗口里量三个数，把差额定位到具体哪一段。

用法：python verify_monitor_accounting.py [--port 13006] [--seconds 20]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request


def get_state(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=13006)
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()

    # ① 空载：只量采集+重采样的产出速率（没有客户端，发不出去）
    s0 = get_state(a.port)
    t0 = time.perf_counter()
    time.sleep(a.seconds)
    s1 = get_state(a.port)
    dt1 = time.perf_counter() - t0
    print(f"① 采集端产出（{dt1:.1f} 秒，无客户端）：")
    print(f"   设备送来 in   = {(s1['samples'] - s0['samples']) / dt1:8.0f} 样本/秒")
    print(f"   重采样后 out  = {(s1['out_samples'] - s0['out_samples']) / dt1:8.0f} 样本/秒")
    print(f"   设备实测 in_rate = {s1.get('in_rate')} Hz（声明 {s1.get('rate')}）")

    # ② 有客户端：同一窗口量"发出"和"收到"
    s0 = get_state(a.port)
    t0 = time.perf_counter()
    got = 0
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/pcm", timeout=30) as resp:
        while time.perf_counter() - t0 < a.seconds:
            b = resp.read(4096)
            if not b:
                break
            got += len(b) // 2
    dt2 = time.perf_counter() - t0
    s1 = get_state(a.port)
    print(f"\n② 传输（{dt2:.1f} 秒，1 个客户端）：")
    print(f"   服务端发出 sent= {(s1['sent_samples'] - s0['sent_samples']) / dt2:8.0f} 样本/秒")
    print(f"   客户端收到        = {got / dt2:8.0f} 样本/秒   （含起播缓冲 {got - (s1['sent_samples'] - s0['sent_samples'])}）")
    print(f"   服务端写节奏 = {s1.get('write_gaps')}")
    print(f"   常驻缓冲深度 = {s1.get('write_gaps', {}).get('depth_ms')} ms")

    # ③ 长窗口对账（排除起播缓冲的影响）：连着跑 60 秒，比"发出"和"收到"
    s0 = get_state(a.port)
    t0 = time.perf_counter()
    got = 0
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/pcm", timeout=90) as resp:
        while time.perf_counter() - t0 < 60.0:
            b = resp.read(4096)
            if not b:
                break
            got += len(b) // 2
    dt3 = time.perf_counter() - t0
    s1 = get_state(a.port)
    sent = s1['sent_samples'] - s0['sent_samples']
    print(f"\n③ 长窗口对账（{dt3:.1f} 秒）：")
    print(f"   服务端发出 = {sent:9d} 样本 = {sent/dt3:8.0f}/秒")
    print(f"   客户端收到 = {got:9d} 样本 = {got/dt3:8.0f}/秒")
    print(f"   差额       = {got - sent:9d} 样本  （应为 0 或正好一个起播缓冲 9600）")
    print(f"   产出速率   = {(s1['out_samples'] - s0['out_samples'])/dt3:8.0f}/秒")


if __name__ == "__main__":
    main()
