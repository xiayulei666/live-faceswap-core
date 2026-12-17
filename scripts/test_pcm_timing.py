#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""试听通路的"到达节奏"测试 —— 客观验证抖动修没修。

连上 /pcm 读 20 秒，记录每一块**到达的时刻**，然后看：
  · 到达间隔的中位数 / p95 / 最大值
  · 总样本数 vs 48000×秒数（速率对不对）
  · 间隔的"抖动"（相邻间隔之差的标准差）

判读：
  · **突发式**（修复前）：采集回调是 Windows 音频引擎一批一批给的，
    间隔会集中在 0ms 和 50ms 两头 → 浏览器缓冲被抽干 → 抖动。
  · **匀速**（修复后）：每 ~21.3 ms 稳定来一块 → 不抖。

用法： python scripts\\test_pcm_timing.py [秒数] [端口]
"""
from __future__ import annotations

import socket
import statistics
import sys
import time


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 13006

    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    req = (f"GET /pcm HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
           "Connection: close\r\n\r\n")
    s.sendall(req.encode())

    data = s.recv(65536)
    head_end = data.find(b"\r\n\r\n")
    if head_end < 0:
        print("没拿到 HTTP 头")
        return 1
    header = data[:head_end].decode("latin-1", "replace")
    body = data[head_end + 4:]
    print("HTTP 头：")
    for line in header.splitlines()[:6]:
        print("   ", line)

    stamps = []
    total = len(body) // 2
    t_start = time.perf_counter()
    stamps.append(t_start)
    while time.perf_counter() - t_start < seconds:
        try:
            chunk = s.recv(65536)
        except socket.timeout:
            break
        if not chunk:
            break
        stamps.append(time.perf_counter())
        total += len(chunk) // 2
    elapsed = time.perf_counter() - t_start
    s.close()

    if len(stamps) < 5:
        print("收到的块太少：%d" % len(stamps))
        return 1
    d = [(stamps[i + 1] - stamps[i]) * 1000.0 for i in range(len(stamps) - 1)]
    d_sorted = sorted(d)
    p95 = d_sorted[int(len(d_sorted) * 0.95)]
    jitter = statistics.pstdev(d) if len(d) > 2 else 0.0
    near_zero = sum(1 for v in d if v < 5.0) / len(d) * 100
    print()
    print("块数 %d   时长 %.1f s   样本 %d   实际速率 %.0f 样本/秒（声明 48000）"
          % (len(stamps), elapsed, total, total / max(elapsed, 1e-9)))
    print("到达间隔：中位 %.1f ms   p95 %.1f ms   最大 %.1f ms   标准差 %.1f ms"
          % (statistics.median(d), p95, max(d), jitter))
    print("间隔 < 5 ms 的占比 %.0f%%（越高越说明是突发式到达）" % near_zero)
    verdict = "匀速（好）" if statistics.median(d) > 15 and near_zero < 20 else "突发式（会抖）"
    print("判读：%s" % verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
