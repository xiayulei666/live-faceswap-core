#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量「浏览器播放器真正看到的节奏」：模拟 AudioWorklet 的消费方式。

做法：连上 /pcm，按 48 kHz 匀速消费（每 2.67 ms 消费 128 样本），
记录每一刻的缓冲水位（还剩多少样本没播），最后给：
  - 水位：min / max / 中位 / 标准差（ms）
  - 欠载次数（缓冲被抽干 → 那一段就是"咔哒/抖动"）
  - 内容时间轴 vs 墙钟的偏差

用法：python measure_buffer_level.py [秒数] [端口]
"""
from __future__ import annotations

import socket
import statistics
import sys
import time

RATE = 48000
QUANTUM = 128            # AudioWorklet 每次 process() 的样本数
QUANTUM_SEC = QUANTUM / RATE


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 13006

    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(b"GET /pcm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")

    buf = b""
    while b"\r\n\r\n" not in buf:
        d = s.recv(4096)
        if not d:
            raise SystemExit("连接被关")
        buf += d
    head, buf = buf.split(b"\r\n\r\n", 1)

    queued = 0            # 手里还没播的样本数
    played = 0            # 已播样本数
    next_tick = time.perf_counter()
    levels: list[int] = []
    underruns = 0
    underrun_at: list[float] = []
    late = 0
    t_start = time.perf_counter()
    t_end = t_start + seconds
    chunks = 0
    chunk_sizes: list[int] = []
    inter_arrival: list[float] = []
    last_arrival = None

    while time.perf_counter() < t_end:
        # 到点就消费 128 样本（模拟音频线程）
        now = time.perf_counter()
        while next_tick <= now:
            if queued >= QUANTUM:
                queued -= QUANTUM
                played += QUANTUM
            else:
                queued = 0
                underruns += 1
                if len(underrun_at) < 12:
                    underrun_at.append(round((time.perf_counter() - t_start) * 1000))
            levels.append(queued)
            next_tick += QUANTUM_SEC
        # 收数据（尽量多拿）
        s.settimeout(0.05)
        try:
            d = s.recv(65536)
        except socket.timeout:
            continue
        except OSError:
            break
        if not d:
            break
        t_arr = time.perf_counter()
        if last_arrival is not None:
            inter_arrival.append((t_arr - last_arrival) * 1000)
        last_arrival = t_arr
        n = len(d) // 2
        chunks += 1
        chunk_sizes.append(n)
        queued += n

    s.close()

    if not levels:
        raise SystemExit("没测到数据")
    ms = [v / RATE * 1000 for v in levels]
    print(f"时长 {seconds:.1f}s  收到 {chunks} 块 / {sum(chunk_sizes)} 样本")
    print(f"实际速率 {sum(chunk_sizes)/seconds:.0f} 样本/秒（声明 {RATE}）")
    print(f"缓冲水位 ms：min {min(ms):.0f}  p50 {statistics.median(ms):.0f}  "
          f"max {max(ms):.0f}  标准差 {statistics.pstdev(ms):.1f}")
    print(f"欠载（缓冲被抽干）次数：{underruns}"
          f"   每次欠载 = 一段咔哒/抖动")
    if underrun_at:
        print(f"欠载发生时刻 ms：{underrun_at}")
    if inter_arrival:
        ia = sorted(inter_arrival)
        print(f"到达间隔 ms：中位 {ia[len(ia)//2]:.1f}  p95 {ia[int(len(ia)*0.95)]:.1f}  "
              f"最大 {ia[-1]:.1f}  <5ms 占 "
              f"{sum(1 for x in ia if x < 5)*100//max(1,len(ia))}%")
    # 水位掉了多少（= 抖动的幅度）
    drops = sum(1 for i in range(1, len(ms)) if ms[i-1] - ms[i] > 30)
    print(f"水位瞬间掉超过 30ms 的次数：{drops}")
    print("判读：" + ("平滑（缓冲没被抽干）" if underruns == 0
                       else f"会抖（{underruns} 次断流）"))


if __name__ == "__main__":
    main()
