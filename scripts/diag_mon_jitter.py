#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断：监听流"送到客户端"的节奏到底平不平（抖动的直接证据）。

为什么要单独测：
  · 服务端的四个速率（设备送来 / 重采样后 / 发出 / 客户端收到）对得上，
    **不代表**听起来不抖 —— 抖动的本质是"送达节奏"忽快忽慢，
    浏览器缓冲被抽干 → 欠载(underrun) → 咔哒/断音。
  · 这个脚本模拟浏览器连上来，按小块读，记录每次到达的时刻和大小，
    然后给出到达间隔的分布。

判读标准：
  · 理想：间隔集中在 21 ms 附近（1024 样本 @48k），最大间隔 ≲ 40 ms
  · 危险：出现 50~60 ms 的空洞（Windows 采集端的突发式交付），
    而服务端又"有多少发多少" → 浏览器水位被抽干 → 欠载 → 抖动

用法：python diag_mon_jitter.py [--port 13006] [--seconds 15]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request


def get_state(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=13006)
    ap.add_argument("--seconds", type=float, default=15.0)
    a = ap.parse_args()

    t0 = time.perf_counter()
    times: list[float] = []
    sizes: list[int] = []
    total = 0
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/pcm", timeout=30) as resp:
        while time.perf_counter() - t0 < a.seconds:
            b = resp.read(2048)          # 1024 样本 = 21.3 ms
            if not b:
                break
            times.append(time.perf_counter() - t0)
            sizes.append(len(b) // 2)
            total += len(b) // 2
        # 连接还在的时候就把服务端状态读出来（断开后 clients 会变成 0）
        try:
            st = get_state(a.port)
            print(f"服务端状态：in_rate={st.get('in_rate')}  clients={st.get('clients')}")
            print(f"  服务端写节奏 write_gaps = {st.get('write_gaps')}")
            print(f"  抖动缓冲：max_gap={st.get('max_gap_ms')}ms  "
                  f"backlog={st.get('backlog_ms')}ms  burst={st.get('burst_ms')}ms")
        except Exception as e:  # noqa: BLE001
            print("服务端状态读不到：", e)
    dt = times[-1] - times[0] if len(times) > 1 else 1e-9
    iv = [times[i] - times[i - 1] for i in range(1, len(times))]
    iv_ms = sorted(x * 1000 for x in iv)

    def pct(p: float) -> float:
        if not iv_ms:
            return 0.0
        k = min(len(iv_ms) - 1, max(0, int(round(p / 100 * (len(iv_ms) - 1)))))
        return iv_ms[k]

    print(f"端口 {a.port}，窗口 {dt:.1f} 秒，收到 {total} 样本 = {total/dt:.0f} 样本/秒")
    print(f"到达次数 {len(times)}  平均每次 {total/max(1,len(times)):.0f} 样本")
    print("到达间隔（毫秒）：")
    print(f"  p10={pct(10):6.1f}  p50={pct(50):6.1f}  p90={pct(90):6.1f} "
          f" p95={pct(95):6.1f}  p99={pct(99):6.1f}  max={max(iv_ms) if iv_ms else 0:6.1f}")
    print(f"  均值={statistics.mean(iv_ms) if iv_ms else 0:6.2f}  "
          f"标准差={statistics.pstdev(iv_ms) if len(iv_ms) > 1 else 0:6.2f}")
    big = [x for x in iv_ms if x > 40]
    print(f"  >40 ms 的间隔：{len(big)} 次（共 {sum(big)/1000:.2f} 秒）"
          f"  ← 这些就是浏览器缓冲被抽干的时刻")
    if big:
        print(f"  最大几个：{[round(x,1) for x in sorted(big, reverse=True)[:8]]}")
    # 空洞发生的位置（前 3 秒内的是"连接建立/起播"，不算抖动）
    top = sorted(((iv_ms[i], times[i + 1]) for i in range(len(iv_ms))), reverse=True)[:8]
    print("  空洞位置（间隔ms @ 发生时刻s）：",
          ", ".join(f"{d:.0f}ms@{t:.1f}s" for d, t in top))
    tail = [d for d, t in zip(iv_ms, times[1:]) if t > 3.0]
    print(f"  去掉前 3 秒后：间隔数 {len(tail)}，>40 ms 的 "
          f"{len([d for d in tail if d > 40])} 次，"
          f"最大 {max(tail) if tail else 0:.1f} ms")


if __name__ == "__main__":
    main()
