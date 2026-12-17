#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量测：麦克风在各种采样率下**实际**送来多少样本/秒。

背景（2026-12-15）：
  监听抖动查下来的两个真因：
  ① 浏览器 AudioContext 跑在 **96 kHz**（输出设备是 SPDIF@96k），
     而音频流是 48 kHz → 播放端消耗速度是送来的两倍 → 缓冲被抽干
     → 页面上的「断流 N 次」就是它。
  ② 声明 48 kHz 时，设备实际送来 **48,333 样本/秒**（+0.7%）——
     采集比声明快 → 发送队列慢慢涨满 → 开始丢块 → 周期性空洞。

  这次要回答：**哪个采样率是设备真正原生的**（不靠驱动重采样，
  就没有速率漂移、没有空洞）。

用法：python diag_mic_rate.py [秒数]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import sounddevice as sd

DEV = "麦克风 (Web Camera)"


def measure(idx: int, rate: int, seconds: float = 8.0, hostapi: str | None = None):
    """开设备、统计实际样本数/秒。"""
    counts = {"n": 0, "blocks": 0}
    t0 = time.perf_counter()
    times: list[float] = []

    def cb(indata, frames, time_info, status):  # noqa: ANN001
        counts["n"] += indata.shape[0]
        counts["blocks"] += 1
        times.append(time.perf_counter())

    try:
        kw = {}
        if hostapi:
            kw["extra_settings"] = sd.WasapiSettings(exclusive=hostapi == "exclusive")
        st = sd.InputStream(device=idx, samplerate=rate, channels=1,
                            dtype="float32", blocksize=1024, callback=cb, **kw)
        st.start()
        time.sleep(seconds)
        st.stop()
        st.close()
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    dt = time.perf_counter() - t0
    got = counts["n"] / dt
    # 回调间隔分布（突发式交付的话会长尾）
    gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    gaps.sort()
    med = gaps[len(gaps) // 2] * 1000 if gaps else 0
    p95 = gaps[int(len(gaps) * 0.95)] * 1000 if gaps else 0
    return {"rate": rate, "got": got, "dev": (got - rate) / rate * 100,
            "blocks": counts["blocks"], "gap_med_ms": med, "gap_p95_ms": p95}, ""


def main() -> None:
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    devs = sd.query_devices()
    apis = sd.query_hostapis()
    print(f"{'hostapi':<22}{'设备':<24}{'声明':>8}{'实测':>10}{'偏差':>9}"
          f"{'回调间隔中位':>13}{'p95':>9}")
    for idx, d in enumerate(devs):
        if DEV.lower() not in d["name"].lower() or d["max_input_channels"] <= 0:
            continue
        api_name = apis[d["hostapi"]]["name"]
        for rate in (44100, 48000):
            try:
                with sd.InputStream(device=idx, samplerate=rate, channels=1,
                                    dtype="float32", blocksize=1024) as st:
                    st.start()
                    time.sleep(0.3)
                    st.stop()
            except Exception as e:  # noqa: BLE001
                print(f"{api_name:<22}{d['name'][:22]:<24}{rate:>8}  开不了：{e}")
                continue
            r, err = measure(idx, rate, secs)
            if r is None:
                print(f"{api_name:<22}{d['name'][:22]:<24}{rate:>8}  失败：{err}")
                continue
            print(f"{api_name:<22}{d['name'][:22]:<24}{rate:>8}"
                  f"{r['got']:>10.0f}{r['dev']:>8.2f}%"
                  f"{r['gap_med_ms']:>12.1f}ms{r['gap_p95_ms']:>8.1f}ms")


if __name__ == "__main__":
    main()
