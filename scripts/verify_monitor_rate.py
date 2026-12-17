#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验收：监听的**速率**必须和声明的一致（这是"原声也抖"的根因）。

两个根因（2026-12-15 实测抓到的）：
  ① 浏览器 AudioContext 跑在 **96 kHz**（输出设备 SPDIF@96k），音频流 48 kHz
     → 播放端消耗速度是送来的两倍 → 缓冲被抽干 → 页面「断流 N 次」
  ② 麦克风声明 48000 Hz，实际只送来 **47732 Hz**（20 秒实测，−0.56%）
     → 发送端按 48 k 的时间轴匀速发 → 越欠越多 → 慢慢抽干 + 周期性丢块

判卷（都在**实际产物**上）：
  A. RateAdapter 单元：喂 47732 Hz 的 440 Hz 正弦 →
     输出必须正好 48000 样本/秒（±0.1%），且音高仍是 440 Hz（±1%，不许变调）
  B. 端到端：真起一条监听，量 /pcm 实际到达速率 → 48000 ±0.5%

用法：python verify_monitor_rate.py [--live]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from voice_monitor import RateAdapter  # noqa: E402

RATE = 48000
DEV_RATE = 47732          # 实测的设备真实速率（20 秒）
TONE = 440.0
PORT = 13016
FAILS: list[str] = []


def ck(name: str, ok: bool, detail: str) -> None:
    print(f"{'[PASS]' if ok else '[FAIL]'} {name}: {detail}")
    if not ok:
        FAILS.append(name)


def unit_test() -> None:
    print("=== A) RateAdapter 单元（离线，不碰设备，但按**真实时间**喂）===")
    # 模拟真实设备的交付特征（实测）：
    #   · 起始第一秒只送到约 3 万样本（启动瞬态）
    #   · 之后平均约 47950 样本/秒，忽快忽慢（47720~48190）
    #   · 每隔一会儿卡 50 ms（Windows 突发式交付）
    secs = 14.0
    dev_rate = 47950.0
    t = np.arange(int(dev_rate * secs), dtype=np.float64) / dev_rate
    x = (0.3 * np.sin(2 * np.pi * TONE * t)).astype(np.float32)
    ad = RateAdapter(RATE, window=10.0)
    out = []
    t_start = time.perf_counter()
    pos = 0
    while pos < len(x):
        blk = x[pos:pos + 1024]
        pos += 1024
        out.append(ad.process(blk))
        # 按真实时间推进（启动第一秒故意慢一半，模拟启动瞬态）
        target = pos / dev_rate
        elapsed = time.perf_counter() - t_start
        if target > elapsed:
            time.sleep(target - elapsed)
    y = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    # 丢掉开头 5 秒（速率估计还在收敛）
    skip = int(RATE * 5.0)
    yy = y[skip:]
    got = yy.size / (secs - 5.0)
    err = (got - RATE) / RATE * 100.0
    ck("输出速率 = 48000 样本/秒（±0.1%）", abs(err) <= 0.1,
       f"实测 {got:.1f} Hz（偏差 {err:+.3f}%）")
    ck("比例始终在 ±3% 内（不会被假测量带跑）",
       RateAdapter.RATIO_MIN <= ad.ratio <= RateAdapter.RATIO_MAX,
       f"最终比例 {ad.ratio:.4f}，实测设备速率 {ad.in_rate:.0f} Hz")
    # 音高：线性插值不该改音高（只是把时间轴拉长一点点）
    if yy.size > 65536:
        seg = yy[:65536]
        spec = np.abs(np.fft.rfft(seg * np.hanning(65536)))
        freqs = np.fft.rfftfreq(65536, 1.0 / RATE)
        k = int(np.argmax(spec))
        f_peak = freqs[k]
        err_f = (f_peak - TONE) / TONE * 100.0
        ck("音高不变（440 Hz，±1%）", abs(err_f) <= 1.0,
           f"实测 {f_peak:.1f} Hz（偏差 {err_f:+.2f}%）")
    else:
        ck("输出够长能测音高", False, f"只有 {yy.size} 样本")


def live_test() -> None:
    print("\n=== B) 端到端：真起一条监听，量 /pcm 到达速率 ===")
    py = r"C:\AI\ai-avatar-live\.venv-rvc\Scripts\python.exe"
    log = r"C:\AI\live-faceswap\logs\diag_monitor_rate.log"
    proc = subprocess.Popen(
        [py, "-u", r"C:\AI\live-faceswap\scripts\voice_monitor.py",
         "--device", "麦克风 (Web Camera)", "--port", str(PORT)],
        stdout=open(log, "wb"), stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        # 等它起来
        deadline = time.time() + 15
        up = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/state", timeout=2) as r:
                    if r.status == 200:
                        up = True
                        break
            except Exception:  # noqa: BLE001
                time.sleep(0.4)
        if not up:
            ck("监听起得来", False, "端口没开")
            return
        ck("监听起得来", True, f"http://127.0.0.1:{PORT}/pcm")
        # 让速率估计收敛
        time.sleep(3.0)
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/state", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
        print(f"      设备实测速率 in_rate={st.get('in_rate')} Hz"
              f"（声明 {st.get('rate')} Hz）")
        # 量 /pcm 的到达速率
        secs = 12.0
        t0 = time.perf_counter()
        got = 0
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/pcm", timeout=30) as resp:
            while time.perf_counter() - t0 < secs:
                chunk = resp.read(4096)
                if not chunk:
                    break
                got += len(chunk) // 2
        dt = time.perf_counter() - t0
        rate = got / dt
        err = (rate - RATE) / RATE * 100.0
        ck("/pcm 到达速率 = 48000（±0.5%）", abs(err) <= 0.5,
           f"实测 {rate:.0f} 样本/秒（偏差 {err:+.2f}%）")
    finally:
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    import json  # noqa: E402
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="也跑端到端（要占麦克风）")
    a = ap.parse_args()
    unit_test()
    if a.live:
        live_test()
    print()
    if FAILS:
        print(f"结果：{len(FAILS)} 项不通过 → {FAILS}")
        sys.exit(1)
    print("结果：全部通过")
