#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单独量内存：连跑 N 秒，每 10 秒报一次 RSS（看有没有一路涨）。

跑的是真实链路（DspLive._worker），输入是循环接长的真人语音。
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from dsp_live import DspLive  # noqa: E402
from verify_dsp_stress import rss_mb  # noqa: E402

SR = 44100
SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--mode", default="keep")
    ap.add_argument("--realtime", action="store_true",
                    help="按实时速度喂（测长时运行的真实内存）")
    a = ap.parse_args()

    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    x = np.tile(x, 6)[: a.seconds * SR]

    live = DspLive(semitones=6.0, formant_mode=a.mode, sr=SR)
    live.in_q = queue.Queue(maxsize=1 << 20)

    def drain():
        while True:
            try:
                live.out_q.get(timeout=0.5)
            except Exception:  # noqa: BLE001
                if not live.worker_alive:
                    return

    live.worker_alive = True
    w = threading.Thread(target=live._worker, daemon=True)
    d = threading.Thread(target=drain, daemon=True)
    w.start()
    d.start()

    t0 = time.perf_counter()
    blk = live.IN_BLOCK
    rss0 = rss_mb()
    next_report = 30.0
    print(f"起始 RSS {rss0:.1f} MB")
    for i in range(0, len(x), blk):
        seg = np.ascontiguousarray(x[i:i + blk], dtype=np.float32)
        if seg.size == 0:
            break
        if a.realtime:
            # 按**实时速度**喂（和直播一样），否则离线灌数据比处理快得多，
            # 队列会堆起来，测的就不是"长时运行"的内存了
            due = t0 + (i + blk) / SR
            now = time.perf_counter()
            if due > now:
                time.sleep(due - now)
        live._in_cb(seg[:, None], len(seg), None, None)
        el = (i + blk) / SR          # 按**音频时间**报，不是墙钟（离线灌数据比实时快）
        if el >= next_report:
            next_report += 30.0
            r = rss_mb()
            buf = 0
            marks = 0
            if live.shift is not None:
                for st in live.shift.stages:
                    buf = max(buf, len(getattr(st, "buf", [])))
                    marks = max(marks, len(getattr(st, "marks", [])))
            print(f"  t={el:6.1f}s  RSS {r:7.1f} MB  (+{r - rss0:6.1f})  "
                  f"buf {buf:6d}  标记 {marks:4d}  已产出 {live.produced / SR:6.1f}s")
    live.in_q.put(None)
    time.sleep(0.5)
    print(f"结束 RSS {rss_mb():.1f} MB   总增长 {rss_mb() - rss0:+.1f} MB")
    print(f"工作线程存活={w.is_alive()}  已处理块={live.blocks_done}  "
          f"已产出={live.produced / SR:.1f}s  队列残留={live.in_q.qsize()}")
    if live.blocks_done == 0:
        import faulthandler
        print("---- 工作线程卡在哪（栈）----")
        faulthandler.dump_traceback()


if __name__ == "__main__":
    main()
