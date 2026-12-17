#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""最小复现：为什么工作线程一块都没处理？"""
from __future__ import annotations

import queue
import sys
import threading
import time

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import DspLive  # noqa: E402

SR = 44100


def main() -> None:
    live = DspLive(semitones=6.0, formant_mode="keep", sr=SR)
    print("原始队列 id", id(live.in_q), "maxsize", live.in_q.maxsize)
    live.in_q = queue.Queue(maxsize=1 << 20)
    print("换后队列 id", id(live.in_q), "maxsize", live.in_q.maxsize)

    w = threading.Thread(target=live._worker, daemon=True)
    w.start()
    time.sleep(0.3)
    print("线程活着:", w.is_alive())

    seg = np.zeros(2048, dtype=np.float32)
    for _ in range(3):
        live._in_cb(seg[:, None], len(seg), None, None)
    time.sleep(2.0)
    print("已处理块:", live.blocks_done, " 队列剩余:", live.in_q.qsize(),
          " 线程活着:", w.is_alive())


if __name__ == "__main__":
    main()
