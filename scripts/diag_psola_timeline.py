#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断 StreamPsola 的时间线：输出为什么比输入短。

要回答：181.6s vs 180s 那种「越说越短」到底丢在哪一段。
做法：单独喂 StreamPsola，每秒打印一次内部状态：
    输入收到哪儿（abs_in）、输出帧位置（out_pos）、已定稿到哪儿（last_out）、
    已产出的样本数（produced）、基频标记数（marks）
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import StreamPsola  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100
ALPHA = 2.0 ** (6.0 / 12.0)


def main() -> None:
    x, src_sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if src_sr != SR:
        n = int(round(len(x) * SR / src_sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)

    p = StreamPsola(SR, ALPHA)
    produced = 0
    blk = 2048
    next_print = 0.0
    for i in range(0, len(x), blk):
        seg = np.ascontiguousarray(x[i:i + blk], dtype=np.float32)
        y = p.process(seg)
        produced += len(y)
        abs_in = p.buf_start + p.buf.size
        t = abs_in / SR
        if t >= next_print:
            next_print += 5.0
            print(f"  t={t:6.1f}s  输入到 {abs_in:8d}  out_pos {p.out_pos:8.0f}  "
                  f"last_out {p.last_out:8d}  已产出 {produced:8d}  "
                  f"标记 {len(p.marks):5d}  生成 {p.marks_made:6d} 丢 {p.marks_dropped:6d} 跳 {p.marks_skipped:6d} "
                  f"周期和 {p.mper_sum:10.0f} 均 {p.mper_sum / max(1, p.marks_made):6.1f}  "
                  f"next_nom {p.next_nominal:9.0f}  "
                  f"已用标记 {p.mbase + len(p.marks):6d}  帧 {p.k:6d}  "
                  f"f0ok {p.f0_ok:5d} f0fail {p.f0_fail:5d}  f0 {p.f0:6.1f}  miss {p.miss:3d}  "
                  f"half_max {p.half_max}")
    print(f"\n输入 {len(x) / SR:.2f}s（{len(x)} 样本）  产出 {produced / SR:.2f}s"
          f"（{produced} 样本）  比例 {produced / len(x):.3f}")
    print(f"最后：last_out={p.last_out}  out_pos={p.out_pos:.0f}  "
          f"输入绝对位置={p.buf_start + p.buf.size}  half_max={p.half_max}")


if __name__ == "__main__":
    main()
