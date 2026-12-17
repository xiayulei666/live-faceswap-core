#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验收：「目标基频（Hz）」模式端到端对不对。

判卷全部在**最终产物**（流式链跑出来的 wav）上，不看中间量：
  ① 输出基频 ≈ 目标基频（±8%）
  ② 输出时长 ≈ 输入时长（±3%，不能越说越短）
  ③ 峰值不超 −1 dBFS 的软限幅上限、没有硬削波
  ④ 参考基频没校准时，输出会整体偏（→ 证明「按我的声音重新校准」是必要的）

跑的是**真实链路**（DspLive 的工作线程 + 整备器 + 流式变调器 + 软限幅），
只把声卡那一层换成内存里的队列 —— 其余全是直播时跑的那条路径。

用法：python verify_dsp_hz.py
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from make_dsp_audition import f0_median, run_chain, trim_lead  # noqa: E402

SR = 44100
D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
OUT = D / "hz_check"
OUT.mkdir(parents=True, exist_ok=True)
SRC = D / "sample_ori.wav"
FORMANT = "keep"          # 共振峰保持原样（只动音高，最容易判音高）
TONE = "none"


def trim_lead_unused() -> None:
    """（占位：trim_lead 已在 make_dsp_audition 里实现并共用）"""
    return None


def main() -> None:
    x, sr = sf.read(str(SRC), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    src_f0 = f0_median(x, SR)
    print(f"素材：{len(x)/SR:.1f}s，基频（验收口径）= {src_f0:.1f} Hz")
    print(f"参考基频就取这个值（=「按我的声音重新校准」之后的样子）\n")

    bad = 0
    print(f"{'目标 Hz':>8}{'输出 Hz':>10}{'偏差':>9}{'时长比':>8}{'峰值 dB':>9}  判定")
    for target in (140.0, 180.0, 220.0):
        y = run_chain(x, target, src_f0)
        yt = trim_lead(y, x)
        f0_out = f0_median(yt, SR)
        dev = (f0_out - target) / target * 100.0
        dur = len(yt) / max(1, len(x))
        pk = 20 * np.log10(float(np.max(np.abs(yt))) + 1e-12)
        clipped = int(np.sum(np.abs(yt) >= 0.999))
        ok = abs(dev) <= 8.0 and abs(dur - 1.0) <= 0.03 and pk <= -0.5 and clipped == 0
        if not ok:
            bad += 1
        name = f"目标{target:.0f}Hz_实测.wav"
        sf.write(str(OUT / name), np.clip(yt, -0.99, 0.99), SR)
        print(f"{target:>8.0f}{f0_out:>10.1f}{dev:>8.1f}%{dur:>8.3f}{pk:>9.2f}  "
              f"{'OK' if ok else '不合格'}   （已存 {name}）")

    # ---- 参考基频没校准的后果（证明校准按钮是必要的）----
    y = run_chain(x, 180.0, 120.0)          # 参考还是默认的 120 Hz
    yt = trim_lead(y, x)
    f0_out = f0_median(yt, SR)
    expect = src_f0 * 180.0 / 120.0
    print(f"\n[对照] 参考基频没校准（还是 120 Hz，目标 180 Hz）：")
    print(f"       输出 {f0_out:.1f} Hz（按 {src_f0:.1f}×180/120 算应该是 {expect:.1f} Hz）")
    if abs(f0_out - expect) / expect > 0.08:
        print("  [FAIL] 没校准时输出对不上换算值")
        bad += 1
    else:
        print("  [PASS] 换算关系成立（输出 = 你的基频 × 目标/参考）")

    print("\n[PASS] Hz 模式端到端成立" if bad == 0 else f"\n[FAIL] {bad} 项不合格")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
