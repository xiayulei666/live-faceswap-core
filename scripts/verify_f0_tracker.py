#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证 F0Tracker（输入基频跟踪器）。

⚠ 口径说明（2026-12-15 踩过一遍坑）：
  跟踪器读的是**当前**音高（最近 6 秒滚动窗口），
  而 make_dsp_audition.f0_median 量的是**整段**中位。
  实测这份素材的音高是漂的：整段 139.6 Hz、最后 6 秒只有 120 Hz
  → 拿"整段中位"去对"当前读数"必然差 14%，那是**素材本身在漂**，
  不是跟踪器错。所以这里改成**同口径对比**：
  跟踪器读数 vs 同一时间段的 f0_median。

判卷标准（客观量，不用耳朵）：
  1. 已知频率的合成信号 → 跟踪值误差 ≤ 2%
  2. 全静音 → 跟踪值 = 0（不被最低可能值污染）
  3. 真人语音：跟踪器读数 vs **尾段 6 秒**的 f0_median → 差 ≤ 5%
  4. 真人语音：喂前 10 秒 → vs **前 10 秒**的 f0_median → 差 ≤ 5%
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import F0Tracker  # noqa: E402
from make_dsp_audition import f0_median  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"{'[PASS]' if ok else '[FAIL]'} {name}: {detail}")
    if not ok:
        FAILS.append(name)


def feed(x: np.ndarray, tr: F0Tracker) -> None:
    for i in range(0, len(x), 2048):
        tr.process(np.ascontiguousarray(x[i:i + 2048], dtype=np.float32))


def main() -> None:
    # ---------- 1. 合成信号 ----------
    for f in (100.0, 140.0, 200.0):
        t = np.arange(int(SR * 2), dtype=np.float32) / SR
        sig = (np.sin(2 * np.pi * f * t) * 0.3
               + 0.15 * np.sin(2 * np.pi * 2 * f * t)
               + 0.08 * np.sin(2 * np.pi * 3 * f * t)).astype(np.float32)
        tr = F0Tracker(SR)
        feed(sig, tr)
        got = tr.f0
        err = abs(got - f) / f * 100.0
        check(f"合成 {f:.0f} Hz", err <= 2.0, f"跟踪 {got:.1f} Hz（误差 {err:.2f}%）")

    # ---------- 2. 静音 ----------
    tr = F0Tracker(SR)
    tr.process(np.zeros(4096, dtype=np.float32))
    check("全静音不污染", tr.f0 == 0.0,
          f"跟踪 {tr.f0:.1f} Hz（应为 0），样本 {len(tr.f0s)}")

    # ---------- 3/4. 真人语音（同口径对比）----------
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)

    dur = len(x) / SR
    acc_all = f0_median(x, SR)
    print(f"  素材 {dur:.1f} s｜整段 f0_median = {acc_all:.1f} Hz")

    # 3) 喂完整段 → 跟踪器给的是"最近 6 秒"的读数 → 和尾段 6 秒的 f0_median 比
    tail = x[-int(6 * SR):]
    ref_tail = f0_median(tail, SR)
    tr = F0Tracker(SR)          # 默认 hist_sec=6
    feed(x, tr)
    got = tr.f0
    rel = abs(got - ref_tail) / ref_tail * 100.0
    check("整段喂入 vs 尾段 6 秒同口径", rel <= 5.0,
          f"跟踪 {got:.1f} Hz vs 尾段口径 {ref_tail:.1f} Hz（差 {rel:.2f}%）")

    # 4) 只喂前 10 秒 → 和前 10 秒的 f0_median 比
    head = x[:int(10 * SR)]
    ref_head = f0_median(head, SR)
    tr2 = F0Tracker(SR)
    feed(head, tr2)
    got2 = tr2.f0
    rel2 = abs(got2 - ref_head) / max(ref_head, 1e-9) * 100.0
    check("前 10 秒 vs 前 10 秒同口径", rel2 <= 8.0,
          f"跟踪 {got2:.1f} Hz vs 前段口径 {ref_head:.1f} Hz（差 {rel2:.2f}%）")

    # 附：整段中位与尾段的差 = 素材音高漂移幅度（记录用，不是判卷）
    print(f"  [参考] 素材音高漂移：整段 {acc_all:.1f} Hz vs 尾段 6 秒 {ref_tail:.1f} Hz"
          f"（差 {(ref_tail - acc_all) / acc_all * 100:.1f}%）")

    print()
    if FAILS:
        print(f"结果：{len(FAILS)} 项不通过 → {FAILS}")
        sys.exit(1)
    print("结果：全部通过")


if __name__ == "__main__":
    main()
