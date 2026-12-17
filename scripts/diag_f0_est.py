#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""查流式 PSOLA 的 F0 估计：为什么流式音高比离线高 10~18%。

对比三样：
  ① 素材真实 F0（合成元音是已知的 120 Hz）
  ② librosa.yin 直接测
  ③ dsp_live.StreamPsola._f0（yin + 自相关 ±25% 精修）测
  ④ dsp_voice.detect_pitch_marks（离线版用的那套）测
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from dsp_live import StreamPsola  # noqa: E402
from dsp_voice import detect_pitch_marks  # noqa: E402
from verify_psola_synth import f0_of, make_vowel  # noqa: E402

SR = 48000


def main() -> None:
    x = make_vowel()          # 合成元音，真值 F0 = 120 Hz
    print(f"真值 F0 = 120 Hz；素材 f0_of = {f0_of(x):.1f} Hz  长度 {len(x) / SR:.2f}s")

    import librosa
    v = librosa.yin(x.astype(np.float32), fmin=50, fmax=400, sr=SR)
    print(f"librosa.yin：首值 {v[0]:.1f}  中位 {np.median(v):.1f}  均值 {np.mean(v):.1f}")

    st = StreamPsola(SR, 2.0 ** (3.0 / 12.0))
    fs = []
    for i in range(0, len(x) - 1024, 512):
        f = st._f0(x[i:i + 1024])
        if f > 0:
            fs.append(f)
    fs = np.array(fs)
    print(f"StreamPsola._f0：均 {fs.mean():.1f}  中位 {np.median(fs):.1f}  "
          f"min {fs.min():.1f}  max {fs.max():.1f}  → 周期 {SR / np.median(fs):.1f}")

    marks = detect_pitch_marks(x, SR)
    if len(marks) > 2:
        d = np.diff(np.array(marks))
        print(f"离线标记数 {len(marks)}  实际间隔中位 {np.median(d):.1f}  均 {d.mean():.1f}"
              f"（真值周期 400）")

    # ---- 流式 PSOLA 实际用的周期 ---- #
    print("\n--- 流式 PSOLA 实际用的周期（这才是决定输出音高的东西）---")
    st2 = StreamPsola(SR, 2.0 ** (3.0 / 12.0))
    out = []
    for i in range(0, len(x), 2048):
        out.append(st2.process(x[i:i + 2048]))
    y = np.concatenate(out)
    ps = np.array(st2.mper_sum / max(1, st2.marks_made), dtype=object)
    print(f"标记数 {st2.marks_made}  平均周期 {st2.mper_sum / max(1, st2.marks_made):.1f} "
          f"（真值 400）")
    print(f"输出长度 {len(y) / SR:.3f}s（输入 2.000s）  输出 f0_of = {f0_of(y):.1f} Hz"
          f"（期望 {120 * 2 ** (3 / 12):.1f}）")
    # 逐帧的周期样本分布
    print("F0 估计分布（全部帧）：",
          f"P10 {np.percentile(fs, 10):.1f}  P50 {np.percentile(fs, 50):.1f}  "
          f"P90 {np.percentile(fs, 90):.1f}  超 130 的占比 "
          f"{np.mean(fs > 130):.1%}")


if __name__ == "__main__":
    main()
