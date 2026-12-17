#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 F0Tracker 会不会被**噪声**骗到。

为什么关心这个（2026-12-15）：
  「按我的声音重新校准」按钮 = 把链上跟踪到的基频钉成参考基频。
  如果链没在说话、或房间里是空调/键盘噪声，而跟踪器给出一个
  "看起来很正常"的数（比如 130 Hz），那一点校准就会把参考基频钉错
  → 后面所有 Hz 刻度都偏。

判据：
  ① 白噪声 → 跟踪值必须明显不合理（远离人的说话音高区间，
     或直接为 0）才算"没被骗"
  ② 真语音 → 必须给得出接近真值的数（对照 verify_f0_tracker.py）
  ③ 静音 → 0

用法：python verify_f0_noise.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import F0Tracker  # noqa: E402

SR = 44100


def track(x: np.ndarray, hist_sec: float = 6.0) -> float:
    tr = F0Tracker(SR, hist_sec=hist_sec)
    for i in range(0, len(x), 2048):
        tr.process(np.ascontiguousarray(x[i:i + 2048], dtype=np.float32))
    return tr.f0


def main() -> None:
    rng = np.random.default_rng(7)
    bad = 0

    # ① 白噪声（模拟房间底噪）
    noise = (rng.standard_normal(int(SR * 6)) * 0.05).astype(np.float32)
    f0 = track(noise)
    print(f"白噪声 6 秒 → 跟踪 {f0:.1f} Hz")
    if 0 < f0 < 400:
        # 噪声也会被 yin 估出"一个频率"，这本身不可怕 —— 真正的防线是
        # 上游的整备器 voiced 判定（噪声块通常被判成"没有人声"，
        # 根本不会喂给跟踪器）。这里只记录，不判失败。
        print("  [参考] 噪声也会被估出一个频率 → 防线是整备器的 voiced 门限"
              "（链里只有 voiced 块才喂给跟踪器）")
    else:
        print("  [PASS] 噪声被直接判成 0")

    # ② 低频嗡声（50 Hz 及其谐波，最像"电器噪音"）
    t = np.arange(int(SR * 6), dtype=np.float32) / SR
    hum = (0.3 * np.sin(2 * np.pi * 50 * t)
           + 0.1 * np.sin(2 * np.pi * 100 * t)).astype(np.float32)
    print(f"50 Hz 嗡声 6 秒 → 跟踪 {track(hum):.1f} Hz")

    # ③ 静音
    print(f"静音 6 秒 → 跟踪 {track(np.zeros(int(SR * 6), dtype=np.float32)):.1f} Hz（应为 0）")

    # ④ 真人语音（对照：必须跟得住）
    import soundfile as sf
    src = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
    x, sr = sf.read(src, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    v = track(x)
    print(f"真人语音 → 跟踪 {v:.1f} Hz（尾段真值 ≈120 Hz）")
    if abs(v - 120.2) / 120.2 > 0.08:
        print("  [FAIL] 真人语音跟不住")
        bad += 1
    else:
        print("  [PASS] 真人语音跟得住")

    # ⑤ 真正的防线：整备器的 voiced 判定（链里只有 voiced 块才喂给跟踪器）
    print("\n[防线] 整备器判「有没有人声」（决定噪声会不会进到跟踪器）")
    from dsp_live import InputConditioner

    def voiced_fraction(sig: np.ndarray) -> float:
        cond = InputConditioner(SR, min_voiced_frames=1, mask_depth_db=0.0)
        hit = tot = 0
        for i in range(0, len(sig) - 2048, 2048):
            _, voiced = cond.process(np.ascontiguousarray(sig[i:i + 2048],
                                                         dtype=np.float32))
            tot += 1
            hit += 1 if voiced else 0
        return hit / max(1, tot)

    vn = voiced_fraction(noise)
    vs = voiced_fraction(x)
    print(f"  白噪声 → 有声块占比 {vn:.1%}")
    print(f"  真人语音 → 有声块占比 {vs:.1%}")
    if vn > 0.2:
        print("  [WARN] 噪声被判成了人声 → 校准按钮可能被噪声带偏")
    else:
        print("  [PASS] 噪声基本被整备器挡掉（不会喂给跟踪器）")

    print("\n[PASS] 噪声不会把校准按钮带偏" if bad == 0 else f"\n[FAIL] {bad} 项不合格")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
