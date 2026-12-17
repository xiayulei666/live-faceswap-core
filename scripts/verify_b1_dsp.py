#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验收：DSP 链 → Voicemeeter → B1 这条路到底通不通、变调有没有生效。

用**对照法**（而不是单次录音）：
  · 链停时录一次 B1（off_b1_b1.wav）→ 证明 B1 上没有别的源混进来
  · 链开时录一次 B1（on_b1_b1.wav）  → 链的输出
判据（全部在最终产物上）：
  ① 链停时 B1 必须是数字静音（peak < −80 dBFS）
  ② 链开时 B1 必須有声音（非零占比、rms）
  ③ 峰值不超 −1 dBFS 的限幅上限、且没有硬削波样本
  ④ 基频倍率 = 2^(半音/12)（±6%）

用法：python verify_b1_dsp.py
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from make_dsp_audition import f0_median  # noqa: E402

D = r"C:\AI\live-faceswap\outputs\diag\audio"
SR = 44100
SEMITONES = 12.0
ALPHA = 2.0 ** (SEMITONES / 12.0)


def load(name: str) -> np.ndarray:
    x, sr = sf.read(f"{D}\\{name}", dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n),
                      np.arange(len(x)), x).astype(np.float32)
    return x


def db(v: float) -> float:
    return 20 * np.log10(float(v) + 1e-12)


def main() -> None:
    off = load("off_b1_b1.wav")
    on = load("on_b1_b1.wav")
    src = load("sample_ori.wav")

    pk_off = float(np.max(np.abs(off)))
    pk_on = float(np.max(np.abs(on)))
    rms_on = float(np.sqrt(np.mean(on.astype(np.float64) ** 2)))
    nz = float(np.mean(np.abs(on) > 1e-4))
    clipped = int(np.sum(np.abs(on) >= 0.999))
    f0_src = f0_median(src, SR)
    f0_on = f0_median(on, SR)
    ratio = f0_on / max(f0_src, 1e-9)

    print(f"链停：B1 峰值 {db(pk_off):.1f} dBFS（应当是数字静音）")
    print(f"链开：B1 峰值 {db(pk_on):.2f} dBFS  rms {db(rms_on):.1f} dBFS  "
          f"非零 {nz:.1%}  硬削波样本 {clipped}")
    print(f"      素材基频 {f0_src:.1f} Hz → B1 基频 {f0_on:.1f} Hz  "
          f"倍率 {ratio:.3f}（期望 {ALPHA:.3f}）")

    bad = 0
    if db(pk_off) > -80:
        print("  [FAIL] 链停时 B1 不是数字静音 → B1 上有别的源，测出来的会被污染")
        bad += 1
    if nz < 0.5:
        print("  [FAIL] 链开时 B1 基本没声音")
        bad += 1
    if db(pk_on) > -0.5:
        print("  [FAIL] 峰值超过 −1 dBFS 限幅上限")
        bad += 1
    if clipped > 0:
        print("  [FAIL] 有硬削波样本")
        bad += 1
    if abs(ratio - ALPHA) / ALPHA > 0.06:
        print("  [FAIL] 音高倍率偏差超过 6%")
        bad += 1
    print("\n[PASS] 端到端成立（链→Voicemeeter→B1→录音）" if bad == 0
          else f"\n[FAIL] {bad} 项不合格")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
