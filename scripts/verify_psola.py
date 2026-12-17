#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量一量：变调之后，**音高**和**共振峰**各自变成多少。

为什么要有这个脚本（2026-12-15）：
  「共振峰保持原样」这件事，靠耳朵听很难分清"是保住了"还是"只是听着还行"。
  这里用两个客观量把它钉死：
    ① 基频 F0（音高）→ 应该 ≈ ×alpha
    ② **共振峰缩放系数 s** → 用长时平均谱（LTAS）估计：
         s ≈ alpha  说明共振峰跟着音高一起搬了（重采样 + WSOLA 的行为）
         s ≈ 1.0   说明共振峰留在原地（PSOLA 的行为）
  两个方法跑同一段语音、同一组半音，数字摆出来就能看出差别。

  （为什么不用 LPC 挑 F1/F2 峰：实测 LPC 系数在谐波密集的语音上不稳定，
   经常找不到峰 —— 2026-12-15 踩过。换 LTAS 之后稳定多了。）

用法：
  python verify_psola.py 输入.wav
  python verify_psola.py 输入.wav --semitones 3 -3
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_voice import pitch_shift, psola_pitch_shift  # noqa: E402


# ---------------------------------------------------------------- 工具

def f0_median(x: np.ndarray, sr: int) -> float:
    """浊音帧的基频中位数（librosa.yin）。估不出来返回 0。"""
    x = np.asarray(x, dtype=np.float64)
    try:
        import librosa
    except Exception:  # noqa: BLE001
        return 0.0
    f0 = librosa.yin(x, fmin=60, fmax=400, sr=sr, frame_length=2048, hop_length=256)
    rms = librosa.feature.rms(y=x, frame_length=2048, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    if n == 0:
        return 0.0
    thr = float(np.percentile(rms, 25))
    v = f0[(f0 > 0) & (rms > thr)]
    return float(np.median(v)) if v.size else 0.0


def ltas_db(x: np.ndarray, sr: int, n_fft: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """长时平均谱（dB）+ 频率轴。"""
    x = np.asarray(x, dtype=np.float64)
    n_frames = 1 + max(0, (len(x) - n_fft) // (n_fft // 2))
    win = np.hanning(n_fft)
    acc = np.zeros(n_fft // 2 + 1)
    for i in range(n_frames):
        seg = x[i * (n_fft // 2): i * (n_fft // 2) + n_fft]
        if len(seg) < n_fft:
            break
        acc += np.abs(np.fft.rfft(seg * win)) ** 2
    acc /= max(1, n_frames)
    freqs = np.linspace(0, sr / 2, len(acc))
    return freqs, 10 * np.log10(acc + 1e-20)


def smooth_log(freqs: np.ndarray, db: np.ndarray, band=(150.0, 4500.0)):
    """在**对数频率轴**上平滑（≈1/3 倍频程），去掉谐波纹路，只留包络。"""
    band = (freqs >= band[0]) & (freqs <= band[1])
    f = freqs[band]
    d = db[band]
    if len(f) < 8:
        return f, d
    lf = np.log(f)
    grid = np.linspace(lf.min(), lf.max(), 256)
    out = np.interp(grid, lf, d)
    k = np.hanning(17)
    k /= k.sum()
    out = np.convolve(np.pad(out, (8, 8), mode="edge"), k, mode="same")[8:-8]
    return np.exp(grid), out


def envelope_scale(f_ref: np.ndarray, d_ref: np.ndarray,
                   f_new: np.ndarray, d_new: np.ndarray) -> float:
    """估计"共振峰被搬动了几倍"。

    做法：把参考包络沿**对数频率轴**按比例 s 缩放，
    再和实测包络做最小二乘匹配；取误差最小的 s。
      s=1.0  → 共振峰没动
      s=alpha→ 共振峰跟着音高一起搬
    """
    lf_ref = np.log(f_ref)
    lf_new = np.log(f_new)
    best_s, best_err = 1.0, None
    for s in np.linspace(0.6, 1.7, 111):
        # 参考包络在 log 频率上缩放 s：f -> f*s
        warped = np.interp(lf_ref * s, lf_ref, d_ref,
                           left=d_ref[0], right=d_ref[-1])
        # 在共同频率范围内比较
        lo = max(f_ref.min(), f_new.min())
        hi = min(f_ref.max(), f_new.max())
        m = (f_ref >= lo) & (f_ref <= hi)
        if m.sum() < 8:
            continue
        w = np.interp(lf_ref[m], lf_new, d_new,
                      left=d_new[0], right=d_new[-1])
        # 只比较"起伏"（去掉整体音量差）
        a = warped[m] - warped[m].mean()
        b = w - w.mean()
        err = float(np.mean((a - b) ** 2))
        if best_err is None or err < best_err:
            best_err, best_s = err, float(s)
    return best_s


# ---------------------------------------------------------------- 主流程

def analyse(x: np.ndarray, sr: int) -> dict:
    f, d = ltas_db(x, sr)
    fr, dr = smooth_log(f, d)
    return {"f0": f0_median(x, sr), "env": (fr, dr),
            "dur": len(x) / sr, "peak": float(np.max(np.abs(x)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--semitones", type=float, nargs="*", default=[3.0, -3.0])
    a = ap.parse_args()

    import soundfile as sf
    x, sr = sf.read(a.wav, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)

    base = analyse(x, sr)
    print(f"原始： F0={base['f0']:.1f} Hz   时长={base['dur']:.2f}s   "
          f"峰值={base['peak']:.3f}")
    print(f"{'方法':<18}{'F0':>8}{'F0×':>8}{'共振峰×':>10}{'时长s':>8}{'峰值':>8}")
    for st in a.semitones:
        alpha = 2.0 ** (st / 12.0)
        print(f"--- 变调 {st:+} 半音（alpha={alpha:.4f}）---")
        for name, fn in (("重采样+WSOLA", pitch_shift),
                         ("PSOLA", psola_pitch_shift)):
            y = fn(x, sr, st)
            r = analyse(y, sr)
            s = envelope_scale(base["env"][0], base["env"][1],
                               r["env"][0], r["env"][1])
            f0x = r["f0"] / max(base["f0"], 1e-9)
            print(f"{name:<18}{r['f0']:>8.1f}{f0x:>8.3f}{s:>10.3f}"
                  f"{r['dur']:>8.2f}{r['peak']:>8.3f}")
    print("\n期望：F0× ≈ alpha；共振峰× ≈ 1.0（PSOLA） / ≈ alpha（重采样）")


if __name__ == "__main__":
    main()
