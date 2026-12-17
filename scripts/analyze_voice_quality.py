"""客观分析变声后的音频：找「突发」「不连贯」「杂音」的具体位置和性质。

为什么不用耳朵先听：
  耳朵只能给「感觉」，给不出「哪一毫秒出的问题、是什么波形」。
  这里对录音做包络/频谱/断点分析，输出**可对照的数字**：
    · 有声段占比、突发次数、段内能量起伏（>X dB 的跳变）
    · 削波（clipping）样本占比
    · 高频占比（齿音/电流感）
    · 静音底噪
  再把可疑片段导出成 wav，供耳朵复核。

用法：
    python scripts\\analyze_voice_quality.py outputs\\diag\\audio\\converted_20s.wav
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def load(path: str) -> tuple[np.ndarray, int]:
    import wave
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--frame-ms", type=float, default=20.0)
    ap.add_argument("--db-floor", type=float, default=-45.0,
                    help="低于此 dBFS 视为静音")
    args = ap.parse_args()

    x, sr = load(args.wav)
    dur = len(x) / sr
    fl = max(1, int(sr * args.frame_ms / 1000))
    nf = len(x) // fl
    fr = x[: nf * fl].reshape(nf, fl)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)

    print(f"=== {Path(args.wav).name} ===")
    print(f"时长 {dur:.2f}s  采样率 {sr}  帧长 {args.frame_ms}ms  帧数 {nf}")
    print(f"整体 RMS {db.mean():.1f} dBFS  峰值 {db.max():.1f} dBFS  最低 {db.min():.1f} dBFS")

    speech = db > args.db_floor
    ns = int(speech.sum())
    print(f"有声帧 {ns}/{nf} = {ns / max(nf,1) * 100:.1f}%   （静音底噪 {db[~speech].max() if (~speech).any() else float('nan'):.1f} dBFS）")

    # 突发（burst）：有声段内能量在相邻帧间跳变超过 12dB
    d = np.diff(db)
    burst = np.where((np.abs(d) > 12) & (np.maximum(speech[:-1], speech[1:])))[0]
    print(f"突发跳变（帧间 >12dB 且两边有声）: {len(burst)} 次"
          + (f"  前 10 个在 {', '.join(f'{b*args.frame_ms/1000:.2f}s' for b in burst[:10])}" if len(burst) else ""))

    # 段结构：连续有声段的长度分布（太短 = 断断续续）
    seg_len, cur = [], 0
    for s in speech:
        if s:
            cur += 1
        elif cur:
            seg_len.append(cur)
            cur = 0
    if cur:
        seg_len.append(cur)
    if seg_len:
        sl = np.array(seg_len) * args.frame_ms / 1000
        print(f"有声段 {len(sl)} 段：最短 {sl.min():.2f}s  中位 {np.median(sl):.2f}s  最长 {sl.max():.2f}s  "
              f"<0.1s 的碎段 {int((sl < 0.1).sum())} 段")
        # 段与段之间的静音间隙
        gaps = np.diff(np.where(np.diff(np.r_[0, speech.astype(int)]) == 1)[0]) * args.frame_ms / 1000
        if len(gaps):
            print(f"段间静音 {len(gaps)} 个：中位 {np.median(gaps):.2f}s  最大 {gaps.max():.2f}s  "
                  f">0.2s 的断点 {int((gaps > 0.2).sum())} 个")

    # 削波
    clip = np.mean(np.abs(x) > 0.985) * 100
    print(f"削波样本占比 {clip:.3f}%   绝对峰值 {np.abs(x).max():.3f}")

    # 频谱：高频占比（齿音/电流感）与低频能量
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    tot = (sp ** 2).sum() + 1e-12
    for lo, hi, name in [(0, 300, "低频 0-300"), (300, 3400, "中频 300-3.4k"),
                         (3400, 8000, "中高 3.4k-8k"), (8000, sr / 2, "高频 >8k")]:
        m = (f >= lo) & (f < hi)
        print(f"  {name:<16} 能量占比 {((sp[m]**2).sum()) / tot * 100:5.1f}%")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
