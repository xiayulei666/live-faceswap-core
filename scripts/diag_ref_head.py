# -*- coding: utf-8 -*-
"""看参考音频前 N 秒逐 0.25 秒的能量分布：引擎只取前 3 秒做 prompt，
这里量化"前 3 秒里到底有多少是有效语音"。"""
import sys

import numpy as np

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from voice_reference_prep import read_wav_mono, frame_rms  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else r"C:\AI\ai-avatar-live\assets\ref_gongxiao.wav"
x, sr = read_wav_mono(path)
rms = frame_rms(x, sr, 0.02)
peak = float(np.abs(x).max())
print("文件:", path)
print("总长 %.2fs  峰值 %.4f" % (len(x) / sr, peak))

# 门限：噪声帧(10分位)与语音帧(90分位)的几何平均
lo = float(np.percentile(rms, 10))
hi = float(np.percentile(rms, 90))
thr = float(np.sqrt(lo * hi))
print("底噪帧 %.5f  语音帧 %.5f  门限 %.5f" % (lo, hi, thr))

print("\n前 6 秒逐 0.25 秒（=每 12.5 帧）:")
for i in range(0, min(len(rms), int(6 / 0.02)), 12):
    seg = rms[i:i + 12]
    if not len(seg):
        break
    bar = "#" * int(min(40, 40 * seg.mean() / max(hi, 1e-9)))
    tag = "静音" if seg.mean() < thr else "语音"
    print("  %5.2fs  rms=%.5f  %-4s %s" % (i * 0.02, seg.mean(), tag, bar))

for sec in (3.0, 4.0, 6.0):
    n = int(sec / 0.02)
    seg = rms[:n]
    ratio = float((seg > thr).mean())
    print("前 %.1fs 里语音帧占比 %.1f%%  (静音 %.1f%%)" % (sec, ratio * 100, (1 - ratio) * 100))
