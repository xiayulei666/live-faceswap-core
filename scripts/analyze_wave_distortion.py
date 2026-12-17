# -*- coding: utf-8 -*-
"""变声输出波形失真定位：削顶是连续的（真失真）还是零星脉冲（尖峰噪声）？

只读 outputs/voice_ab/*.wav，不碰麦克风、不占 GPU。
输出 JSON + 文本表。
"""
import json
import os
import wave
import struct
import math

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AB = os.path.join(BASE, "outputs", "voice_ab")


def read_wav(path):
    with wave.open(path, "rb") as w:
        nch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        data = struct.unpack("<%dh" % (len(raw) // 2), raw)
        samples = [x / 32768.0 for x in data]
    elif sw == 4:
        data = struct.unpack("<%di" % (len(raw) // 4), raw)
        samples = [x / 2147483648.0 for x in data]
    else:
        raise RuntimeError("unsupported sampwidth %d" % sw)
    if nch > 1:
        samples = [sum(samples[i:i + nch]) / nch for i in range(0, len(samples) - nch + 1, nch)]
    return samples, sr


def analyze(samples, sr):
    n = len(samples)
    peak = max(abs(s) for s in samples) if samples else 0.0
    rms = math.sqrt(sum(s * s for s in samples) / n) if n else 0.0
    # 直流偏置
    dc = sum(samples) / n if n else 0.0
    # 削顶计数
    over95 = sum(1 for s in samples if abs(s) > 0.95)
    over90 = sum(1 for s in samples if abs(s) > 0.90)
    over80 = sum(1 for s in samples if abs(s) > 0.80)
    # 连续段长度：把连续超阈样本合并成 run，算 run 分布
    runs = []
    cur = 0
    for s in samples:
        if abs(s) > 0.90:
            cur += 1
        else:
            if cur:
                runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    runs.sort(reverse=True)
    # 采样间隔内的跳变（相邻差 > 0.5 视为不连续尖峰）
    jumps = sum(1 for i in range(1, n) if abs(samples[i] - samples[i - 1]) > 0.5)
    # 静音段能量分布（10ms 帧）
    frame = int(sr * 0.01)
    frames = []
    for i in range(0, n - frame, frame):
        seg = samples[i:i + frame]
        frames.append(math.sqrt(sum(s * s for s in seg) / frame))
    frames_sorted = sorted(frames)
    q = lambda p: frames_sorted[int(len(frames_sorted) * p)] if frames_sorted else 0.0
    return {
        "n": n,
        "sr": sr,
        "peak": round(peak, 4),
        "rms": round(rms, 5),
        "dc_offset": round(dc, 6),
        "crest_db": round(20 * math.log10(peak / rms), 2) if rms > 0 else None,
        "over_0.95_pct": round(100.0 * over95 / n, 4),
        "over_0.90_pct": round(100.0 * over90 / n, 4),
        "over_0.80_pct": round(100.0 * over80 / n, 4),
        "clip_runs": len(runs),
        "clip_run_max_len": runs[0] if runs else 0,
        "clip_run_top5": runs[:5],
        "clip_run_mean_len": round(sum(runs) / len(runs), 2) if runs else 0,
        "jump_gt_0.5": jumps,
        "frame_rms_p10": round(q(0.10), 5),
        "frame_rms_p50": round(q(0.50), 5),
        "frame_rms_p90": round(q(0.90), 5),
        "frame_rms_p99": round(q(0.99), 5),
        "quiet_frame_pct": round(100.0 * sum(1 for f in frames if f < 0.01) / len(frames), 2) if frames else 0,
    }


def main():
    files = sorted(f for f in os.listdir(AB) if f.endswith(".wav") and f != "input.wav")
    out = []
    for f in files:
        p = os.path.join(AB, f)
        s, sr = read_wav(p)
        a = analyze(s, sr)
        a["file"] = f
        out.append(a)

    with open(os.path.join(AB, "wave_distortion.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    hdr = ["file", "peak", "rms", "crest_db", "dc", "over.90%", "runs", "run_max", "jump>.5", "p99frame"]
    print(" | ".join(hdr))
    for a in out:
        print("%-26s | %5.3f | %6.4f | %5.1f | %+.5f | %6.3f | %4d | %6d | %6d | %6.4f" % (
            a["file"], a["peak"], a["rms"], a["crest_db"] or 0, a["dc_offset"],
            a["over_0.90_pct"], a["clip_runs"], a["clip_run_max_len"],
            a["jump_gt_0.5"], a["frame_rms_p99"]))
    # 输入对照
    ip = os.path.join(AB, "input.wav")
    if os.path.exists(ip):
        s, sr = read_wav(ip)
        a = analyze(s, sr)
        a["file"] = "input.wav"
        print("INPUT                  | %5.3f | %6.4f | %5.1f | %+.5f | %6.3f | %4d | %6d | %6d | %6.4f" % (
            a["peak"], a["rms"], a["crest_db"] or 0, a["dc_offset"],
            a["over_0.90_pct"], a["clip_runs"], a["clip_run_max_len"],
            a["jump_gt_0.5"], a["frame_rms_p99"]))


if __name__ == "__main__":
    main()
