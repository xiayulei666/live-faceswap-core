# -*- coding: utf-8 -*-
"""变声参考音频预处理（零依赖版：只用 numpy + 标准库 wave）。

为什么要做
----------
SeedVC 的引擎 (``ai-avatar-live/scripts/seedvc_engine.py``) 是**原样**吃参考音频的：

    wav, _ = librosa.load(wav_path, sr=self.sr)   # 不归一化、不降噪
    ref = self.reference_wav[:int(sr * 3.0)]      # 只取**前 3 秒**，不管干不干净

所以参考音频的三个毛病会**直接进到输出音色里**：

1. 电平低     —— 峰值 0.48 的参考，模型学到的就是"很小的音量+底噪"的声学环境
2. 底噪高     —— 信噪比 ~11 dB 的录音，噪声会跟着条件特征一路带到输出（听起来"糊/沙"）
3. 起点撞上静音或半个字 —— 前 3 秒里可能大半是静音，等于给模型喂了一段坏 prompt

本模块做四件事，全部可用 numpy 完成：

1. 去直流 + 高通（切掉 60Hz 隆隆声）
2. 谱减降噪（保守版：alpha=1.8，保留 20% 噪声底，避免把音色泛音也削掉）
3. 选段：自动挑**最干净的一段连续语音**（不是无脑取前 3 秒）
4. 归一化：RMS 归到 0.12，峰值限制 0.95

命令行
------
    python voice_reference_prep.py --in ref.wav --out ref_clean.wav
    python voice_reference_prep.py --selftest      # STFT/ISTFT 往返误差自检
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import wave

import numpy as np

# ---- 处理参数（默认值按本机实测参考音频定）-------------------------------- #
TARGET_RMS = 0.12        # 语音归一化后的 RMS（相当于约 -18 dBFS）
PEAK_LIMIT = 0.95       # 峰值上限
HP_CUTOFF = 60.0        # 高通截止频率（Hz），去掉交流声和隆隆声
SEG_SECONDS = 6.0       # 目标取多长干净语音
MIN_SPEECH = 2.0        # 少于这个长度认为参考不可用
DENOISE_ALPHA = 1.8     # 谱减过减因子（越大越干净，但越伤音色）
DENOISE_FLOOR = 0.20    # 噪声底的保留比例


# --------------------------------------------------------------------------- #
# 读写
# --------------------------------------------------------------------------- #
def read_wav_mono(path: str) -> tuple[np.ndarray, int]:
    """读 wav → (float32 单声道, 采样率)。只支持 PCM 8/16/32bit。"""
    with wave.open(path, "rb") as w:
        nch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError("不支持的采样位宽: %d bytes" % sw)
    if nch > 1:
        x = x[: (len(x) // nch) * nch].reshape(-1, nch).mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), sr


def write_wav(path: str, x: np.ndarray, sr: int) -> None:
    """写 16bit PCM wav。"""
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------- #
# STFT / ISTFT（numpy 手写，round-trip 已自检）
# --------------------------------------------------------------------------- #
def _stft(x: np.ndarray, n_fft: int, hop: int):
    """返回 (复数谱, 窗, hop, 左侧填充)。"""
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)   # periodic hann
    pre = n_fft // 2
    n = 1 + int(np.ceil(len(x) / hop))
    total = (n - 1) * hop + n_fft
    post = max(0, total - len(x) - pre)
    xp = np.pad(x, (pre, post), mode="reflect")
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = xp[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    return spec, win, hop, pre


def _istft(spec: np.ndarray, win: np.ndarray, hop: int, pre: int,
           length: int) -> np.ndarray:
    n_fft = (spec.shape[1] - 1) * 2
    frames = np.fft.irfft(spec, n=n_fft, axis=1).astype(np.float32)
    total = (frames.shape[0] - 1) * hop + n_fft
    out = np.zeros(total, dtype=np.float32)
    wsum = np.zeros(total, dtype=np.float32)
    w2 = (win * win).astype(np.float32)
    for i in range(frames.shape[0]):
        a = i * hop
        out[a:a + n_fft] += frames[i] * win
        wsum[a:a + n_fft] += w2
    out = out / np.maximum(wsum, 1e-8)
    return out[pre:pre + length]


def _n_fft_for(sr: int) -> int:
    n = 1
    while n * 2 < int(sr * 0.032):    # ~32ms 窗
        n *= 2
    return max(512, min(2048, n))


# --------------------------------------------------------------------------- #
# 帧能量 / 选段
# --------------------------------------------------------------------------- #
def frame_rms(x: np.ndarray, sr: int, hop_sec: float = 0.02) -> np.ndarray:
    hop = max(1, int(sr * hop_sec))
    n = len(x) // hop
    if n == 0:
        return np.array([float(np.sqrt((x ** 2).mean())) if len(x) else 0.0])
    f = x[:n * hop].reshape(n, hop)
    return np.sqrt((f ** 2).mean(axis=1))


def pick_clean_segment(x: np.ndarray, sr: int, target_sec: float = SEG_SECONDS,
                       bridge_sec: float = 0.18) -> tuple[int, int, dict]:
    """挑一段最干净的连续语音。返回 (起, 止, 诊断信息)。"""
    rms = frame_rms(x, sr)
    hop = max(1, int(sr * 0.02))
    lo = float(np.percentile(rms, 10))
    hi = float(np.percentile(rms, 90))
    info = {"噪声帧RMS": round(lo, 5), "语音帧RMS": round(hi, 5),
            "静音比": round(lo / max(hi, 1e-9), 4)}
    if hi <= 1e-6 or (hi / max(lo, 1e-9)) < 3.0:
        # 没有明显的语音/静音分层 → 整段都当语音，取开头
        info["分段方式"] = "无明显分层（整段当语音）"
        n = min(len(x), int(target_sec * sr))
        return 0, n, info
    thr = math.sqrt(lo * hi)
    speech = rms > thr
    info["门限"] = round(thr, 5)
    info["有声帧占比%"] = round(100.0 * speech.mean(), 1)

    # 合并间隔 <= bridge_sec 的相邻有声段
    gap = max(1, int(bridge_sec / 0.02))
    runs = []
    i, n = 0, len(speech)
    while i < n:                      # run-length 编码：[(是否有声, 起, 止), ...]
        j = i
        while j < n and bool(speech[j]) == bool(speech[i]):
            j += 1
        runs.append((bool(speech[i]), i, j))
        i = j
    merged = []
    for is_speech, a, b in runs:
        if not is_speech:
            continue
        if merged and (a - merged[-1][1]) <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    if not merged:
        info["分段方式"] = "未能分出有声段（整段当语音）"
        n_out = min(len(x), int(target_sec * sr))
        return 0, n_out, info
    # 选能量最高的段（能量优先于长度）
    best = max(merged, key=lambda s: float(rms[s[0]:s[1]].sum()))
    a, b = best
    info["候选段数"] = len(merged)
    info["选中段秒"] = round((b - a) * 0.02, 2)
    start = a * hop
    end = b * hop
    if (end - start) > target_sec * sr:
        # 太长 → 取能量最高的 target_sec 窗口
        seg_rms = rms[a:b]
        win_frames = int(target_sec / 0.02)
        if len(seg_rms) > win_frames:
            csum = np.concatenate([[0.0], np.cumsum(seg_rms)])
            energy = csum[win_frames:] - csum[:-win_frames]
            k = int(np.argmax(energy))
            start = (a + k) * hop
            end = start + int(target_sec * sr)
        else:
            end = start + int(target_sec * sr)
    info["选中区间秒"] = [round(start / sr, 2), round(end / sr, 2)]
    return int(start), int(end), info


# --------------------------------------------------------------------------- #
# 降噪 / 高通 / 归一化
# --------------------------------------------------------------------------- #
def spectral_denoise(x: np.ndarray, sr: int, alpha: float = DENOISE_ALPHA,
                     floor: float = DENOISE_FLOOR) -> np.ndarray:
    """保守谱减：噪声谱取自能量最低的那批帧。"""
    n_fft = _n_fft_for(sr)
    hop = n_fft // 2
    spec, win, hop, pre = _stft(x, n_fft, hop)
    if spec is None:
        return x
    mag = np.abs(spec)
    e = mag ** 2
    frame_e = e.sum(axis=1)
    if len(frame_e) < 4:
        return x
    order = np.argsort(frame_e)
    take = max(1, int(len(order) * 0.10))
    noise = mag[order[:take]].mean(axis=0)
    gain = (mag - alpha * noise[None, :]) / np.maximum(mag, 1e-8)
    gain = np.clip(gain, floor, 1.0)
    new_spec = spec * gain
    return _istft(new_spec, win, hop, pre, len(x))


def highpass(x: np.ndarray, sr: int, fc: float = HP_CUTOFF) -> np.ndarray:
    """频域高通（零相位、直流与低频直接砍掉）。"""
    n_fft = _n_fft_for(sr)
    hop = n_fft // 2
    spec, win, hop, pre = _stft(x, n_fft, hop)
    if spec is None:
        return x
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    spec = spec.copy()
    spec[:, freqs < fc] = 0.0
    return _istft(spec, win, hop, pre, len(x))


def normalize(x: np.ndarray, target_rms: float = TARGET_RMS,
              peak_limit: float = PEAK_LIMIT) -> tuple[np.ndarray, dict]:
    rms = float(np.sqrt((x ** 2).mean())) if len(x) else 0.0
    gain = (target_rms / rms) if rms > 1e-9 else 1.0
    y = x * gain
    pk = float(np.abs(y).max()) if len(y) else 0.0
    if pk > peak_limit:
        y = y * (peak_limit / pk)
        gain *= (peak_limit / pk)
    return y.astype(np.float32), {"归一化增益": round(gain, 3), "原RMS": round(rms, 5),
                                   "新RMS": round(float(np.sqrt((y ** 2).mean())), 5),
                                   "新峰值": round(float(np.abs(y).max()), 4)}


# --------------------------------------------------------------------------- #
# 质量体检
# --------------------------------------------------------------------------- #
def analyze(x: np.ndarray, sr: int) -> dict:
    n = len(x)
    if n == 0:
        return {}
    peak = float(np.abs(x).max())
    rms = float(np.sqrt((x ** 2).mean()))
    f = frame_rms(x, sr)
    lo = float(np.percentile(f, 10))
    hi = float(np.percentile(f, 90))
    active = f[f > lo * 2]
    snr = 20 * math.log10(max(float(active.mean()) if len(active) else 1e-9, 1e-9) / max(lo, 1e-9))
    # 高频能量占比（>4kHz / 总能量），用 FFT 粗算
    win = min(n, 1 << 15)
    seg = x[:win] * np.hanning(win)
    sp = np.abs(np.fft.rfft(seg)) ** 2
    fr = np.fft.rfftfreq(win, 1.0 / sr)
    hf = float(sp[fr > 4000].sum() / max(sp.sum(), 1e-12))
    return {
        "时长s": round(n / sr, 2),
        "采样率": sr,
        "峰值": round(peak, 4),
        "RMS": round(rms, 5),
        "底噪RMS": round(lo, 5),
        "语音RMS": round(hi, 5),
        "信噪比dB": round(snr, 1),
        "直流": round(float(x.mean()), 6),
        "高频能量占比%": round(100 * hf, 2),
        "削顶%": round(100 * float((np.abs(x) > 0.99).mean()), 3),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def prepare(src: str, dst: str, target_sec: float = SEG_SECONDS,
            do_denoise: bool = True, do_highpass: bool = True,
            do_normalize: bool = True) -> dict:
    x, sr = read_wav_mono(src)
    before = analyze(x, sr)
    x = x - float(x.mean())
    steps = []
    if do_highpass:
        x = highpass(x, sr)
        steps.append("高通 %dHz" % HP_CUTOFF)
    if do_denoise:
        x = spectral_denoise(x, sr)
        steps.append("谱减降噪 alpha=%.1f floor=%.2f" % (DENOISE_ALPHA, DENOISE_FLOOR))
    a, b, seg_info = pick_clean_segment(x, sr, target_sec)
    steps.append("选段 %.2f~%.2fs" % (a / sr, b / sr))
    x = x[a:b]
    if len(x) < int(MIN_SPEECH * sr):
        raise RuntimeError("可用语音只有 %.2fs，不足 %.1fs，参考不可用"
                           % (len(x) / sr, MIN_SPEECH))
    if do_normalize:
        x, norm_info = normalize(x)
        steps.append("归一化 x%.2f" % norm_info["归一化增益"])
    else:
        norm_info = {}
    write_wav(dst, x, sr)
    after = analyze(x, sr)
    return {"源": src, "目标": dst, "处理步骤": steps, "选段诊断": seg_info,
            "归一化": norm_info, "处理前": before, "处理后": after,
            "信噪比提升dB": round(after.get("信噪比dB", 0) - before.get("信噪比dB", 0), 1)}


def _selftest() -> int:
    """STFT/ISTFT 往返误差 + 降噪不改音高的自检。"""
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    n_fft = _n_fft_for(sr)
    hop = n_fft // 2
    spec, win, hop, pre = _stft(x, n_fft, hop)
    y = _istft(spec, win, hop, pre, len(x))
    err = float(np.abs(x - y).max())
    print("[selftest] STFT->ISTFT 最大误差 = %.3e  (音频量程 1.0)" % err)
    ok1 = err < 1e-3
    # 降噪后主频不变
    d = spectral_denoise(x + 0.02 * np.random.RandomState(0).randn(len(x)).astype(np.float32), sr)
    sp = np.abs(np.fft.rfft(d[:1 << 16] * np.hanning(1 << 16)))
    fr = np.fft.rfftfreq(1 << 16, 1.0 / sr)
    print("[selftest] 降噪后主频 = %.1f Hz (应≈440)" % fr[int(np.argmax(sp))])
    ok2 = abs(fr[int(np.argmax(sp))] - 440) < 10
    print("[selftest] %s" % ("全部通过" if (ok1 and ok2) else "有问题"))
    return 0 if (ok1 and ok2) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="变声参考音频预处理")
    ap.add_argument("--in", dest="src", default="")
    ap.add_argument("--out", dest="dst", default="")
    ap.add_argument("--target-sec", type=float, default=SEG_SECONDS)
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.src or not a.dst:
        ap.print_help()
        return 2
    rep = prepare(a.src, a.dst, a.target_sec, not a.no_denoise, True, not a.no_normalize)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
