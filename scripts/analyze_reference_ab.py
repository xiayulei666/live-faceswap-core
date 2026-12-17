# -*- coding: utf-8 -*-
"""稳定版分析器：从磁盘上已有的输出 wav 重算全部指标（不重跑 GPU）。

为什么要重写指标
----------------
旧的高频占比只看**前 65536 个采样**（约 1.5 秒）。输出开头的内容一变
（首块空白 / SOLA 预热 / 静音），占比就会从 7% 跳到 24% —— 那是**指标不稳**，
不是模型不稳。这里改成：全信号切帧 → 每帧算功率谱 → 求平均 → 再算比值。

用法：
    & "C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe" scripts\\analyze_reference_ab.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from voice_speaker_similarity import embed  # noqa: E402

OUT = Path(r"C:\AI\live-faceswap\outputs\voice_ab")
VOICE = Path(r"C:\AI\ai-avatar-live")
ORIG_REF = VOICE / "assets" / "ref_gongxiao.wav"
REFS = {
    "R0": ORIG_REF,
    "R1": Path(r"C:\AI\live-faceswap\assets\ref_gongxiao_clean_nonois.wav"),
    "R2": Path(r"C:\AI\live-faceswap\assets\ref_gongxiao_clean.wav"),
    "R3": Path(r"C:\AI\live-faceswap\assets\ref_gongxiao_seg_only.wav"),
}
GROUPS = ["R0_ref_orig", "R0b_ref_orig_repeat", "R1_ref_clean",
          "R2_ref_clean_dn", "R3_ref_seg_only"]


def env_of(x: np.ndarray, sr: int, hop_ms: float = 10.0, win_ms: float = 40.0):
    hop = int(sr * hop_ms / 1000)
    win = int(sr * win_ms / 1000)
    n = max(0, 1 + (len(x) - win) // hop)
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        seg = x[i * hop:i * hop + win]
        out[i] = float(np.sqrt(np.mean(seg ** 2)))
    return out


def best_lag_ms(a: np.ndarray, b: np.ndarray, max_ms: int = 3000):
    """互相关找延迟。**必须先取共同长度**，否则每个 lag 长度都对不上 → 0ms/-1.0。"""
    n = min(len(a), len(b))
    a = a[:n].astype(np.float64)
    b = b[:n].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    hop_ms = 10
    max_lag = int(max_ms / hop_ms)
    best_v, best_lag = -1.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa, bb = a[:n - lag], b[lag:]
        else:
            aa, bb = a[-lag:], b[:n + lag]
        if len(aa) < 50:
            continue
        den = np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12
        v = abs(float(np.dot(aa, bb))) / den
        if v > best_v:
            best_v, best_lag = v, lag
    return best_lag * hop_ms, best_v


def hf_ratio_full(x: np.ndarray, sr: int, n_fft: int = 2048,
                  hop: int = 1024, cut: float = 1000.0) -> float:
    """全信号分帧平均功率谱 → 高频（>cut）能量占比。稳，不受开头内容影响。"""
    if len(x) < n_fft:
        return 0.0
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(n_fft)[None, :]
    p = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return float(p[f > cut].sum() / max(p.sum(), 1e-12))


def main() -> int:
    in_wav = OUT / "input.wav"
    xi, sri = sf.read(str(in_wav), dtype="float32", always_2d=True)
    xi = xi.mean(axis=1)
    ei = env_of(xi, sri)
    e_in = embed(str(in_wav))
    e_refs = {k: embed(str(v)) for k, v in REFS.items() if v.exists()}

    rows = []
    for tag in GROUPS:
        wav = OUT / f"{tag}.wav"
        if not wav.exists():
            print("缺 %s，跳过" % wav.name)
            continue
        xo, sro = sf.read(str(wav), dtype="float32", always_2d=True)
        xo = xo.mean(axis=1)
        eo = env_of(xo, sro)
        lag_ms, corr = best_lag_ms(ei, eo)
        e_out = embed(str(wav))
        key = tag.split("_")[0].rstrip("b") if tag.startswith("R0b") else tag.split("_")[0]
        e_ref = e_refs.get(key)
        frms = env_of(xo, sro)
        row = {
            "组": tag,
            "时长s": round(len(xo) / sro, 2),
            "延迟ms": round(lag_ms, 1),
            "原话保持度": round(corr, 4),
            "音色相似度": round(float(np.dot(e_out, e_ref)), 4) if e_ref is not None else None,
            "说话人保持": round(float(np.dot(e_out, e_in)), 4),
            "峰值": round(float(np.max(np.abs(xo))), 4),
            "RMS": round(float(np.sqrt(np.mean(xo ** 2))), 5),
            "削波%": round(100 * float(np.mean(np.abs(xo) > 0.985)), 3),
            "高频占比%": round(100 * hf_ratio_full(xo, sro), 2),
            "输出底噪RMS": round(float(np.percentile(frms, 10)), 5),
        }
        rows.append(row)
        print("%-24s 延迟%6.1fms 保持度%.4f 音色%.4f 说话人%.4f 高频%6.2f%% 削波%.3f%%" % (
            tag, row["延迟ms"], row["原话保持度"], row["音色相似度"] or 0,
            row["说话人保持"], row["高频占比%"], row["削波%"]))

    print("\n输入参考：高频 %.2f%%  RMS %.5f" % (
        100 * hf_ratio_full(xi, sri), float(np.sqrt(np.mean(xi ** 2)))))
    (OUT / "reference_ab_stable.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("结果已写：", OUT / "reference_ab_stable.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
