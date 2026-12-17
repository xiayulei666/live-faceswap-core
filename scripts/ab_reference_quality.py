# -*- coding: utf-8 -*-
"""参考音频预处理对「输出音质」的影响 A/B。

要回答的问题（2026-12-14 paul 反馈「变声后失真严重、听不清原意」）：
    引擎只用参考文件的**前 3 秒**做音色条件（seedvc_engine.py:224），
    而 gongxiao 的参考文件前 3 秒里有 32% 是静音（1.9~2.6s 整段）。
    换成「挑好的连续语音段 + 归一化」之后，输出会变好还是变坏？

三组只改**参考文件**，其它参数完全一致（= 生产默认档位 balanced：
fp16 / steps 6 / cfg 0.3 / block 0.12）：

    R0_ref_orig        参考 = 原文件（注册表里那个）
    R1_ref_clean       参考 = 选段 + 归一化（不降噪）
    R2_ref_clean_dn    参考 = 选段 + 谱减降噪 + 归一化

判定指标（全部在**最终输出 wav** 上量，不是中间量）：
    · 原话保持度   输出包络 vs 输入包络的相关（还听得清在说什么）
    · 音色相似度   CAMPPlus 嵌入余弦：输出 vs 参考（像不像目标音色）
    · 说话人保持   CAMPPlus 嵌入余弦：输出 vs 输入（身份有没有跑）
    · 高频占比 / 削波 / 峰值 / RMS

用法：
    & "C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe" scripts\\ab_reference_quality.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from voice_speaker_similarity import embed  # noqa: E402

ROOT = Path(r"C:\AI\live-faceswap")
VOICE = Path(r"C:\AI\ai-avatar-live")
RPY = VOICE / ".venv-rvc" / "Scripts" / "python.exe"
SEEDVC = VOICE / "scripts" / "seedvc_live.py"
REG = VOICE / "voices" / "voices.json"
OUT = ROOT / "outputs" / "voice_ab"

ORIG_REF = VOICE / "assets" / "ref_gongxiao.wav"
CLEAN_REF = ROOT / "assets" / "ref_gongxiao_clean_nonois.wav"
CLEAN_DN_REF = ROOT / "assets" / "ref_gongxiao_clean.wav"
CLEAN_NONORM_REF = ROOT / "assets" / "ref_gongxiao_seg_only.wav"

GROUPS = [
    ("R0_ref_orig", None),
    ("R0b_ref_orig_repeat", None),      # 同一组重复跑 → 验证固定种子后的可复现性
    ("R1_ref_clean", CLEAN_REF),
    ("R2_ref_clean_dn", CLEAN_DN_REF),
    ("R3_ref_seg_only", CLEAN_NONORM_REF),
]
PARAMS = ["--steps", "6", "--cfg", "0.3", "--block-time", "0.12", "--fp16"]
SECONDS = 12.0
VOICE_NAME = "gongxiao"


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
    """互相关找延迟。

    ⚠ 输入/输出包络长度常常不等（输出会多或少几帧），必须**先取共同长度**，
    否则每个 lag 的两段长度都对不上 → 全部被跳过 → 算出 0ms / -1.0
    （这个坑 2026-12-14 上午踩过一次，analyze_voice_ab.py 里已修过）。
    """
    n = min(len(a), len(b))
    a = a[:n].astype(np.float64)
    b = b[:n].astype(np.float64)
    hop = 10
    max_lag = int(max_ms / hop)
    a = a - a.mean()
    b = b - b.mean()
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
    return best_lag * hop, best_v


def hf_ratio(x: np.ndarray, sr: int) -> float:
    m = min(len(x), 1 << 16)
    X = np.abs(np.fft.rfft(x[:m]))
    f = np.fft.rfftfreq(m, 1.0 / sr)
    tot = float((X ** 2).sum()) + 1e-12
    return float((X[f > 1000] ** 2).sum()) / tot


def main() -> int:
    in_wav = OUT / "input.wav"
    if not in_wav.exists():
        print("缺测试输入，先跑 ab_voice_quality.py 生成", in_wav)
        return 2
    rows = []
    for tag, ref in GROUPS:
        out_wav = OUT / f"{tag}.wav"
        logf = OUT / f"{tag}.log"
        cmd = [str(RPY), "-u", str(SEEDVC),
               "--voice", VOICE_NAME, "--registry", str(REG),
               "--input-wav", str(in_wav),
               "--output", "Voicemeeter In 2",
               "--tap", str(out_wav),
               "--seconds", str(SECONDS)] + PARAMS
        if ref is not None:
            cmd += ["--reference", str(ref)]
        t0 = time.time()
        with open(logf, "wb") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                               cwd=str(VOICE), timeout=300)
        wall = time.time() - t0
        if not out_wav.exists():
            print("[%s] 失败 rc=%s" % (tag, p.returncode))
            rows.append({"tag": tag, "error": logf.read_text(encoding="utf-8", errors="replace")[-400:]})
            continue
        xi, sri = sf.read(str(in_wav), dtype="float32", always_2d=True)
        xi = xi.mean(axis=1)
        xo, sro = sf.read(str(out_wav), dtype="float32", always_2d=True)
        xo = xo.mean(axis=1)
        ei, eo = env_of(xi, sri), env_of(xo, sro)
        lag_ms, corr = best_lag_ms(ei, eo)
        # 说话人相似度
        e_out = embed(str(out_wav))
        e_in = embed(str(in_wav))
        e_ref = embed(str(ref or ORIG_REF))
        row = {
            "tag": tag,
            "参考": (str(ref) if ref else "注册表原文件"),
            "延迟ms": round(lag_ms, 1),
            "原话保持度": round(corr, 4),
            "音色相似度_输出vs参考": round(float(np.dot(e_out, e_ref)), 4),
            "说话人保持_输出vs输入": round(float(np.dot(e_out, e_in)), 4),
            "峰值": round(float(np.max(np.abs(xo))), 4),
            "RMS": round(float(np.sqrt(np.mean(xo ** 2))), 5),
            "削波%": round(100 * float(np.mean(np.abs(xo) > 0.985)), 3),
            "高频占比%": round(100 * hf_ratio(xo, sro), 2),
            "用时s": round(wall, 1),
        }
        rows.append(row)
        print("[%s] 延迟%6.1fms 保持度%.4f 音色相似度%.4f 说话人保持%.4f 高频%.2f%%" % (
            tag, row["延迟ms"], row["原话保持度"], row["音色相似度_输出vs参考"],
            row["说话人保持_输出vs输入"], row["高频占比%"]), flush=True)

    (OUT / "reference_ab.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n结果已写：", OUT / "reference_ab.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
