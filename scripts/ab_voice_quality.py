# -*- coding: utf-8 -*-
"""变声链路的**客观** A/B：音质代理指标 + 链路延迟。

为什么要有这个（2026-12-14 上午 paul 反馈「变声后听不清原意、延迟差不多 2 秒」）：
主观好不好听要人耳判；但**延迟**和**失真程度**是可以量的，量出来才知道该改哪个参数，
不用靠猜。本脚本做的是：

  1. 用一段真人语音（变声项目自己的参考音频）当输入，**旁路**跑一条 Seed-VC 链
     （--input-wav 喂文件，不占麦克风；--tap 直接拿链路原始输出，不经过声卡/Voicemeeter）
     → 量的就是**纯链路**的延迟与音质，不受设备缓冲干扰，也不影响 paul 正在用的那条链。
  2. 多个参数组各跑一遍，对比：
       · 延迟（输入/输出包络互相关的峰值位置）
       · 原话保持度（包络相关：越高说明「还听得清在说什么」）
       · 削波比例 / 峰值 / RMS（有没有被压爆）
       · 高频占比（有没有变成噪声）

用法：
    & "C:\\AI\\live-faceswap\\.venv\\Scripts\\python.exe" scripts\\ab_voice_quality.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(r"C:\AI\live-faceswap")
VOICE = Path(r"C:\AI\ai-avatar-live")
RPY = VOICE / ".venv-rvc" / "Scripts" / "python.exe"
SEEDVC = VOICE / "scripts" / "seedvc_live.py"
REG = VOICE / "voices" / "voices.json"
OUT = ROOT / "outputs" / "voice_ab"
OUT.mkdir(parents=True, exist_ok=True)

# 参数组：(名字, 额外命令行)
GROUPS = [
    ("A_baseline_fp32_s6", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.18"]),
    ("B_fp16_s6", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.18", "--fp16"]),
    ("C_fp16_s10_cfg05", ["--steps", "10", "--cfg", "0.5", "--block-time", "0.18", "--fp16"]),
    ("D_fp16_s6_block012", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.12", "--fp16"]),
    ("E_fp16_s8_block024", ["--steps", "8", "--cfg", "0.4", "--block-time", "0.24", "--fp16"]),
    ("F_fp32_s6_block012", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.12"]),
    ("G_fp16_s4_block010", ["--steps", "4", "--cfg", "0.3", "--block-time", "0.10", "--fp16"]),
    ("H_fp32_s6_block010", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.10"]),
]

SECONDS = 12.0
VOICE_NAME = "gongxiao"


def make_input() -> Path:
    """从变声项目的参考音频里截一段当测试输入（真人语音）。"""
    src = VOICE / "voices" / "references" / "paul_own.wav"
    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    need = int(SECONDS * sr)
    if len(x) < need:
        x = np.tile(x, int(np.ceil(need / len(x))))
    seg = x[:need]
    p = OUT / "input.wav"
    sf.write(str(p), seg, sr)
    return p


def env_of(x: np.ndarray, sr: int, hop_ms: float = 10.0, win_ms: float = 40.0):
    hop = int(sr * hop_ms / 1000)
    win = int(sr * win_ms / 1000)
    n = max(0, 1 + (len(x) - win) // hop)
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        seg = x[i * hop:i * hop + win]
        out[i] = float(np.sqrt(np.mean(seg ** 2)))
    return out


def best_lag_ms(a: np.ndarray, b: np.ndarray, sr: int, max_ms: int = 3000) -> tuple[float, float]:
    """a=输入包络, b=输出包络 → 返回 (最佳延迟 ms, 该处的相关)。

    正值 = 输出比输入晚（正常）。
    """
    hop = int(sr * 0.01)
    max_lag = int(max_ms / 10)
    a = (a - a.mean()).astype(np.float64)
    b = (b - b.mean()).astype(np.float64)
    best_v, best_lag = -1.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa, bb = a[:len(a) - lag] if lag else a, b[lag:]
        else:
            aa, bb = a[-lag:], b[:len(b) + lag]
        if len(aa) < 50 or len(aa) != len(bb):
            continue
        den = np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12
        v = abs(float(np.dot(aa, bb))) / den
        if v > best_v:
            best_v, best_lag = v, lag
    return best_lag * 10.0, best_v


def analyze(tag: str, in_wav: Path, out_wav: Path, log: str) -> dict:
    xi, sri = sf.read(str(in_wav), dtype="float32", always_2d=True)
    xi = xi.mean(axis=1)
    xo, sro = sf.read(str(out_wav), dtype="float32", always_2d=True)
    xo = xo.mean(axis=1)
    ei, eo = env_of(xi, sri), env_of(xo, sro)
    lag_ms, corr = best_lag_ms(ei, eo, sri)
    clipped = float(np.mean(np.abs(xo) > 0.985))
    # 高频占比（1kHz 以上 / 总能量）——变糊/变噪的代理
    def hf_ratio(x: np.ndarray) -> float:
        X = np.abs(np.fft.rfft(x[:min(len(x), 1 << 16)]))
        f = np.fft.rfftfreq(min(len(x), 1 << 16), 1.0 / sri)
        tot = float((X ** 2).sum()) + 1e-12
        return float((X[f > 1000] ** 2).sum()) / tot
    # 静音段噪声底（输入最安静的 10% 段 vs 输出对应段）
    q = np.quantile(ei, 0.1)
    sil_in = float(ei[q <= ei].mean())
    sil_out = float(np.interp(np.linspace(0, 1, len(eo)), np.linspace(0, 1, len(ei)), ei).mean())
    res = {
        "tag": tag,
        "out_seconds": round(len(xo) / sro, 2),
        "delay_ms": round(lag_ms, 1),
        "envelope_corr": round(corr, 4),
        "clipped_pct": round(clipped * 100, 3),
        "peak": round(float(np.max(np.abs(xo))) if len(xo) else 0.0, 4),
        "rms": round(float(np.sqrt(np.mean(xo ** 2))) if len(xo) else 0.0, 5),
        "hf_ratio_out": round(hf_ratio(xo), 4) if len(xo) else None,
        "hf_ratio_in": round(hf_ratio(xi), 4),
        "silence_floor_in": round(sil_in, 5),
    }
    # 从日志里抠 RTF / 推理耗时
    rtf = []
    for line in log.splitlines():
        if "RTF" in line:
            try:
                rtf.append(float(line.split("RTF")[1].split()[0]))
            except Exception:  # noqa: BLE001
                pass
    if rtf:
        res["rtf_median"] = round(statistics_med(rtf), 3)
        res["rtf_max"] = round(max(rtf), 3)
    return res


def statistics_med(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def main() -> int:
    if not RPY.exists():
        print("找不到变声项目的解释器：", RPY)
        return 2
    in_wav = make_input()
    rows = []
    for tag, extra in GROUPS:
        out_wav = OUT / f"{tag}.wav"
        logf = OUT / f"{tag}.log"
        cmd = [str(RPY), "-u", str(SEEDVC),
               "--voice", VOICE_NAME, "--registry", str(REG),
               "--input-wav", str(in_wav),
               "--output", "Voicemeeter In 2",      # 旁路线，不碰 B1
               "--tap", str(out_wav),
               "--seconds", str(SECONDS)]
        cmd += extra
        t0 = time.time()
        with open(logf, "wb") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                               cwd=str(VOICE), timeout=300)
        wall = time.time() - t0
        log = logf.read_text(encoding="utf-8", errors="replace")
        if not out_wav.exists():
            rows.append({"tag": tag, "error": "没有产出 tap 文件", "rc": p.returncode,
                         "log_tail": log[-300:]})
            print(f"[{tag}] 失败 rc={p.returncode}")
            continue
        row = analyze(tag, in_wav, out_wav, log)
        row["wall_sec"] = round(wall, 1)
        row["rc"] = p.returncode
        rows.append(row)
        print(f"[{tag}] 延迟 {row.get('delay_ms')}ms  相关 {row.get('envelope_corr')}  "
              f"RTF {row.get('rtf_median')}  削波 {row.get('clipped_pct')}%  "
              f"用时 {row['wall_sec']}s", flush=True)
    (OUT / "result.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print("\n结果已写：", OUT / "result.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
