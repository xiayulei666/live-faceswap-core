# -*- coding: utf-8 -*-
"""分析 ab_voice_quality.py 跑出来的 tap 文件（延迟 + 失真代理指标）。

两个延迟口径：
  · **时长差**：输出总时长 − 输入总时长 = 纯链路延迟（链路是实时推进的，
    输出比输入多出来的那一截就是延迟）。最准，不受内容影响。
  · **包络对齐**：输入/输出的包络互相关峰值位置（交叉验证用）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(r"C:\AI\live-faceswap\outputs\voice_ab")


def env_of(x: np.ndarray, sr: int, hop_ms: float = 10.0, win_ms: float = 40.0) -> np.ndarray:
    hop = int(sr * hop_ms / 1000)
    win = int(sr * win_ms / 1000)
    n = max(0, 1 + (len(x) - win) // hop)
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        seg = x[i * hop:i * hop + win]
        out[i] = float(np.sqrt(np.mean(seg ** 2)))
    return out


def align_lag_ms(a: np.ndarray, b: np.ndarray, max_ms: int = 4000) -> tuple[float, float]:
    """a=输入包络, b=输出包络。返回 (输出比输入晚多少 ms, 该处相关)。"""
    hop = 10.0
    max_lag = int(max_ms / hop)
    a = (a - a.mean()).astype(np.float64)
    b = (b - b.mean()).astype(np.float64)
    best_v, best_lag = -1.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa = a
            bb = b[lag:lag + len(a)]
        else:
            bb = b
            aa = a[-lag:-lag + len(b)]
        m = min(len(aa), len(bb))
        if m < 50:
            continue
        aa, bb = aa[:m], bb[:m]
        den = np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12
        v = abs(float(np.dot(aa, bb))) / den
        if v > best_v:
            best_v, best_lag = v, lag
    return best_lag * hop, best_v


def rtf_from_log(p: Path) -> float | None:
    raw = p.read_bytes().decode("utf-8", errors="replace")
    vals = []
    for line in raw.splitlines():
        if "RTF" in line:
            try:
                vals.append(float(line.split("RTF")[1].split()[0]))
            except Exception:  # noqa: BLE001
                pass
    if not vals:
        return None
    v = sorted(vals)
    return v[len(v) // 2]


def main() -> int:
    inp = OUT / "input.wav"
    xi, sri = sf.read(str(inp), dtype="float32", always_2d=True)
    xi = xi.mean(axis=1)
    ei = env_of(xi, sri)
    rows = []
    for wav in sorted(OUT.glob("*.wav")):
        if wav.name == "input.wav":
            continue
        xo, sro = sf.read(str(wav), dtype="float32", always_2d=True)
        xo = xo.mean(axis=1)
        eo = env_of(xo, sro)
        lag_ms, corr = align_lag_ms(ei, eo)
        dur_diff = (len(xo) - len(xi)) / sri * 1000.0

        def hf_ratio(x: np.ndarray) -> float:
            n = min(len(x), 1 << 16)
            X = np.abs(np.fft.rfft(x[:n]))
            f = np.fft.rfftfreq(n, 1.0 / sri)
            return float((X[f > 1000] ** 2).sum()) / (float((X ** 2).sum()) + 1e-12)

        clipped = float(np.mean(np.abs(xo) > 0.985))
        rows.append({
            "组": wav.stem,
            "时长差ms": round(dur_diff, 0),
            "包络对齐ms": round(lag_ms, 0),
            "原话保持度": round(corr, 4),
            "RTF": rtf_from_log(OUT / (wav.stem + ".log")),
            "削波%": round(clipped * 100, 3),
            "峰值": round(float(np.max(np.abs(xo))), 3),
            "RMS": round(float(np.sqrt(np.mean(xo ** 2))), 5),
            "高频占比%": round(hf_ratio(xo) * 100, 2),
            "输入高频占比%": round(hf_ratio(xi) * 100, 2),
        })
    keys = list(rows[0].keys())
    print(" | ".join(f"{k:>12}" for k in keys))
    for r in rows:
        print(" | ".join(f"{str(r[k]):>12}" for k in keys))
    (OUT / "analysis.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
