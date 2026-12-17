#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""「抖动」的客观指标：变声输出在说话段里出现多少个空洞。

抖动（"啊~~~" 变成 "啊.啊.啊.啊"）在信号上的表现是：
说话期间输出里出现**一串一串的低电平/静音段**（每段大约一个块长）。

这个脚本：
  1. 拿他的原声跑一遍变声（--tap 出链路原始输出）
  2. 在"输入确实是持续人声"的那些时间里，数输出里有几个空洞
  3. 输出空洞的个数、时长、以及输出电平的标准差

空洞判定：输出帧电平 < 最高帧电平 - 30 dB，且连续 >= 2 帧（40 ms）。

用法： .venv-rvc\\Scripts\\python.exe scripts\\measure_chop.py <输入.wav> <tag>
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

VOICE = Path(r"C:\AI\ai-avatar-live")
RPY = VOICE / ".venv-rvc" / "Scripts" / "python.exe"
SEEDVC = VOICE / "scripts" / "seedvc_live.py"
REG = VOICE / "voices" / "voices.json"
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
SR = 44100
BLOCK = 7938

# 两组判据参数（其余完全相同）
VARIANTS = [
    ("old", ["--voice-band-lo", "200", "--flat-max", "999", "--decay-min", "-999"]),
    ("new", []),
]


def run(tag: str, extra: list[str], src: Path) -> Path:
    out_wav = OUT / ("chop_%s.wav" % tag)
    cmd = [str(RPY), "-u", str(SEEDVC),
           "--voice", "gongxiao", "--registry", str(REG),
           "--input-wav", str(src),
           "--tap", str(out_wav), "--no-output",
           "--seed", "0", "--seconds", "30",
           "--block-time", "0.1", "--steps", "4", "--cfg", "0.3"] + extra
    print("[run] %s" % tag, flush=True)
    logf = OUT / ("chop_%s.log" % tag)
    with open(logf, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        print("   失败 rc=%s" % rc)
        for t in logf.read_text(encoding="utf-8", errors="ignore").splitlines()[-6:]:
            print("   ", t)
    return out_wav


def analyse(path: Path, src: Path) -> None:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    s, ssr = sf.read(str(src), dtype="float32")
    if s.ndim > 1:
        s = s.mean(axis=1)

    # 帧级（20 ms）
    n = len(x) // 882
    fr = x[:n * 882].reshape(n, 882)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    ns = min(len(s), len(x)) // 882
    sfr = s[:ns * 882].reshape(ns, 882)
    sdb = 10 * np.log10(np.mean(sfr ** 2, axis=1) + 1e-20)

    # "说话时间"：原声里持续高于噪底 12 dB 的段
    floor = float(np.percentile(sdb, 10))
    loud = sdb > floor + 12.0
    run = np.zeros(loud.size, dtype=int)
    c = 0
    for i in range(loud.size):
        c = c + 1 if loud[i] else 0
        run[i] = c
    speak = run >= 3          # 至少连续 60 ms
    # 扩展到整段（前后各留 200 ms hangover）
    idx = np.where(speak)[0]
    print("  原声说话时间 %.1f s / 共 %.1f s" % (speak.sum() * 0.02, len(sdb) * 0.02))
    if idx.size == 0:
        return

    thr = float(np.percentile(db[idx[:len(db)]], 95)) - 30.0
    gap = db < thr
    # 连续空洞段
    holes = []
    i = 0
    while i < gap.size:
        if gap[i]:
            j = i
            while j < gap.size and gap[j]:
                j += 1
            if (j - i) >= 2:
                holes.append((i, j))
            i = j
        else:
            i += 1
    speech_holes = [(a, b) for a, b in holes
                    if a < len(speak) and speak[min(a, len(speak) - 1)]]
    dur = sum(b - a for a, b in speech_holes) * 0.02
    print("  说话期间空洞 %d 个，共 %.2f s（占说话时间 %.0f%%）"
          % (len(speech_holes), dur, 100.0 * dur / max(1e-9, speak.sum() * 0.02)))
    seg = db[idx[0]:min(len(db), idx[-1] + 10)]
    if seg.size:
        print("  说话期间输出电平：中位 %.1f dB，标准差 %.1f dB，最低 %.1f dB"
              % (np.median(seg), np.std(seg), seg.min()))


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "now2_mic.wav"
    if not src.exists():
        print("缺输入 %s" % src)
        return 2
    for tag, extra in VARIANTS:
        p = run(tag, extra, src)
        if p.exists():
            print("[%s]" % tag)
            analyse(p, src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
