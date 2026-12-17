#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""块长 / 步数 / 掩码深度的网格对照 —— 一次把「抖动」和「延迟」的取舍量出来。

paul 现在跑的是 "低延迟" 档：block 100 ms + steps 4。
假设：**「一个长音变成 啊.啊.啊.啊」是块长量化 + 扩散步数太少造成的**，
      不是判据造成的（判据那轮只把空洞从 7 个降到 5 个）。

每组量四个数：
  空洞个数 / 空洞总时长   → 听着"被切碎"的程度
  说话段输出电平标准差     → 听着"抖"的程度
  安静段输出电平           → 有没有凭空冒声（越小越干净）
  实测 RTF                → 换脸同时跑会不会积压

用法： .venv-rvc\\Scripts\\python.exe scripts\\ab_grid.py [输入.wav]
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

VOICE = Path(r"C:\AI\ai-avatar-live")
RPY = VOICE / ".venv-rvc" / "Scripts" / "python.exe"
SEEDVC = VOICE / "scripts" / "seedvc_live.py"
REG = VOICE / "voices" / "voices.json"
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")

GRID = [
    ("A_fast   b0.10 s4  m18", ["--block-time", "0.10", "--steps", "4", "--cfg", "0.3", "--mask-depth-db", "-18"]),
    ("B_bal   b0.12 s6  m18", ["--block-time", "0.12", "--steps", "6", "--cfg", "0.3", "--mask-depth-db", "-18"]),
    ("C_clear b0.18 s6  m18", ["--block-time", "0.18", "--steps", "6", "--cfg", "0.3", "--mask-depth-db", "-18"]),
    ("D_clear b0.18 s6  m08", ["--block-time", "0.18", "--steps", "6", "--cfg", "0.3", "--mask-depth-db", "-8"]),
    ("E_clear b0.18 s8  m08", ["--block-time", "0.18", "--steps", "8", "--cfg", "0.3", "--mask-depth-db", "-8"]),
]


def run(tag: str, extra: list[str], src: Path) -> Path:
    out_wav = OUT / ("grid_%s.wav" % re.sub(r"\W+", "_", tag))
    cmd = [str(RPY), "-u", str(SEEDVC),
           "--voice", "gongxiao", "--registry", str(REG),
           "--input-wav", str(src),
           "--tap", str(out_wav), "--no-output",
           "--seed", "0", "--seconds", "30"] + extra
    logf = OUT / ("grid_%s.log" % re.sub(r"\W+", "_", tag))
    t0 = time.time()
    with open(logf, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        print("  失败 rc=%s" % rc)
        return out_wav
    txt = logf.read_text(encoding="utf-8", errors="ignore")
    rtf = ""
    m = re.findall(r"RTF ([0-9.]+)", txt)
    if m:
        rtf = m[-1]
    print("  用时 %.0f s，链内实测 RTF %s" % (time.time() - t0, rtf))
    return out_wav


def frames_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // 882
    fr = x[:n * 882].reshape(n, 882)
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)


def analyse(path: Path, src: Path) -> str:
    x, _ = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    s, _ = sf.read(str(src), dtype="float32")
    if s.ndim > 1:
        s = s.mean(axis=1)
    db = frames_db(x)
    sdb = frames_db(s[:len(x)])
    floor = float(np.percentile(sdb, 10))
    loud = sdb > floor + 12.0
    run_ = np.zeros(loud.size, dtype=int)
    c = 0
    for i in range(loud.size):
        c = c + 1 if loud[i] else 0
        run_[i] = c
    idx = np.where(run_ >= 3)[0]
    quiet = np.where((sdb < floor + 4))[0]
    if idx.size == 0:
        return "无说话段"
    lo, hi = idx[0], min(len(db) - 1, idx[-1] + 10)
    seg = db[lo:hi]
    thr = float(np.percentile(seg, 95)) - 30.0
    gap = seg < thr
    holes, i = [], 0
    while i < gap.size:
        if gap[i]:
            j = i
            while j < gap.size and gap[j]:
                j += 1
            if (j - i) >= 2:
                holes.append(j - i)
            i = j
        else:
            i += 1
    qdb = db[quiet] if quiet.size else np.array([np.nan])
    return ("空洞 %3d 个 / %5.2f s   说话段电平 中位 %.1f 标准差 %.1f   安静段 %.1f dB"
            % (len(holes), sum(holes) * 0.02, np.median(seg), np.std(seg),
               np.median(qdb) if quiet.size else float("nan")))


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"C:\AI\ai-avatar-live\assets\paul_voice_raw.wav")
    print("输入：%s" % src)
    for tag, extra in GRID:
        p = run(tag, extra, src)
        if p.exists():
            print("%-26s %s" % (tag, analyse(p, src)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
