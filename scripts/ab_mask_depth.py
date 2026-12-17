#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""掩码深度的对照实验：抖动的真正来源在哪。

同一段原声、同一套模型参数，只改一个变量，跑完量三件事：
  · 说话期间的输出空洞个数（听起来是"被切碎"）
  · 说话期间输出电平标准差（听起来是"抖"）
  · 安静期间输出电平（能不能听见环境声/凭空冒声）

三组：
  mask18  非人声帧压低 18 dB（现状）
  mask08  非人声帧压低 8 dB（包络连续）
  nocond  完全关掉输入整备（连判据都不过）

用法： .venv-rvc\\Scripts\\python.exe scripts\\ab_mask_depth.py <输入.wav>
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

VARIANTS = [
    ("mask18", ["--mask-depth-db", "-18"]),
    ("mask08", ["--mask-depth-db", "-8"]),
    ("nocond", ["--no-conditioning"]),
]


def run(tag: str, extra: list[str], src: Path) -> Path:
    out_wav = OUT / ("mask_%s.wav" % tag)
    cmd = [str(RPY), "-u", str(SEEDVC),
           "--voice", "gongxiao", "--registry", str(REG),
           "--input-wav", str(src),
           "--tap", str(out_wav), "--no-output",
           "--seed", "0", "--seconds", "30",
           "--block-time", "0.1", "--steps", "4", "--cfg", "0.3"] + extra
    print("[run] %s" % tag, flush=True)
    logf = OUT / ("mask_%s.log" % tag)
    with open(logf, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        print("   失败 rc=%s" % rc)
        for t in logf.read_text(encoding="utf-8", errors="ignore").splitlines()[-6:]:
            print("   ", t)
    return out_wav


def frames_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // 882
    fr = x[:n * 882].reshape(n, 882)
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)


def analyse(path: Path, src: Path) -> None:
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
    run = np.zeros(loud.size, dtype=int)
    c = 0
    for i in range(loud.size):
        c = c + 1 if loud[i] else 0
        run[i] = c
    speak = run >= 3
    idx = np.where(speak)[0]
    quiet = np.where(~loud & (sdb < floor + 4))[0]
    if idx.size == 0:
        return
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
    print("   说话段空洞 %2d 个   输出电平 中位 %.1f dB / 标准差 %.1f dB / 最低 %.1f dB"
          % (len(holes), np.median(seg), np.std(seg), seg.min()))
    print("   安静段输出电平 中位 %.1f dB（越小越干净）"
          % (np.median(qdb) if quiet.size else float("nan")))


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"C:\AI\ai-avatar-live\assets\paul_voice_raw.wav")
    print("输入：%s" % src)
    for tag, extra in VARIANTS:
        p = run(tag, extra, src)
        if p.exists():
            print("[%s]" % tag)
            analyse(p, src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
