#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""最终 A/B：**修复前的链路 vs 修复后的链路**，同一段真人原声。

两组只改「判据 + 门限 + 掩码 + 静音」这一整套（模型、块长、步数完全相同）：

  old = 修复前的行为：
      · 语音带 200~4000 Hz（旧的下限，浊音基频被排除）
      · 没有 flat / decay 判据（键盘声会被当成人声）
      · 音量门限固定 -65 dB（不看噪底 → 环境底噪被当成人声）
      · 块里 1 帧过就算有人声
      · 非人声时**不静音输出**（模型对着底噪编人声）
  new = 修复后（现在跑的这套）

产出两个 wav 给耳朵比。

用法： .venv-rvc\\Scripts\\python.exe scripts\\ab_final.py [输入.wav]
"""
from __future__ import annotations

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

OLD_ARGS = ["--voice-band-lo", "200", "--flat-max", "999",
            "--decay-min", "-999", "--min-voiced-frames", "1",
            "--no-mute-silence", "--gate-margin-db", "-200"]
NEW_ARGS = []


def run(tag: str, extra: list[str], src: Path) -> Path:
    out_wav = OUT / ("final_%s.wav" % tag)
    cmd = [str(RPY), "-u", str(SEEDVC),
           "--voice", "gongxiao", "--registry", str(REG),
           "--input-wav", str(src), "--tap", str(out_wav), "--no-output",
           "--seed", "0", "--seconds", "30",
           "--block-time", "0.1", "--steps", "4", "--cfg", "0.3"] + extra
    print("[run] %s" % tag, flush=True)
    logf = OUT / ("final_%s.log" % tag)
    t0 = time.time()
    with open(logf, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        print("   失败 rc=%s" % rc)
        for t in logf.read_text(encoding="utf-8", errors="ignore").splitlines()[-6:]:
            print("   ", t)
        return out_wav
    print("   用时 %.0f s" % (time.time() - t0))
    return out_wav


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"C:\AI\ai-avatar-live\assets\paul_voice_raw.wav")
    print("输入：%s" % src)
    paths = []
    for tag, extra in (("old", OLD_ARGS), ("new", NEW_ARGS)):
        p = run(tag, extra, src)
        paths.append((tag, p))
        print()
    for tag, p in paths:
        if p.exists():
            x, sr = sf.read(str(p), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            n = len(x) // 960
            fr = x[:n * 960].reshape(n, 960)
            db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
            print("%-4s 时长 %.1f s  输出电平 中位 %.1f dB  标准差 %.1f dB  最低 %.1f dB"
                  % (tag, len(x) / sr, np.median(db), np.std(db), db.min()))
            print("     听：%s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
