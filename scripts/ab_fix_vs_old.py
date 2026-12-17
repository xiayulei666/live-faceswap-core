#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""「修复前 vs 修复后」变声输出的最终产物对比（A/B）。

背景（2026-12-14）
------------------
paul 实听反馈三条：格格腾腾 / 冒出其他声音 / 延迟 5-10 秒。
根因拆成三条，前两条在**送进模型之前**的那一段：

  1) 整备器把「这 180ms 没人声」的块输出成**数字静音**（-400dB）
     → 扩散模型对着零会凭空编东西（实测日志 66% 的采样点 in=-400dB）
  2) 判据（200~4000Hz 语音带能量占比 > 0.5）在没降噪的信号上
     → 真话被误杀一半（实测有声帧占比中位数只有 0.577）

这个脚本做的是**端到端产物级**的 A/B：同一段真人原声 + 同一个参考音色，
只改「开不开输入降噪」这一个变量，其余全同，产出两段 wav 给耳朵比。

  A 组 fix_off.wav  = --no-denoise   （≈ 修复前：不降噪）
  B 组 fix_on.wav   = 默认            （修复后：谱减降噪 + 新判定 + 不再喂数字静音）

用法：
  C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\ab_fix_vs_old.py
"""
from __future__ import annotations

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
OUT = ROOT / "outputs" / "diag" / "audio"
OUT.mkdir(parents=True, exist_ok=True)

VOICE_NAME = "gongxiao"
# 输入：paul 真实麦克风采集（他的说话 + 环境底噪），不是合成素材
SRC = OUT / "now2_mic.wav"
SECONDS = 20.0


def rms_db(x: np.ndarray) -> float:
    v = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
    return 20.0 * np.log10(v + 1e-20)


def run(tag: str, extra: list[str]) -> Path:
    out_wav = OUT / ("fix_%s.wav" % tag)
    cmd = [str(RPY), "-u", str(SEEDVC),
           "--voice", VOICE_NAME, "--registry", str(REG),
           "--input-wav", str(SRC),
           "--tap", str(out_wav),
           "--no-output",
           "--seed", "0",
           "--seconds", str(SECONDS)] + extra
    print("[run] %s -> %s" % (tag, out_wav.name), flush=True)
    logf = OUT / ("fix_%s.log" % tag)
    with open(logf, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        print("[run] %s 失败 rc=%s，日志 %s" % (tag, rc, logf))
        tail = logf.read_text(encoding="utf-8", errors="ignore").splitlines()[-8:]
        for t in tail:
            print("   ", t)
    return out_wav


def report(path: Path) -> None:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    w = sr
    n = max(1, len(x) // w)
    lv = np.array([rms_db(x[i * w:(i + 1) * w]) for i in range(n)])
    print("    %-16s 整段 %6.1f dB   最安静 1s %6.1f dB   最响 1s %6.1f dB"
          % (path.name, rms_db(x), lv.min(), lv.max()))
    return lv


def main() -> int:
    if not SRC.exists():
        print("缺少输入：%s" % SRC)
        return 2

    print("输入：%s（paul 真实麦克风采集）" % SRC.name)
    a = run("off", ["--no-denoise"])
    b = run("on", [])
    print()
    if a.exists():
        report(a)
    if b.exists():
        report(b)
    print()
    print("听：%s" % a)
    print("听：%s" % b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
