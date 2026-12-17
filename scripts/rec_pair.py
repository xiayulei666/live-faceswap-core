"""同时录两路：原始麦克风 + 变声输出（B1 母线）。

用途：变声链路跑着的时候，麦克风已经被链路占着，用 ffmpeg 命令行在
PowerShell 里传中文设备名会被拆词，所以改用 Python 的参数列表调用。

用法：
  python scripts\\rec_pair.py --seconds 15
  python scripts\\rec_pair.py --mic "耳机 (EDIFIER W820NB 双金标版)" --seconds 15
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

FFMPEG = r"C:\AI\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"
OUT_DIR = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", default="耳机 (EDIFIER W820NB 双金标版)")
    ap.add_argument("--bus", default="Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--tag", default="now")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mic_path = OUT_DIR / f"{args.tag}_mic.wav"
    bus_path = OUT_DIR / f"{args.tag}_b1.wav"

    def rec(src: str, dst: Path) -> subprocess.Popen:
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
               "-f", "dshow", "-i", f"audio={src}",
               "-t", str(args.seconds), "-ac", "1", "-ar", "48000",
               "-f", "wav", str(dst), "-y"]
        return subprocess.Popen(cmd, creationflags=subprocess.CREATE_NO_WINDOW)

    p1 = rec(args.mic, mic_path)
    p2 = rec(args.bus, bus_path)
    p1.wait()
    p2.wait()
    for p in (mic_path, bus_path):
        print(f"{'OK ' if p.exists() else 'FAIL '}{p}")


if __name__ == "__main__":
    main()
