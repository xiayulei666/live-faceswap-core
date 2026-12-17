"""把「变声输入」和「变声输出」按时间对齐，回答一个问题：
   输出里的那些突发音块，到底是**模型从输入的杂音里编出来的**，还是输入本来就有？

为什么要这么验：
  Seed-VC 是扩散模型，输入里哪怕只有一个很小的瞬态（键盘声、鼠标声、
  耳机麦的底噪脉冲），模型也会**当成语音**合成出来 → 听感上就是
  「突然冒出别的声音」「一截一截的」。
  只看输出无法区分「模型幻觉」和「输入本来就有」，
  必须把两路按时间戳对齐，看突发的位置是否一一对应。

用法：
    python scripts\\align_in_vs_out.py --in headset_20s.wav --out converted_20s.wav
"""
from __future__ import annotations

import argparse
import sys
import wave

import numpy as np


def load(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def frames(x: np.ndarray, sr: int, ms: float) -> np.ndarray:
    fl = max(1, int(sr * ms / 1000))
    nf = len(x) // fl
    return np.sqrt((x[: nf * fl].reshape(nf, fl) ** 2).mean(axis=1) + 1e-12)


def segments(db: np.ndarray, floor_db: float, ms: float) -> list[tuple[float, float, float]]:
    """返回 [(起始秒, 结束秒, 峰值dB)]。"""
    hot = db > floor_db
    out = []
    i = 0
    while i < len(hot):
        if hot[i]:
            j = i
            while j < len(hot) and hot[j]:
                j += 1
            out.append((i * ms / 1000, j * ms / 1000, float(db[i:j].max())))
            i = j
        else:
            i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--frame-ms", type=float, default=10.0)
    ap.add_argument("--floor-db", type=float, default=-45.0)
    args = ap.parse_args()

    xi, sri = load(args.inp)
    xo, sro = load(args.outp)
    if sri != sro:
        print(f"采样率不同（{sri} vs {sro}），无法直接对齐")
        return 2

    di = 20 * np.log10(frames(xi, sri, args.frame_ms) + 1e-9)
    do = 20 * np.log10(frames(xo, sro, args.frame_ms) + 1e-9)

    si = segments(di, args.floor_db, args.frame_ms)
    so = segments(do, args.floor_db, args.frame_ms)

    print(f"输入 {args.inp}: 峰值 {di.max():.1f} dBFS, 底噪 {np.percentile(di, 20):.1f} dBFS, "
          f"有声段 {len(si)}")
    print(f"输出 {args.outp}: 峰值 {do.max():.1f} dBFS, 底噪 {np.percentile(do, 20):.1f} dBFS, "
          f"有声段 {len(so)}")
    print()

    # 输出突发段 → 输入在该时刻的电平
    print("输出每一段突发，对应时刻的输入电平（判断是不是模型幻觉出来的）：")
    matched = 0
    for (t0, t1, pk) in so:
        i0 = int(t0 * 1000 / args.frame_ms)
        i1 = max(i0 + 1, int(t1 * 1000 / args.frame_ms))
        seg_in = di[i0:i1]
        pre = di[max(0, i0 - 5):i0]          # 突发前 50ms
        in_pk = float(seg_in.max())
        pre_pk = float(pre.max()) if len(pre) else -99.0
        tag = ""
        if in_pk > args.floor_db:
            matched += 1
            tag = "← 输入同期有声音（真实语音）"
        else:
            tag = "← 输入同期是静音/底噪（模型自己编出来的）"
        print(f"  输出 {t0:6.2f}-{t1:6.2f}s 峰值 {pk:6.1f} dB | "
              f"输入同期峰值 {in_pk:6.1f} dB（突发前 {pre_pk:6.1f}） {tag}")

    print()
    print(f"结论：{len(so)} 段输出突发里，{matched} 段在输入中有对应声音，"
          f"{len(so) - matched} 段是**输入没有、模型自己生成的**。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
