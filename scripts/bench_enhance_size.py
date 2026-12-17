#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bench_enhance_size — GFPGAN 的输入尺寸能不能小于 512？

背景：增强路径（512×512 GFPGAN）单帧约 35 ms，是整条链路最大的开销。
GFPGAN 的主干是全卷积 UNet，理论上能吃别的尺寸（8 的倍数）。
取景不变、只降分辨率 → 理论上能省时间。

做法：同一张真实人脸裁剪，分别按 512 / 384 / 256 喂给 GFPGAN，
  · 计时
  · 存并排图（人眼看画质）
  · 算与 512 输出的 PSNR（越大越接近）

用法：
  python scripts\\bench_enhance_size.py --target outputs\\bad_frame.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="outputs/bad_frame.jpg")
    ap.add_argument("--sizes", default="512,384,256")
    args = ap.parse_args()

    tp = Path(args.target)
    if not tp.is_absolute():
        tp = ROOT / tp
    img = cv2.imread(str(tp))
    if img is None:
        print(f"读不出 {tp}")
        return 2

    sw = fs.FaceSwapper(ROOT / "assets" / "source_face_clear.png", provider="cuda", verbose=False)
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)

    enh = fs.FaceEnhancer(weight=1.0, verbose=False, provider="cuda")
    results = {}
    for size in [int(s) for s in args.sizes.split(",")]:
        crop, _ = fs.align_face(img, lm, fs.TEMPLATE_FFHQ_512, size)
        if crop is None:
            print(f"{size}: 裁剪失败")
            continue
        # GFPGAN 内部按固定 512 归一化，这里按实际尺寸喂
        x = crop[:, :, ::-1].astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])
        feeds = {"input": x}
        if "weight" in enh.inputs:
            feeds["weight"] = np.array([enh.weight], dtype=np.float32)
        try:
            for _ in range(3):
                out = enh.session.run(None, feeds)[0]
            n = 10
            t0 = time.perf_counter()
            for _ in range(n):
                out = enh.session.run(None, feeds)[0]
            ms = (time.perf_counter() - t0) / n * 1000
        except Exception as e:
            print(f"{size}: 推理失败 → {str(e)[:200]}")
            continue
        y = np.clip(out[0].transpose(1, 2, 0), -1, 1)
        y = ((y + 1) / 2 * 255.0).astype(np.uint8)[:, :, ::-1].copy()
        results[size] = (y, ms)
        print(f"{size:4d}: {ms:6.1f} ms/帧  输出尺寸 {y.shape[1]}x{y.shape[0]}")

    if not results:
        return 3
    ref = results.get(512)
    tiles = []
    for size, (img_out, ms) in sorted(results.items(), reverse=True):
        if ref is not None:
            a = ref[0].astype(np.float32)
            b2 = img_out.astype(np.float32)
            if a.shape == b2.shape:
                mse = float(((a - b2) ** 2).mean())
                psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))
            else:
                psnr = float("nan")
            print(f"  {size} vs 512: PSNR={psnr:.1f} dB  提速={ref[1]/ms:.2f}×")
        t = cv2.resize(img_out, (320, 320), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, f"{size} {ms:.0f}ms", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    cv2.imwrite(str(OUT / "enhance_sizes.png"), np.hstack(tiles))
    print("写了 enhance_sizes.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
