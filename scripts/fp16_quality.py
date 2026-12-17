#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fp16_quality — 用**真实人脸**比较 fp32 与 fp16 的增强质量。

随机噪声当输入测出来的差异没有意义（两个模型都在吐垃圾）。
这里用真实摄像头帧的 512 裁剪：
  · 输出并排图（人眼判）
  · PSNR / SSIM 之类的数值参考

用法：
  python scripts\\fp16_quality.py --target outputs\\bad_frame.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="outputs/bad_frame.jpg")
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
    if faces is None or len(faces) == 0:
        print("目标里检不出脸")
        return 3
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)
    crop512, _ = fs.align_face(img, lm, fs.TEMPLATE_FFHQ_512, 512)
    if crop512 is None:
        print("裁不出 512")
        return 3

    fp32 = fs.FaceEnhancer(weight=1.0, verbose=False, provider="cuda")
    out32 = fp32.enhance(crop512)

    # 切到 fp16 权重
    fp16_path = MODELS / "gfpgan_1.4_fp16.onnx"
    if not fp16_path.exists():
        print("先跑 make_fp16.py --convert")
        return 2
    fp32.session = _swap_session(fp32, fp16_path)
    out16 = fp32.enhance(crop512)

    d = np.abs(out32.astype(np.float32) - out16.astype(np.float32))
    mse = float((d ** 2).mean())
    psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))
    print(f"真实人脸上：平均绝对差 = {d.mean():.2f}（0-255 量纲）  PSNR = {psnr:.1f} dB")
    print(f"差异 > 8 的像素占比 = {(d.max(axis=2) > 8).mean() * 100:.2f}%")

    panel = np.hstack(
        [
            cv2.resize(crop512, (384, 384), interpolation=cv2.INTER_CUBIC),
            cv2.resize(out32, (384, 384), interpolation=cv2.INTER_CUBIC),
            cv2.resize(out16, (384, 384), interpolation=cv2.INTER_CUBIC),
            cv2.resize(cv2.convertScaleAbs(d, alpha=3.0), (384, 384), interpolation=cv2.INTER_CUBIC),
        ]
    )
    cv2.imwrite(str(OUT / "fp16_quality.png"), panel)
    print("写了 fp16_quality.png（输入 | fp32 | fp16 | 差异×3）")
    return 0


def _swap_session(enh, path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(
        str(path), sess_options=so,
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
    )
    enh.session = s
    enh.inputs = {i.name: i for i in s.get_inputs()}
    return s


if __name__ == "__main__":
    sys.exit(main())
