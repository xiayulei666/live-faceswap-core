#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""trt_compare — TensorRT（fp16 / fp32）vs 纯 CUDA，输出质量与速度对比。

⚠ 已知：TensorRT 开 `trt_fp16_enable` 时，GFPGAN 里的 InstanceNorm
（ReduceSum 512×512×64）在 fp16 下**溢出** → 输出一片暗红（和 ONNX fp16 同根因）。
所以默认用 **fp32 模式**（TensorRT 仍然比 ORT CUDA EP 快很多）。

用法：
  python scripts\\trt_compare.py --frame outputs\\raw_cam.jpg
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
MODELS = ROOT / "models"
OUT = ROOT / "outputs"


def make_session(fp16: bool, cache_name: str):
    import onnxruntime as ort

    cache = ROOT / "logs" / cache_name
    cache.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    s = ort.InferenceSession(
        str(MODELS / "gfpgan_1.4.onnx"),
        sess_options=so,
        providers=[
            (
                "TensorrtExecutionProvider",
                {
                    "device_id": 0,
                    "trt_fp16_enable": fp16,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache),
                },
            ),
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ],
    )
    build_s = time.perf_counter() - t0
    return s, build_s


def run(s, crop512, weight=1.0):
    x = crop512[:, :, ::-1].astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])
    feeds = {"input": x}
    if "weight" in {i.name for i in s.get_inputs()}:
        feeds["weight"] = np.array([weight], dtype=np.float32)
    for _ in range(3):
        out = s.run(None, feeds)[0]
    n = 12
    t0 = time.perf_counter()
    for _ in range(n):
        out = s.run(None, feeds)[0]
    ms = (time.perf_counter() - t0) / n * 1000
    y = np.clip(out[0].transpose(1, 2, 0), -1, 1)
    y = ((y + 1) / 2 * 255.0).astype(np.uint8)[:, :, ::-1].copy()
    return y, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="outputs/raw_cam.jpg")
    ap.add_argument("--modes", default="cuda,trt32", help="cuda | trt16 | trt32，逗号分隔")
    args = ap.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    fp = Path(args.frame)
    if not fp.is_absolute():
        fp = ROOT / fp
    img = cv2.imread(str(fp))
    if img is None:
        print(f"读不出 {fp}")
        return 2

    sw = fs.FaceSwapper(ROOT / "assets" / "source_face_front.jpg", provider="cuda", verbose=False)
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)
    crop512, _ = fs.align_face(img, lm, fs.TEMPLATE_FFHQ_512, 512)

    results = {}
    out_cuda = None
    if "cuda" in modes:
        so_cuda = fs.FaceEnhancer(weight=1.0, verbose=False, provider="cuda")
        out_cuda, ms_cuda = run(so_cuda.session, crop512)
        results["CUDA fp32"] = (out_cuda, ms_cuda)
        print(f"CUDA fp32: {ms_cuda:.1f} ms/帧", flush=True)

    for mode, fp16, name in [("trt16", True, "TRT fp16"), ("trt32", False, "TRT fp32")]:
        if mode not in modes:
            continue
        try:
            s, build_s = make_session(fp16, f"trt_cache_{mode}")
            used = s.get_providers()[0]
            out, ms = run(s, crop512)
            results[name] = (out, ms)
            msg = f"{name}: {ms:.1f} ms/帧（建引擎 {build_s:.0f}s，provider={used}）"
            if out_cuda is not None:
                d = float(np.abs(out.astype(np.float32) - out_cuda.astype(np.float32)).mean())
                msg += f"  与 CUDA 的平均差 = {d:.2f}"
            print(msg, flush=True)
        except Exception as e:
            print(f"{name}: 失败 → {str(e)[:200]}", flush=True)

    tiles = []
    for name, (im, ms) in results.items():
        t = cv2.resize(im, (360, 360), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, f"{name} {ms:.0f}ms", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        tiles.append(t)
    if tiles:
        cv2.imwrite(str(OUT / "trt_compare.png"), np.hstack(tiles))
        print("写了 trt_compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
