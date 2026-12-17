#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""probe_inswapper — 在指定 provider 下跑一次 inswapper，打印输出统计

用法: python probe_inswapper.py cpu|cuda
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from faceswap import to_ort_input, to_arcface_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROV = sys.argv[1] if len(sys.argv) > 1 else "cpu"


def arcface_embed(img_path):
    """独立算一个 ArcFace 512 维身份向量（不依赖 FaceSwapper 类）。"""
    det = cv2.FaceDetectorYN.create(
        str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6, 0.3, 5000
    )
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    best = max(faces, key=lambda f: f[2] * f[3])
    lm = np.array(
        [[best[4], best[5]], [best[6], best[7]], [best[8], best[9]],
         [best[10], best[11]], [best[12], best[13]]], dtype=np.float32
    )
    tmpl = np.array(
        [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32
    )
    M, _ = cv2.estimateAffinePartial2D(tmpl.reshape(-1, 1, 2), lm.reshape(-1, 1, 2), method=cv2.LMEDS)
    aligned = cv2.warpAffine(img, M, (112, 112))
    x = to_arcface_input(aligned)
    sess = ort.InferenceSession(
        str(ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"), providers=["CPUExecutionProvider"]
    )
    name = sess.get_inputs()[0].name
    v = sess.run(None, {name: x})[0].reshape(-1).astype(np.float32)
    return v / np.linalg.norm(v), aligned, M


providers = ["CPUExecutionProvider"] if PROV == "cpu" else [("CUDAExecutionProvider", {"device_id": 0})]
sess = ort.InferenceSession(str(ROOT / "models" / "inswapper_128.onnx"), providers=providers)
print("providers:", sess.get_providers())

emb, aligned112, _ = arcface_embed(ROOT / "assets" / "source_portrait.jpg")
emb = emb[None, :].astype(np.float32)

# 目标脸：对齐到 128
det = cv2.FaceDetectorYN.create(
    str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6, 0.3, 5000
)
tgt = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))
h, w = tgt.shape[:2]
det.setInputSize((w, h))
_, faces = det.detect(tgt)
best = max(faces, key=lambda f: f[2] * f[3])
lm = np.array(
    [[best[4], best[5]], [best[6], best[7]], [best[8], best[9]],
     [best[10], best[11]], [best[12], best[13]]], dtype=np.float32
)
tmpl112 = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32
)
M112, _ = cv2.estimateAffinePartial2D(tmpl112.reshape(-1, 1, 2), lm.reshape(-1, 1, 2), method=cv2.LMEDS)
s = 128 / 112.0
M128 = M112 @ np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float64)
target128 = cv2.warpAffine(tgt, M128, (128, 128))

x = to_ort_input(target128)
out = sess.run(None, {"target": x, "source": emb})[0]
print(f"OUT stats: shape={out.shape} min={out.min():.4f} max={out.max():.4f} mean={out.mean():.4f} std={out.std():.4f}")
cv2.imwrite(str(ROOT / "outputs" / f"probe_out_{PROV}.png"),
            np.clip((out[0].transpose(1, 2, 0) + 1) * 127.5, 0, 255).astype(np.uint8)[:, :, ::-1])
cv2.imwrite(str(ROOT / "outputs" / f"probe_target_{PROV}.png"), target128)
cv2.imwrite(str(ROOT / "outputs" / f"probe_src112_{PROV}.png"), aligned112)
print("saved probe outputs")
