#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""calibrate — 自动校准 inswapper 的输入契约

思路（不靠猜）：用「目标脸自己的身份向量」去重建目标脸，正确契约下输出应最接近原图。
遍历：目标图归一化区间 × 通道顺序 × 身份向量是否 L2 归一化，按 MAE 选最优。
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from faceswap import align_face, to_arcface_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

det = cv2.FaceDetectorYN.create(
    str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6, 0.3, 5000
)


def detect_lm(img):
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    b = max(faces, key=lambda f: f[2] * f[3])
    return np.array(
        [[b[4], b[5]], [b[6], b[7]], [b[8], b[9]], [b[10], b[11]], [b[12], b[13]]],
        dtype=np.float32,
    )


def norm_img(img_bgr, mode, order):
    x = img_bgr.astype(np.float32)
    if order == "rgb":
        x = x[:, :, ::-1]
    if mode == "pm1":
        x = x / 127.5 - 1.0
    elif mode == "01":
        x = x / 255.0
    elif mode == "m1std1":
        x = (x - 127.5) / 128.0
    return np.transpose(x, (2, 0, 1))[None]


def arcface_emb(img, mode, order):
    """按指定归一化/通道顺序抽 ArcFace 512 维向量（返回 raw 与 L2 两种）。"""
    a112, _ = align_face(img, detect_lm(img), size=112)
    x = norm_img(a112, mode, order)
    s = ort.InferenceSession(
        str(ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"), providers=["CPUExecutionProvider"]
    )
    v = s.run(None, {s.get_inputs()[0].name: x})[0].reshape(1, -1).astype(np.float32)
    return v, v / np.linalg.norm(v)


src = cv2.imread(str(ROOT / "assets" / "source_portrait.jpg"))
tgt = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))
tgt128, _ = align_face(tgt, detect_lm(tgt), size=128)

sess = ort.InferenceSession(
    str(ROOT / "models" / "inswapper_128.onnx"),
    providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
)

rows = []
best = None
for tmode, torder in itertools.product(["pm1", "01", "m1std1"], ["bgr", "rgb"]):
    x = norm_img(tgt128, tmode, torder)
    for emode, eorder in itertools.product(["pm1", "01", "m1std1"], ["bgr", "rgb"]):
        raw, l2 = arcface_emb(tgt, emode, eorder)
        for ename, emb in (("raw", raw), ("l2", l2)):
            out = sess.run(None, {"target": x, "source": emb})[0]
            img = np.clip(np.transpose(out[0], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            mae = float(np.abs(img.astype(float) - tgt128.astype(float)).mean())
            dark = float((img.sum(axis=2) < 30).mean() * 100)
            rows.append((tmode, torder, emode, eorder, ename, mae, dark))
            tag = f"t={tmode}/{torder} e={emode}/{eorder}/{ename}"
            print(f"{tag:42s} MAE={mae:6.2f}  纯黑占比={dark:5.1f}%")
            if best is None or mae < best[0]:
                best = (mae, tag, img.copy())

print("\n最优:", best[1], "MAE =", round(best[0], 2))
cv2.imwrite(str(OUT / "calib_best.png"), best[2])
cv2.imwrite(str(OUT / "calib_best_target.png"), tgt128)
