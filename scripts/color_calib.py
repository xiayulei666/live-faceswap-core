#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""color_calib — 定死通道约定：目标图 BGR/RGB × 输出解释 BGR/RGB

判据改为人脸区域内的 MAE（背景是灰底，会把误差稀释掉，之前就是被这个坑了）。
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

from faceswap import align_face  # noqa: E402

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


src = cv2.imread(str(ROOT / "assets" / "source_portrait.jpg"))
tgt = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))
tgt128, _ = align_face(tgt, detect_lm(tgt), size=128)

# 人脸区域遮罩（居中椭圆），用于算区域内 MAE
yy, xx = np.mgrid[0:128, 0:128]
face_mask = (((xx - 64) / 46.0) ** 2 + ((yy - 64) / 58.0) ** 2 <= 1.0)

es = ort.InferenceSession(str(ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"), providers=["CPUExecutionProvider"])


def emb_of(img, order):
    a112, _ = align_face(img, detect_lm(img), size=112)
    x = a112.astype(np.float32) / 255.0
    if order == "rgb":
        x = x[:, :, ::-1]
    x = np.transpose(x, (2, 0, 1))[None]
    v = es.run(None, {es.get_inputs()[0].name: x})[0].reshape(1, -1).astype(np.float32)
    return v / np.linalg.norm(v)


sess = ort.InferenceSession(
    str(ROOT / "models" / "inswapper_128.onnx"),
    providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
)

panels = []
labels = []
for feed_order in ("bgr", "rgb"):
    x = tgt128.astype(np.float32) / 255.0
    if feed_order == "rgb":
        x = x[:, :, ::-1]
    x = np.transpose(x, (2, 0, 1))[None]
    for out_order in ("bgr", "rgb"):
        for emb_order in ("bgr", "rgb"):
            emb = emb_of(tgt, emb_order)  # 用目标自己的向量做重建校验
            raw = sess.run(None, {"target": x, "source": emb})[0]
            img = np.transpose(raw[0], (1, 2, 0))  # 模型原生通道序
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            if out_order == "bgr":
                # 模型输出当 BGR → 转成 RGB 显示
                disp = img[:, :, ::-1].copy()
                mae = float(np.abs(img.astype(float) - tgt128.astype(float))[face_mask].mean())
            else:
                # 模型输出当 RGB → 转成 BGR 显示
                disp = img.copy()
                mae = float(np.abs(img[:, :, ::-1].astype(float) - tgt128.astype(float))[face_mask].mean())
            tag = f"feed={feed_order} out={out_order} emb={emb_order}"
            print(f"{tag:36s} 脸部MAE={mae:6.2f}")
            panels.append(cv2.resize(disp, (200, 200)))
            labels.append(tag)

for i, p in enumerate(panels):
    cv2.putText(p, labels[i].split(" feed")[0].replace("out=", "o="), (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
grid = np.vstack([np.hstack(panels[i : i + 4]) for i in range(0, 8, 4)])
cv2.imwrite(str(OUT / "color_calib.png"), grid)
print("saved color_calib.png（按 feed 顺序分组：前 4 个 feed=bgr，后 4 个 feed=rgb）")
