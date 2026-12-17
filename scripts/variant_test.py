#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""variant_test — 对比 inswapper 的 source 身份向量不同喂法，产出并排对比图"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from faceswap import to_ort_input, to_arcface_input, align_face  # noqa: E402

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


src_img = cv2.imread(str(ROOT / "assets" / "source_portrait.jpg"))
tgt_img = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))

# ArcFace 原始 embedding（不归一化）
es = ort.InferenceSession(str(ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"), providers=["CPUExecutionProvider"])
a112, _ = align_face(src_img, detect_lm(src_img), size=112)
raw_emb = es.run(None, {es.get_inputs()[0].name: to_arcface_input(a112)})[0].reshape(1, -1).astype(np.float32)
print("raw emb norm =", float(np.linalg.norm(raw_emb)))

# 目标脸 128 对齐
t128, _ = align_face(tgt_img, detect_lm(tgt_img), size=128)
print("target128 mean/std =", round(float(t128.mean()), 1), round(float(t128.std()), 1))
cv2.imwrite(str(OUT / "v_target128.png"), t128)
x = to_ort_input(t128)

sess = ort.InferenceSession(
    str(ROOT / "models" / "inswapper_128.onnx"),
    providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
)


def render(emb, name):
    raw = sess.run(None, {"target": x, "source": emb})[0]
    img = np.clip(np.transpose(raw[0], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
    cv2.imwrite(str(OUT / f"v_{name}.png"), img)
    print(f"{name}: out mean={img.mean():.1f} std={img.std():.1f} 非黑占比={100*(img.sum(axis=2)>30).mean():.1f}%")
    return img


imgs = [
    render(raw_emb, "raw"),
    render(raw_emb / np.linalg.norm(raw_emb), "l2"),
]

# 原始模型输出 vs 不同 source 目标：验证是否真的受 source 影响
emb_other = raw_emb.copy()
emb_other[0, :10] += 0.5
imgs.append(render(emb_other, "raw_perturbed"))

panel = np.hstack([cv2.resize(i, (256, 256)) for i in imgs])
cv2.imwrite(str(OUT / "v_panel.png"), panel)
print("saved v_panel.png (raw | l2 | perturbed)")
