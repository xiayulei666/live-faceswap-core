#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sweep_identity — 扫描「源脸 → 512 维身份向量」的所有预处理变体，用人脸验证当判据

判据（客观、不靠眼睛）：
  cos(输出脸的身份向量, 源身份向量)  应该显著高于  cos(输出脸的身份向量, 目标原身份向量)
  得分 = 上面两项之差，越大越好。

变体：源脸对齐尺寸(112/128) × 归一化(pm1/01/m1std1) × 通道序(bgr/rgb) × 是否 L2 归一化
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

from faceswap import align_face  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

det = cv2.FaceDetectorYN.create(
    str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6, 0.3, 5000
)
es = ort.InferenceSession(str(MODELS / "buffalo_l" / "w600k_r50.onnx"), providers=["CPUExecutionProvider"])
ES_IN = es.get_inputs()[0].name
sess = ort.InferenceSession(
    str(MODELS / "inswapper_128.onnx"),
    providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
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


def prep(img_bgr, mode, order):
    x = img_bgr.astype(np.float32)
    if order == "rgb":
        x = x[:, :, ::-1]
    if mode == "pm1":
        x = x / 127.5 - 1.0
    elif mode == "01":
        x = x / 255.0
    elif mode == "m1std1":
        x = (x - 127.5) / 128.0
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])


def embed(face112, mode, order, l2):
    v = es.run(None, {ES_IN: prep(face112, mode, order)})[0].reshape(1, -1).astype(np.float32)
    if l2:
        v = v / np.linalg.norm(v)
    return v


src = cv2.imread(str(ROOT / "assets" / "source_portrait.jpg"))
tgt = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))
src112, _ = align_face(src, detect_lm(src), size=112)
src128, _ = align_face(src, detect_lm(src), size=128)
tgt128, _ = align_face(tgt, detect_lm(tgt), size=128)

# 打分用：输出脸按标准约定（112 对齐 + BGR/255 + L2）抽向量
def score_emb(img_bgr):
    a112, _ = align_face(img_bgr, detect_lm(img_bgr), size=112)
    return embed(a112, "01", "bgr", True).reshape(-1)


woman_ref = score_emb(src)
man_ref = score_emb(tgt)

x = prep(tgt128, "01", "bgr")
rows = []
for size, mode, order, l2 in itertools.product(
    [112, 128], ["pm1", "01", "m1std1"], ["bgr", "rgb"], [True, False]
):
    face = src112 if size == 112 else cv2.resize(src128, (112, 112), interpolation=cv2.INTER_AREA)
    emb = embed(face, mode, order, l2)
    raw = sess.run(None, {"target": x, "source": emb})[0]
    out = np.clip(np.transpose(raw[0], (1, 2, 0)) * 255, 0, 255).astype(np.uint8)
    o = score_emb(out)
    cw = float(np.dot(o, woman_ref.reshape(-1)))
    cm = float(np.dot(o, man_ref.reshape(-1)))
    rows.append((cw - cm, cw, cm, size, mode, order, l2, out))

rows.sort(key=lambda r: -r[0])
print(f"{'score':>7} {'cos_woman':>10} {'cos_man':>9}  变体")
for r in rows:
    print(f"{r[0]:7.3f} {r[1]:10.3f} {r[2]:9.3f}  size={r[3]} norm={r[4]} order={r[5]} l2={r[6]}")

best = rows[0]
print("\n最优:", f"size={best[3]} norm={best[4]} order={best[5]} l2={best[6]}  score={best[0]:.3f}")
cv2.imwrite(str(ROOT / "outputs" / "sweep_best_out.png"), best[7])
cv2.imwrite(
    str(ROOT / "outputs" / "sweep_best_pair.png"),
    np.hstack([cv2.resize(best[7], (256, 256)), cv2.resize(tgt128, (256, 256))]),
)
print("saved sweep_best_pair.png（左=换脸后，右=原目标）")
