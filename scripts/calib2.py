#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""calib2 — 通用模型契约校准（图片源 / 向量源都支持）

做法：用「目标自己的脸当源」重建目标脸，正确契约下人脸区域 MAE 最低。
输出 JSON 契约：{kind, target_norm, target_order, source_norm, source_order, out_order, face_mae}

用法: python calib2.py <model.onnx> [out_contract.json]
"""

from __future__ import annotations

import itertools
import json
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
yy, xx = np.mgrid[0:128, 0:128]
FACE_MASK = (((xx - 64) / 46.0) ** 2 + ((yy - 64) / 58.0) ** 2 <= 1.0)


def detect_lm(img):
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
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


def main():
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (MODELS / "inswapper_128.onnx")
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "outputs" / "contract.json")
    if not model_path.is_absolute():
        model_path = MODELS / model_path.name

    sess = ort.InferenceSession(
        str(model_path), providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    )
    ins = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in sess.get_inputs()}
    print("模型:", model_path.name, "输入:", ins)

    tgt = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))
    src = cv2.imread(str(ROOT / "assets" / "source_portrait.jpg"))
    tgt128, _ = align_face(tgt, detect_lm(tgt), size=128)
    src128, _ = align_face(src, detect_lm(src), size=128)
    tgt112, _ = align_face(tgt, detect_lm(tgt), size=112)

    # 判断 source 是图片还是向量
    src_dim = ins.get("source", [0])[-1]
    kind = "embedding" if src_dim == 512 else "image"

    es = None
    if kind == "embedding":
        es = ort.InferenceSession(
            str(MODELS / "buffalo_l" / "w600k_r50.onnx"), providers=["CPUExecutionProvider"]
        )

    def make_source(mode, order, l2):
        if kind == "embedding":
            x = prep(tgt112, mode, order)
            v = es.run(None, {es.get_inputs()[0].name: x})[0].reshape(1, -1).astype(np.float32)
            if l2:
                v = v / np.linalg.norm(v)
            return v
        return prep(tgt128, mode, order)

    results = []
    for tmode, torder, smode, sorder in itertools.product(
        ["pm1", "01", "m1std1"], ["bgr", "rgb"], ["pm1", "01", "m1std1"], ["bgr", "rgb"]
    ):
        if kind == "embedding":
            smode, sorder = "pm1", "bgr"  # 向量源与图像源的预处理解耦：图像源只需要能还原
        x = prep(tgt128, tmode, torder)
        s = make_source(smode, sorder, l2=True)
        raw = sess.run(None, {"target": x, "source": s})[0]
        out = np.transpose(raw[0], (1, 2, 0))
        for out_order in ("bgr", "rgb"):
            # 显示/比对时统一转成 BGR
            as_bgr = out[:, :, ::-1] if out_order == "rgb" else out
            mae = float(np.abs(as_bgr * 255 - tgt128.astype(float))[FACE_MASK].mean())
            results.append(
                dict(
                    kind=kind,
                    target_norm=tmode,
                    target_order=torder,
                    source_norm=smode,
                    source_order=sorder,
                    out_order=out_order,
                    face_mae=round(mae, 3),
                )
            )

    results.sort(key=lambda r: r["face_mae"])
    for r in results[:8]:
        print(
            f"MAE={r['face_mae']:6.2f}  target={r['target_norm']}/{r['target_order']}"
            f"  source={r['source_norm']}/{r['source_order']}  out={r['out_order']}"
        )
    best = results[0]
    print("\n最优契约:", json.dumps(best, ensure_ascii=False))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写入", out_json)


if __name__ == "__main__":
    main()
