#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""debug_swap — 定位换脸为什么没生效（产物级排查，不猜）"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from faceswap import FaceSwapper, to_ort_input, from_ort_output, to_arcface_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

src_img = cv2.imread(str(ROOT / "assets" / "source_portrait.jpg"))
tgt_img = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))

sw = FaceSwapper(ROOT / "assets" / "source_portrait.jpg", provider="cuda")

# 1) 源脸与目标脸的身份向量差异
tgt_face112, _ = sw._detect_first(tgt_img, size=112)
tgt_emb = sw.embed(tgt_face112)
cos = float(np.dot(sw.source_emb.reshape(-1), tgt_emb.reshape(-1)))
print(f"[1] 源/目标 embedding 余弦相似度 = {cos:.4f}（越低说明确实是两个不同的人）")
print(f"    源 emb 前 6 值: {np.round(sw.source_emb.reshape(-1)[:6], 4)}")
print(f"    源 emb 统计: min={sw.source_emb.min():.3f} max={sw.source_emb.max():.3f}")

# 2) 模型原始输出 vs 目标脸输入
tgt_face128, _ = sw._detect_first(tgt_img, size=128)
x = to_ort_input(tgt_face128)
raw = sw.session.run(None, {"target": x, "source": sw.source_emb})[0]
out = from_ort_output(raw)
cv2.imwrite(str(OUT / "debug_model_output.png"), out)
cv2.imwrite(str(OUT / "debug_target_crop.png"), tgt_face128)
print(f"[2] 模型输出 shape={out.shape}，与目标脸的 MAE={np.abs(out.astype(float) - tgt_face128.astype(float)).mean():.2f}")

# 3) 换掉 embedding 的几种可能：raw / 反归一化 / 目标自己的 embedding
raw_emb = sw.embed_session.run(
    None, {sw.embed_in: to_arcface_input(sw._detect_first(cv2.imread(str(ROOT / "assets" / "source_portrait.jpg")), size=112)[0])}
)[0].reshape(1, -1).astype(np.float32)
variants = {
    "L2归一化(当前)": sw.source_emb,
    "未归一化": raw_emb,
    "目标自己的向量": tgt_emb,
}
for name, emb in variants.items():
    if emb is None:
        continue
    r = sw.session.run(None, {"target": x, "source": emb})[0]
    o = from_ort_output(r)
    mae = np.abs(o.astype(float) - tgt_face128.astype(float)).mean()
    print(f"[3] {name}: 与目标脸 MAE={mae:.2f}  (MAE 越大说明脸真的被改了)")
    cv2.imwrite(str(OUT / f"debug_variant_{name}.png"), o)

# 4) 对比：整帧 swap 结果 vs 原图，量化到底改了没有
swapped, n = sw.swap_frame(tgt_img)
cv2.imwrite(str(OUT / "debug_full_frame.jpg"), swapped)
diff = np.abs(swapped.astype(float) - tgt_img.astype(float)).mean(axis=2)
print(f"[4] 整帧与原图 MAE={diff.mean():.2f}，变化像素占比(>10)={100*(diff > 10).mean():.2f}%")
ys, xs = np.where(diff > 10)
if len(xs):
    print(f"    变化区域 bbox: x[{xs.min()}:{xs.max()}] y[{ys.min()}:{ys.max()}]")
