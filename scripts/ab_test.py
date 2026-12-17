#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ab_test — 二维排查：关键点顺序(A/B) × 是否做 buff2fs 投影 → 看身份迁移是否成立"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

ORDER_A = [[4, 5], [6, 7], [8, 9], [10, 11], [12, 13]]   # YuNet 原序：图像右眼 → 模板第1点
ORDER_B = [[6, 7], [4, 5], [8, 9], [12, 13], [10, 11]]   # 翻转：图像左眼 → 模板第1点


def lm(row, order):
    return np.array([[row[a], row[b]] for a, b in order], dtype=np.float32)


sw = fs.FaceSwapper(ROOT / "assets" / "source_portrait.jpg", provider="cuda")
src = cv2.imread(str(ROOT / "assets" / "source_portrait.jpg"))
tgt = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))

det = sw.detector


def first_face(img, order, template, size):
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    best = max(faces, key=lambda f: f[2] * f[3])
    return fs.align_face(img, lm(best, order), template, size)[0]


def cos(a, b):
    a = a.reshape(-1) / np.linalg.norm(a)
    b = b.reshape(-1) / np.linalg.norm(b)
    return float(np.dot(a, b))


for name, order in (("A(原序)", ORDER_A), ("B(翻转)", ORDER_B)):
    src112 = first_face(src, order, fs.TEMPLATE_ARC_112_V2, 112)
    tgt112 = first_face(tgt, order, fs.TEMPLATE_ARC_112_V2, 112)
    e_src = sw.embed(src112)
    e_tgt = sw.embed(tgt112)
    for proj_name, emb in (
        ("原始向量", e_src),
        ("投影后", sw.project_embedding(e_src)),
    ):
        crop128 = first_face(tgt, order, fs.TEMPLATE_ARC_128, 128)
        raw = sw.session.run(None, {"target": fs.to_inswapper_input(crop128), "source": emb})[0]
        out = fs.from_inswapper_output(raw)
        e_out = sw.embed(cv2.resize(out, (112, 112), interpolation=cv2.INTER_AREA))
        print(
            f"顺序={name} 源向量={proj_name:6s} | "
            f"cos(输出,源)={cos(e_out, e_src):+.3f}  cos(输出,原目标)={cos(e_out, e_tgt):+.3f}"
        )
        cv2.imwrite(str(OUT / f"ab_{name}_{proj_name}.png"), cv2.resize(out, (256, 256)))
