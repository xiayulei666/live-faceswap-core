#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_identity — 换源脸后，身份迁移到底成不成立？

怀疑点：用 source_face_clear.png（女性 AI 人像）当源脸时，换脸输出看着仍像本人
（outputs/diag_geometry.png 中间那张），说明「不协调」可能不是贴回几何问题，
而是身份压根没迁过来。

做法：对每个候选源脸，在同一张目标图上换脸，输出
  · cos(换脸后, 源身份)
  · cos(换脸后, 原目标身份)
  · 源脸检测到的 112 裁剪图（确认检到的是不是脸）
  · 换脸后的整帧图（肉眼看）
"""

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
ASSETS = ROOT / "assets"
OUT = ROOT / "outputs"

SOURCES = ["source_face_clear.png", "source_face_paul.jpg"]
TARGETS = ["target_portrait.jpg", "camera_frame.jpg"]


def main():
    # 先看两个源脸的原始 embedding 差多少（源脸之间彼此的相似度）
    print("=== 源脸彼此的 ArcFace 余弦（检测是否都落在人脸上）===")
    embs = {}
    for name in SOURCES:
        sw = fs.FaceSwapper(ASSETS / name, provider="cuda", verbose=False)
        e = sw.source_emb.reshape(-1)
        e = e / np.linalg.norm(e)
        embs[name] = e
        crop = sw.source_crop112
        cv2.imwrite(str(OUT / f"diag_src_{Path(name).stem}.png"), cv2.resize(crop, (224, 224)))
        print(f"{name}: embedding 范数={np.linalg.norm(sw.source_emb):.2f}，已存 112 裁剪图")
    if len(embs) == 2:
        a, b = list(embs.values())
        print(f"两个源脸彼此余弦 = {float(np.dot(a, b)):.4f}  （<0.3 说明确实是两个人）")

    print()
    for src_name in SOURCES:
        sw = fs.FaceSwapper(ASSETS / src_name, provider="cuda", verbose=False)
        for tgt_name in TARGETS:
            tgt_path = ASSETS / tgt_name
            if not tgt_path.exists():
                tgt_path = OUT / tgt_name
            if not tgt_path.exists():
                print(f"[skip] 找不到目标 {tgt_name}")
                continue
            img = cv2.imread(str(tgt_path))
            if img is None:
                print(f"[skip] 读不出 {tgt_path}")
                continue
            res = sw.identity_check(img)
            out, _ = sw.swap_frame(img)
            stem = f"ident_{Path(src_name).stem}__{Path(tgt_name).stem}"
            cv2.imwrite(str(OUT / f"{stem}.png"), out)
            if res is None:
                print(f"源={src_name} 目标={tgt_name}: 产物里检不出人脸 → {stem}.png")
                continue
            print(
                f"源={src_name} 目标={tgt_name}: "
                f"cos(换后,源)={res['cos_source']} cos(换后,原目标)={res['cos_target_orig']} "
                f"faces={res['faces']} → {stem}.png"
            )
    print("\n写完了 outputs/ident_*.png 和 diag_src_*.png")


if __name__ == "__main__":
    main()
