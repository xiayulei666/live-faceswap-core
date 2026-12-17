#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_neck —— 定位「脸和衣服位置混乱」到底发生在哪一步（只诊断，不改产物）。

问题现象（paul 截图）：换脸后脸的下颌/脖子区域把白衬衫领子搞乱了，
看起来脸和衣服的前后关系错乱。

本脚本对**同一张原图**分步跑管线，把每一步的中间结果都导出来对照：

  0 原图
  1 inswapper 的 128 裁剪（贴回之前）        ← 看生成模型在框内把领子画成了什么
  2 inswapper 贴回后（无肤色对齐、无增强）
  3 + 肤色对齐后
  4 + GFPGAN 增强后（= 当前产品路径）
  5 ffhq_512 取景的原裁剪 vs 增强后的 512    ← 看 GFPGAN 把脖子/领子改成什么了

用法：
  python scripts\\diag_neck.py --target outputs\\raw_cam.jpg
"""

from __future__ import annotations

import argparse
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


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def hstack_same_h(items, pad_color=(20, 20, 20)):
    """把若干图按高度对齐横排。"""
    h = min(i.shape[0] for i in items)
    resized = []
    for im in items:
        s = h / im.shape[0]
        r = cv2.resize(im, (max(1, int(im.shape[1] * s)), h))
        resized.append(r)
    w = sum(i.shape[1] for i in resized)
    canvas = np.full((h, w, 3), pad_color, np.uint8)
    x = 0
    for r in resized:
        canvas[:, x:x + r.shape[1]] = r
        x += r.shape[1]
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="outputs/raw_cam.jpg")
    ap.add_argument("--source", default="assets/source_face_front.jpg")
    args = ap.parse_args()

    tgt_path = ROOT / args.target
    img = cv2.imread(str(tgt_path))
    if img is None:
        print(f"读不出 {tgt_path}")
        return 2

    sw = fs.FaceSwapper(ROOT / args.source, provider="cuda", enhance=True,
                        tone_match=True, source_tone_norm=True,
                        enhance_blend=0.7, mask_blur=0.3)

    # 找脸
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        print("这张图里检不出人脸")
        return 3
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)

    # ── 第 1 步：inswapper（贴回之前） ──
    crop128, M = fs.align_face(img, lm, fs.TEMPLATE_ARC_128, fs.FACE_SIZE)
    raw = sw.session.run(None, {"target": fs.to_inswapper_input(crop128),
                                "source": sw.source_input})[0]
    swapped = fs.from_inswapper_output(raw)

    # ── 第 2 步：贴回（无肤色、无增强） ──
    mask128 = fs.create_box_mask(fs.FACE_SIZE, sw.mask_blur)
    stage2 = fs.paste_back(img, swapped, mask128, M)

    # ── 第 3 步：+ 肤色对齐 ──
    delta = fs.compute_tone_delta(swapped, crop128, fs.TEMPLATE_ARC_128)
    swapped_toned = fs.apply_tone_delta(swapped, delta)
    stage3 = fs.paste_back(img, swapped_toned, mask128, M)

    # ── 第 4 步：+ GFPGAN 增强（= 当前产品路径） ──
    crop512, M512 = fs.align_face(stage3, lm, fs.TEMPLATE_FFHQ_512, fs.ENHANCE_SIZE)
    enhanced = sw.enhancer.enhance(crop512)
    enhanced_toned = fs.apply_tone_delta(enhanced, delta)
    mask512 = fs.create_box_mask(fs.ENHANCE_SIZE, sw.mask_blur)
    pasted = fs.paste_back(stage3, enhanced_toned, mask512, M512)
    stage4 = cv2.addWeighted(stage3, 1.0 - sw.enhance_blend, pasted, sw.enhance_blend, 0)

    # 下巴/领子区域的统一裁剪框（用 ffhq_512 取景的外接矩形，正好盖住脸+脖子+领口）
    fp = sw.paste_footprint(img, lm)
    if fp is None:
        print("算不出贴回范围")
        return 3
    fx1, fy1, fx2, fy2 = fp
    pad = int(0.35 * (fy2 - fy1))
    ry1, ry2 = max(0, fy1 - pad), min(img.shape[0], fy2 + pad)
    rx1, rx2 = max(0, fx1 - pad), min(img.shape[1], fx2 + pad)

    def crop_area(im):
        return im[ry1:ry2, rx1:rx2]

    panels = [
        label(crop_area(img), "0 orig"),
        label(crop_area(stage2), "2 inswapper pasted"),
        label(crop_area(stage3), "3 + tone match"),
        label(crop_area(stage4), "4 + GFPGAN (product)"),
    ]
    strip = hstack_same_h(panels)
    p1 = OUT / "diag_neck_steps.png"
    cv2.imwrite(str(p1), strip)
    print(f"wrote {p1}")

    # 裁剪空间的对照：128 框内生成结果 vs 512 取景原图 vs 512 增强结果
    panels2 = [
        label(cv2.resize(crop128, (320, 320)), "1 inswapper 128 (raw)"),
        label(cv2.resize(crop512, (320, 320)), "ffhq512 crop (from stage3)"),
        label(cv2.resize(enhanced_toned, (320, 320)), "GFPGAN 512 out"),
    ]
    strip2 = hstack_same_h(panels2)
    p2 = OUT / "diag_neck_crops.png"
    cv2.imwrite(str(p2), strip2)
    print(f"wrote {p2}")

    # 关键量化：128 框的**下半部分**（脖子/领口所在）里，
    # 生成结果与目标原图的差异 —— 差异大 = 模型把领子重绘掉了
    lower = fs.FACE_SIZE // 2
    a = swapped[lower:].astype(np.float32)
    b_ = crop128[lower:].astype(np.float32)
    mae = float(np.abs(a - b_).mean())
    # 原图与生成结果里「接近白色（衬衫）」的像素占比变化
    white_gen = float(((swapped[lower:] > 200).all(axis=2)).mean())
    white_org = float(((crop128[lower:] > 200).all(axis=2)).mean())
    print(f"128 框下半部分 MAE(生成 vs 原图) = {mae:.1f}")
    print(f"  近白像素占比：生成 {white_gen*100:.2f}%  vs 原图 {white_org*100:.2f}%")
    print("→ MAE 大 + 近白占比掉 = 领子被生成模型重绘掉了（不是贴回几何错位）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
