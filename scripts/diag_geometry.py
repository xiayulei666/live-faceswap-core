#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_geometry — 把「目标裁剪 / 换脸输出 / 增强输出 / 贴回」摊开成一排，看尺寸是否对得上

怀疑点：inswapper 渲染出来的脸在 128 框里比目标脸小 → 贴回后五官偏小、不协调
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
OUT = ROOT / "outputs"

# 取一段实时录像里的帧
cap = cv2.VideoCapture(str(OUT / "diag_plain.mp4"))
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
cap.release()
sw = fs.FaceSwapper(ROOT / "assets" / "source_face_clear.png", provider="cuda")
enh = fs.FaceEnhancer(provider="cuda")
det = sw.detector

best = None
for i, f in enumerate(frames):
    det.setInputSize((f.shape[1], f.shape[0]))
    _, faces = det.detect(f)
    if faces is None:
        continue
    b = max(faces, key=lambda x: x[2] * x[3])
    if best is None or b[2] * b[3] > best[1]:
        best = (i, b[2] * b[3], b, f)
i, _, b, frame = best
x, y, w, h = [int(v) for v in b[:4]]
print(f"帧{i} 脸框 {w}x{h} @({x},{y})")

lm = fs.yunet_landmarks(b)
crop128, M = fs.align_face(frame, lm, fs.TEMPLATE_ARC_128, 128)
swapped = sw.session.run(None, {'target': fs.to_inswapper_input(crop128), 'source': sw.source_input})[0]
swapped = fs.from_inswapper_output(swapped)
enhanced = enh.enhance(swapped)

# 增强后的 512 图，回到 128 取景（用逆 A）
big_to_128 = cv2.invertAffineTransform(enh.t128_to_t512)
enh128 = cv2.warpAffine(enhanced, big_to_128, (128, 128), flags=cv2.INTER_AREA)

# 目标脸在 128 裁剪里的"人脸椭圆"（和遮罩一致）
pts = fs.template_points(fs.TEMPLATE_ARC_128, 128)
eye_y = float(pts[:2, 1].mean())
mouth_y = float(pts[3:, 1].mean())
cx = float(pts[:2, 0].mean())
cy = eye_y + (mouth_y - eye_y) * 0.55
rx = float(abs(pts[1, 0] - pts[0, 0]) / 2) * 1.75
ry = float(mouth_y - eye_y) * 0.95
print(f"模板推出的脸椭圆: 中心({cx:.0f},{cy:.0f}) 半径({rx:.0f},{ry:.0f})")

panel = np.hstack(
    [
        cv2.resize(crop128, (256, 256), interpolation=cv2.INTER_NEAREST),
        cv2.resize(swapped, (256, 256), interpolation=cv2.INTER_NEAREST),
        cv2.resize(enh128, (256, 256), interpolation=cv2.INTER_NEAREST),
    ]
)
cv2.imwrite(str(OUT / "diag_geometry.png"), panel)

# 在目标裁剪上画出椭圆，看看盖住的是不是整张脸
vis = crop128.copy()
cv2.ellipse(vis, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, (0, 0, 255), 1)
cv2.imwrite(str(OUT / "diag_mask_vis.png"), np.hstack([cv2.resize(crop128, (320, 320)), cv2.resize(vis, (320, 320))]))
print("写了 diag_geometry.png（目标裁剪 | 换脸输出 | 增强后）与 diag_mask_vis.png")
