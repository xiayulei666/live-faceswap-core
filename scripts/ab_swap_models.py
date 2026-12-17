"""inswapper vs hyperswap：**同一帧**上的对照（把 README 里「将来要重做的第一件事」做掉）。

同一张目标脸 + 同一张源脸，两个模型各出一张，然后：
  - 身份余弦（ArcFace，产物脸 vs 源身份）
  - 接缝能量（贴回范围边缘梯度 / 内部梯度）
  - 并排放原图 / inswapper / hyperswap + 三张脸部放大图

用法：
    python scripts\\ab_swap_models.py --target assets\\target_portrait.jpg --source assets\\source_face_front.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def norm(e):
    e = e.reshape(-1).astype(np.float32)
    return e / (np.linalg.norm(e) + 1e-8)


def zoom(sw, img, size=380):
    sw.detector.setInputSize((img.shape[1], img.shape[0]))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return img
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 1.15)
    cx, cy = x + fw // 2, y + fh // 2
    c = img[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
    s = max(c.shape[:2])
    canv = np.zeros((s, s, 3), np.uint8)
    canv[(s - c.shape[0]) // 2:(s - c.shape[0]) // 2 + c.shape[0],
          (s - c.shape[1]) // 2:(s - c.shape[1]) // 2 + c.shape[1]] = c
    return cv2.resize(canv, (size, size), interpolation=cv2.INTER_CUBIC)


def seam_ratio(sw, img):
    """贴回范围边缘梯度 / 内部梯度（<1.5 基本看不出接缝）。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    sw.detector.setInputSize((img.shape[1], img.shape[0]))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return None
    b = max(faces, key=lambda f: f[2] * f[3])
    fp = sw.paste_footprint(img, fs.yunet_landmarks(b))
    if fp is None:
        return None
    fx1, fy1, fx2, fy2 = fp
    band = max(2, int(0.03 * max(fx2 - fx1, fy2 - fy1)))
    inner = gmag[fy1 + band:fy2 - band, fx1 + band:fx2 - band]
    ring = np.zeros(gmag.shape, dtype=bool)
    ring[max(0, fy1 - band):fy2 + band, max(0, fx1 - band):fx2 + band] = True
    ring[fy1 + band:fy2 - band, fx1 + band:fx2 + band] = False
    return float(gmag[ring].mean() / (inner.mean() + 1e-6))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="assets/target_portrait.jpg")
    ap.add_argument("--source", default="assets/source_face_front.jpg")
    args = ap.parse_args()
    tgt = ROOT / args.target if not Path(args.target).is_absolute() else Path(args.target)
    src = ROOT / args.source if not Path(args.source).is_absolute() else Path(args.source)
    img = cv2.imread(str(tgt))
    if img is None:
        print(f"[ab] 读不出 {tgt}")
        return 2

    results = {}
    sw_ref = None
    for model in ("inswapper", "hyperswap"):
        sw = fs.FaceSwapper(src, provider="cuda", verbose=False, swap_model=model,
                            region_mask=False, tone_match=True)
        sw_ref = sw_ref or sw
        # 预热：第一次推理含 CUDA kernel 编译（几百 ms），不能当性能数
        sw.swap_frame(img)
        t0 = time.perf_counter()
        out, n = sw.swap_frame(img)
        ms = (time.perf_counter() - t0) * 1000
        crop112, _ = sw._detect_first(out, fs.TEMPLATE_ARC_112_V2, 112)
        cos = None
        if crop112 is not None:
            cos = float(np.dot(norm(sw.embed(crop112)), norm(sw.source_emb)))
        sr = seam_ratio(sw, out)
        results[model] = {"img": out, "ms": ms, "cos": cos, "seam": sr, "faces": n}
        print(f"[ab] {model:11s} 命中 {n} 张脸 | 单帧 {ms:7.1f} ms | cos(源身份) {cos} | 接缝比 {sr}")

    top = np.concatenate([img, results["inswapper"]["img"], results["hyperswap"]["img"]], axis=1)
    cv2.imwrite(str(OUT / "swap_models_side_by_side.png"), top)
    faces_row = np.concatenate(
        [zoom(sw_ref, img), zoom(sw_ref, results["inswapper"]["img"]), zoom(sw_ref, results["hyperswap"]["img"])],
        axis=1,
    )
    cv2.imwrite(str(OUT / "swap_models_faces.png"), faces_row)
    print(f"[ab] 写了 {OUT / 'swap_models_side_by_side.png'}")
    print(f"[ab] 写了 {OUT / 'swap_models_faces.png'}（左=原目标 中=inswapper 右=hyperswap）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
