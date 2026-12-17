"""hyperswap（换脸型模型）**隔离试验** —— 不碰 faceswap.py 的主链路。

要验的假设：
  inswapper 只换身份特征，**骨架（脸型）还是目标本人的** → 观感上「五官女性 + 骨架男性」。
  换成 hyperswap_1a_256（整脸重绘）能不能把脸型一起换掉。

契约（照 FaceFusion `processors/modules/face_swapper/core.py` 抄，不猜）：
  - template `arcface_128`，size **(256, 256)**（inswapper 是 128）
  - crop 归一化：`RGB/255` → `(x-0.5)/0.5`（mean=0.5, std=0.5）
  - source 嵌入：**L2 归一化后的** ArcFace 512 维
    （注意：**不乘** inswapper 那个 buff2fs 投影矩阵 —— 那是 inswapper 专属）
  - 输出反归一化：`x*0.5+0.5` → clip(0,1) → RGB→BGR

用法：
    python scripts\\try_hyperswap.py --target assets\\target_portrait.jpg --source assets\\source_face_front.jpg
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
import onnxruntime as ort  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MODEL = ROOT / "models" / "hyperswap_1a_256.onnx"
SIZE = 256


def prep(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR crop → 模型输入 (1,3,H,W)。"""
    x = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.transpose(x, (2, 0, 1))[None]
    return np.ascontiguousarray(x)


def post(out: np.ndarray) -> np.ndarray:
    """模型输出 → BGR 图。"""
    y = out[0].transpose(1, 2, 0) * 0.5 + 0.5
    y = np.clip(y, 0, 1)[:, :, ::-1] * 255.0
    return y.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="assets/target_portrait.jpg")
    ap.add_argument("--source", default="assets/source_face_front.jpg")
    ap.add_argument("--swapper", default="models/hyperswap_1a_256.onnx")
    args = ap.parse_args()

    tgt_path = ROOT / args.target if not Path(args.target).is_absolute() else Path(args.target)
    src_path = ROOT / args.source if not Path(args.source).is_absolute() else Path(args.source)
    model_path = ROOT / args.swapper if not Path(args.swapper).is_absolute() else Path(args.swapper)
    if not model_path.exists():
        print(f"[hs] 找不到模型: {model_path}")
        return 2

    target = cv2.imread(str(tgt_path))
    if target is None:
        print(f"[hs] 读不出目标图: {tgt_path}")
        return 2

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=so,
                                providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"])
    print("[hs] providers =", sess.get_providers())
    for i in sess.get_inputs():
        print(f"[hs] input  {i.name}: {i.shape} {i.type}")
    for o in sess.get_outputs():
        print(f"[hs] output {o.name}: {o.shape}")

    # 借 faceswap 的检测器 + ArcFace（不碰它的换脸主链路）
    sw = fs.FaceSwapper(src_path, provider="cuda", verbose=False)

    h, w = target.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(target)
    if faces is None or len(faces) == 0:
        print("[hs] 目标图里检不出人脸")
        return 3
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)
    crop256, M = fs.align_face(target, lm, fs.TEMPLATE_ARC_128, SIZE)
    if crop256 is None:
        print("[hs] 对齐失败")
        return 3

    # 源嵌入：L2 归一化（hyperswap 用 embedding_norm，不走 buff2fs）
    src_emb = sw.source_emb.reshape(1, -1).astype(np.float32)
    src_emb = src_emb / (np.linalg.norm(src_emb) + 1e-8)

    names = {i.name for i in sess.get_inputs()}
    feed = {}
    for n in names:
        low = n.lower()
        if "target" in low:
            feed[n] = prep(crop256)
        elif "source" in low:
            feed[n] = src_emb
        else:
            feed[n] = prep(crop256) if len(sess.get_inputs()) == 1 else src_emb
    print("[hs] feed =", {k: tuple(v.shape) for k, v in feed.items()})

    t0 = time.perf_counter()
    raw = sess.run(None, feed)[0]
    ms = (time.perf_counter() - t0) * 1000
    print(f"[hs] 前向 {ms:.1f} ms，输出 {raw.shape}")

    # 热启动再跑 3 次（第一次含 CUDA kernel 编译，不能当性能数）
    warm = []
    for _ in range(3):
        t1 = time.perf_counter()
        sess.run(None, feed)
        warm.append((time.perf_counter() - t1) * 1000)
    print(f"[hs] 热启动前向：{['%.0f' % x for x in warm]} ms（均值 {np.mean(warm):.0f} ms）")

    swapped = post(raw)

    # 模型自带 mask 输出（1,1,256,256）——用它当贴回遮罩，边缘才不会是方块
    mask_out = None
    if len(sess.get_outputs()) > 1:
        for oi, o in enumerate(sess.get_outputs()):
            if "mask" in o.name.lower():
                mask_out = sess.run(None, feed)[oi]
                break
    if mask_out is not None:
        m = mask_out[0][0]
        m = np.clip(m, 0, 1)
        if m.max() > 0:
            m = cv2.resize(m.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            m = cv2.GaussianBlur(m, (0, 0), 3)
            mask = fs.create_box_mask(SIZE, 0.3) * np.clip(m, 0, 1)
            print(f"[hs] 用模型自带 mask 贴回（mean={m.mean():.3f}）")
        else:
            mask = fs.create_box_mask(SIZE, 0.3)
    else:
        mask = fs.create_box_mask(SIZE, 0.3)
    out_hs = fs.paste_back(target, swapped, mask, M)

    # 对照：inswapper 的结果（现有主链路）
    out_in, _ = sw.swap_frame(target)

    def face_zoom(img):
        sw.detector.setInputSize((img.shape[1], img.shape[0]))
        _, fs_ = sw.detector.detect(img)
        if fs_ is None or len(fs_) == 0:
            return img
        bb = max(fs_, key=lambda f: f[2] * f[3])
        x, y, fw, fh = [int(v) for v in bb[:4]]
        m = int(max(fw, fh) * 1.2)
        cx, cy = x + fw // 2, y + fh // 2
        c = img[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
        s = max(c.shape[:2])
        canv = np.zeros((s, s, 3), np.uint8)
        canv[(s - c.shape[0]) // 2:(s - c.shape[0]) // 2 + c.shape[0],
              (s - c.shape[1]) // 2:(s - c.shape[1]) // 2 + c.shape[1]] = c
        return cv2.resize(canv, (360, 360), interpolation=cv2.INTER_CUBIC)

    panel = np.concatenate([face_zoom(target), face_zoom(out_in), face_zoom(out_hs)], axis=1)
    cv2.imwrite(str(OUT / "hyperswap_compare.png"), panel)
    cv2.imwrite(str(OUT / "hyperswap_result.png"), out_hs)

    # 身份余弦：产物脸 vs 源身份
    def cos_of(img):
        sw.detector.setInputSize((img.shape[1], img.shape[0]))
        _, ff = sw.detector.detect(img)
        if ff is None or len(ff) == 0:
            return None
        bb = max(ff, key=lambda f: f[2] * f[3])
        c, _ = fs.align_face(img, fs.yunet_landmarks(bb), fs.TEMPLATE_ARC_112_V2, 112)
        if c is None:
            return None
        e = sw.embed(c).reshape(-1)
        e = e / (np.linalg.norm(e) + 1e-8)
        s2 = sw.source_emb.reshape(-1)
        s2 = s2 / (np.linalg.norm(s2) + 1e-8)
        return float(np.dot(e, s2))

    for name, img in (("原目标", target), ("inswapper", out_in), ("hyperswap", out_hs)):
        c = cos_of(img)
        print(f"[hs] cos(产物脸, 源身份) {name}: {None if c is None else round(c, 4)}")

    print(f"[hs] 写了 {OUT / 'hyperswap_compare.png'}（左=原目标 中=inswapper 右=hyperswap）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
