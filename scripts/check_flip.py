"""左右翻转功能的**产物级**验证脚本。

验证什么（都用合成图/像素判据，不靠肉眼猜）：
  1. apply_flip(frame, "none")    → 画面一个字节都没动
  2. apply_flip(frame, "preview") → 画面一个字节都没动（这一档由页面 CSS 翻，管线不碰）
  3. apply_flip(frame, "output")  → 画面真的左右镜像了（左边的东西跑到右边）
  4. cv2.flip 在 1280×720 上的单帧代价（ms/帧）→ 用来回答「多花多少帧率」

用法：
    .venv\\Scripts\\python.exe scripts\\check_flip.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from faceswap import apply_flip  # noqa: E402


def make_asymmetric(w: int = 1280, h: int = 720) -> np.ndarray:
    """造一张左右明显不对称的图：左半亮橙、右半暗蓝，中间一条竖线。"""
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (40, 170, 240)     # BGR 橙
    img[:, w // 2 :] = (200, 60, 30)      # BGR 暗蓝
    img[:, w // 2 - 2 : w // 2 + 2] = (255, 255, 255)
    return img


def main() -> int:
    fails = []

    def ck(name: str, cond: bool, extra: str = "") -> None:
        print(("  [PASS] " if cond else "  [FAIL] ") + name + (f"  ({extra})" if extra else ""))
        if not cond:
            fails.append(name)

    img = make_asymmetric()
    h, w = img.shape[:2]
    left_ref = img[:, 10:60].astype(np.float32).mean()
    right_ref = img[:, w - 60 : w - 10].astype(np.float32).mean()
    print(f"[check_flip] 合成图 {w}x{h}：左半平均亮度 {left_ref:.1f}，右半 {right_ref:.1f}")

    # 1) none：不动
    out = apply_flip(img, "none")
    ck("none 档：画面完全没变", out is img or np.array_equal(out, img))

    # 2) preview：管线这一层不动（页面 CSS 翻）
    out = apply_flip(img, "preview")
    ck("preview 档：管线这一层不动（画面由页面 CSS 翻）",
       out is img or np.array_equal(out, img))

    # 3) output：真的左右镜像
    out = apply_flip(img, "output")
    ok_shape = out.shape == img.shape
    l = out[:, 10:60].astype(np.float32).mean()
    r = out[:, w - 60 : w - 10].astype(np.float32).mean()
    ck("output 档：形状不变", ok_shape, f"{out.shape}")
    ck("output 档：左右真的对调了（原来左边亮，现在右边亮）",
       l < r and abs(r - left_ref) < 1e-3 and abs(l - right_ref) < 1e-3,
       f"左 {l:.1f} / 右 {r:.1f}")
    ck("output 档：镜像两次回到原样", np.array_equal(apply_flip(out, "output"), img))

    # 4) 单帧代价
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    for _ in range(10):
        cv2.flip(frame, 1)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        cv2.flip(frame, 1)
    ms = (time.perf_counter() - t0) * 1000 / n
    print(f"[check_flip] cv2.flip 1280x720 单帧代价：{ms:.2f} ms/帧"
          f"（约折 {1000 / (ms + 69.0):.1f} FPS 上限，本机当前单帧约 69ms）")

    print(f"[check_flip] 结果：{'全部通过' if not fails else '失败 ' + str(len(fails)) + ' 项'}")
    if fails:
        for f in fails:
            print("  失败：" + f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
