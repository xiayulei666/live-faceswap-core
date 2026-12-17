"""解析缓存的画面级 A/B：开缓存 vs 不缓存，产物差多少。

为什么要查：region mask 缓存是「脸没动就复用上一帧的解析结果」。
如果复用时脸其实动了，遮罩会错位 → 脸边缘会出现漏贴/错贴。
这个脚本直接量**产物像素差**：两个版本跑同一段视频，逐帧比。

用法：
    python scripts\\ab_parser_cache.py --a outputs\\bench_trt_cache.mp4 --b outputs\\bench_trt.mp4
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

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def read_frames(path: Path, limit: int = 120):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < limit:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="outputs/bench_trt_cache.mp4", help="开缓存的产物")
    ap.add_argument("--b", default="outputs/bench_trt.mp4", help="不开缓存的产物")
    args = ap.parse_args()

    pa = ROOT / args.a if not Path(args.a).is_absolute() else Path(args.a)
    pb = ROOT / args.b if not Path(args.b).is_absolute() else Path(args.b)
    fa = read_frames(pa)
    fb = read_frames(pb)
    if not fa or not fb:
        print("[ab] 没读到帧")
        return 3
    n = min(len(fa), len(fb))
    print(f"[ab] A(开缓存) {len(fa)} 帧 / B(不开) {len(fb)} 帧，逐帧比前 {n} 帧")

    diffs = []
    worst = (0, 0.0)
    for i in range(n):
        if fa[i].shape != fb[i].shape:
            continue
        d = float(np.mean(np.abs(fa[i].astype(np.float32) - fb[i].astype(np.float32))))
        diffs.append(d)
        if d > worst[1]:
            worst = (i, d)
    if not diffs:
        print("[ab] 尺寸对不上，比不了")
        return 3
    arr = np.array(diffs)
    print(f"[ab] 逐帧平均像素差: 均值 {arr.mean():.3f} / 中位 {np.median(arr):.3f} / 最大 {arr.max():.3f}（第 {worst[0]} 帧）")
    print(f"[ab] 差 > 1.0 的帧: {int((arr > 1.0).sum())}/{len(arr)}；差 > 3.0 的帧: {int((arr > 3.0).sum())}/{len(arr)}")

    # 把差最大的那一帧拼出来看
    i = worst[0]
    side = np.concatenate([fa[i], fb[i], cv2.absdiff(fa[i], fb[i]) * 3], axis=1)
    out = OUT / "ab_parser_cache_worst.png"
    cv2.imwrite(str(out), side)
    print(f"[ab] 写了 {out}（左=开缓存 中=不开缓存 右=差值×3）")
    print("[ab] 结论口径：差值小 = 缓存不改变画面；差值大且集中在脸边缘 = 缓存会导致错位")
    return 0


if __name__ == "__main__":
    sys.exit(main())
