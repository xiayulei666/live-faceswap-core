"""① 解析缓存改判据后的画面级 A/B：走动时复用掩膜会不会出错？

背景（2026-12-13）：
  原来的解析缓存键是「脸在原图里的位置」→ 人一走动就全部失效，
  每帧重算解析（28ms）。改成「姿态签名」（关键点相对质心的偏移 ÷ 平均距离，
  与位置/远近无关，只在头转了时才变）之后，走动也能复用上一帧的掩膜。

**风险**：如果复用时脸其实已经变了（头转了/远近变了），掩膜会错位 →
  脸边缘漏贴或错贴 → 画面变差。

这个脚本怎么测：
  1. 从一段有脸的录像里取 90 帧，**每帧整体平移 3px**（模拟人在画面里走动，
     脸在画面里的位置一直在变 —— 正好是旧缓存失效、新缓存命中的场景）；
  2. 同一段平移后的视频跑两遍：一遍用缓存（新的姿态签名判据），
     一遍 `--no-parser-cache`（每帧重算）；
  3. 逐帧比像素。
     - 差 ≈ 0 → 复用掩膜和重算掩膜等价，走动时复用**不改变画面**；
     - 差集中在脸边缘 → 掩膜错位，这项优化就不能上。

用法：
    python scripts\\ab_cache_walk.py --video outputs\\live_sixth.mp4 --frames 90
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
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


def write_perturbed(frames, path: Path, step: int, motion: str) -> int:
    """把每帧做一个递增的扰动，模拟「人走动」或「人转头」。

    motion="shift"  → 每帧整体平移 step 像素（人在画面里走动）
    motion="rotate" → 每帧整体旋转 step 度（人转头）
    两种扰动都让「脸在画面里的位置/朝向」一直变 → 正好考验缓存判据。
    """
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    cx, cy = w / 2.0, h / 2.0
    for i, f in enumerate(frames):
        if motion == "rotate":
            ang = i * step
            M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
            out = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        else:
            dx = int(i * step)
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            out = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        vw.write(out)
    vw.release()
    return len(frames) * step


def run(tag: str, video: Path, extra: list[str]) -> Path:
    out = OUT / f"ab_walk_{tag}.mp4"
    metrics = OUT / f"ab_walk_{tag}_metrics.json"
    cmd = [
        str(PY), str(ROOT / "scripts" / "faceswap.py"),
        "--source", str(ROOT / "assets" / "source_face_front.jpg"),
        "--input", f"video:{video}",
        "--mode", "record",
        "--width", "1280", "--height", "720",
        "--seconds", "0", "--max-frames", "90",
        "--fine-timing", "--no-preview",
        "--enhance", "--enhance-trt",
        "--out", str(out), "--metrics", str(metrics),
    ] + extra
    print(f"[ab] 跑 {tag} ...", flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(ROOT))
    tail = p.stdout.decode("utf-8", "replace")[-400:]
    if not metrics.exists():
        print(f"[ab] {tag} 没产出 metrics（退出码 {p.returncode}）\n{tail}")
        return None
    import json
    m = json.loads(metrics.read_text(encoding="utf-8"))
    rp = m.get("region_parser") or {}
    print(f"      {m.get('fps')} FPS / {m.get('avg_frame_ms')} ms/帧  命中={m.get('face_hit_rate')}  "
          f"缓存命中={rp.get('cache_hits')} 未命中={rp.get('cache_miss')} 解析={rp.get('parse_ms_avg')}ms")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="outputs/live_sixth.mp4")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--step", type=float, default=3, help="每帧平移多少像素 / 旋转多少度")
    ap.add_argument("--motion", default="shift", choices=["shift", "rotate"],
                    help="shift=每帧平移（模拟走动）；rotate=每帧旋转（模拟转头）")
    args = ap.parse_args()

    src = ROOT / args.video if not Path(args.video).is_absolute() else Path(args.video)
    if not src.exists():
        print(f"[ab] 找不到录像 {src}")
        return 2
    frames = read_frames(src, args.frames)
    if not frames:
        print("[ab] 读不出帧")
        return 2
    print(f"[ab] 取到 {len(frames)} 帧，原视频 {src.name}")

    shifted = OUT / f"ab_walk_input_{args.motion}.mp4"
    total = write_perturbed(frames, shifted, args.step, args.motion)
    print(f"[ab] 合成{args.motion}版视频：每帧 {args.step}"
          f"{'px 平移' if args.motion == 'shift' else '度旋转'}（累计 {total}）→ {shifted.name}")

    a = run(f"cache_{args.motion}", shifted, [])          # 新判据（姿态签名）
    b = run(f"nocache_{args.motion}", shifted, ["--no-parser-cache"])
    if not a or not b:
        return 3

    fa, fb = read_frames(a), read_frames(b)
    n = min(len(fa), len(fb))
    diffs = []
    worst = (0, 0.0)
    for i in range(n):
        if fa[i].shape != fb[i].shape:
            continue
        d = float(np.mean(np.abs(fa[i].astype(np.float32) - fb[i].astype(np.float32))))
        diffs.append(d)
        if d > worst[1]:
            worst = (i, d)
    arr = np.array(diffs)
    print("\n[ab] ===== 逐帧像素差（复用掩膜 vs 每帧重算）=====")
    print(f"[ab] 均值 {arr.mean():.3f} / 中位 {np.median(arr):.3f} / 最大 {arr.max():.3f}（第 {worst[0]} 帧）")
    print(f"[ab] 差 > 1.0 的帧: {int((arr > 1.0).sum())}/{len(arr)}；差 > 3.0 的帧: {int((arr > 3.0).sum())}/{len(arr)}")

    i = worst[0]
    side = np.concatenate([fa[i], fb[i], cv2.absdiff(fa[i], fb[i]) * 3], axis=1)
    outp = OUT / f"ab_cache_walk_worst_{args.motion}.png"
    cv2.imwrite(str(outp), side)
    print(f"[ab] 写了 {outp.name}（左=开缓存 中=每帧重算 右=差值×3）")
    verdict = "✅ 复用掩膜不改变画面 → ①可以上" if arr.max() <= 3.0 else "❌ 差值偏大 → 掩膜错位，①要收紧判据"
    print(f"[ab] 结论：{verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
