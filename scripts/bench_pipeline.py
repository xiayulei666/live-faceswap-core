"""帧率基准：把「每帧到底花在哪」逐段钉死。

为什么要有这个脚本：
  之前只有「整帧多少 ms」和「解析要 27.5 ms」两个数，
  不知道剩下的时间花在哪（模型调用开销？检测？贴回？采集？）。
  这个脚本用**同一段带人脸的录像**当输入（保证人脸命中率=1.0），
  跑若干配置，每组都带 `--fine-timing`，把细分耗时收集成一张表。

注意：
  - 用录像当输入，**不占摄像头**（但会占 GPU，所以别和直播同时跑）。
  - 每组之间不重启 GPU 上下文，避免频率波动污染 → 组内跑够帧数。

用法：
    python scripts\\bench_pipeline.py --video outputs\\live_sixth.mp4 --frames 120
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"

# (名字, 额外参数)
CONFIGS = [
    ("A 当前配置(CUDA增强+解析+缓存)", ["--enhance"]),
    ("B 加TensorRT增强", ["--enhance", "--enhance-trt"]),
    ("C 关人脸解析", ["--enhance", "--no-region-mask"]),
    ("D 关增强(只换脸)", []),
    ("E 关解析缓存(每帧重算)", ["--enhance", "--no-parser-cache"]),
    ("F TRT增强+关解析缓存", ["--enhance", "--enhance-trt", "--no-parser-cache"]),
]


def run_config(name: str, extra: list[str], video: str, frames: int, source: str) -> dict | None:
    out = ROOT / "outputs" / "bench_pipeline.mp4"
    metrics = ROOT / "outputs" / "bench_pipeline_metrics.json"
    cmd = [
        str(PY), str(ROOT / "scripts" / "faceswap.py"),
        "--source", str(ROOT / "assets" / source),
        "--input", f"video:{video}",
        "--mode", "record",
        "--width", "1280", "--height", "720",
        "--seconds", "0",
        "--max-frames", str(frames),
        "--fine-timing",
        "--no-preview",
        "--out", str(out),
        "--metrics", str(metrics),
    ] + extra
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          cwd=str(ROOT))
    wall = time.perf_counter() - t0
    if not metrics.exists():
        print(f"[bench] {name}: 没产出 metrics（退出码 {proc.returncode}）")
        print(proc.stdout.decode("utf-8", "replace")[-800:])
        return None
    m = json.loads(metrics.read_text(encoding="utf-8"))
    ft = m.get("fine_timing") or {}
    total = m.get("avg_frame_ms") or 0
    seg_sum = sum(ft.values()) if ft else 0
    return {
        "name": name,
        "fps": m.get("fps"),
        "frame_ms": total,
        "hit": m.get("face_hit_rate"),
        "write_ms": m.get("avg_write_ms"),
        "unaccounted_ms": m.get("unaccounted_ms"),
        "mjpeg_encode_ms": (m.get("mjpeg") or {}).get("encode_ms_avg"),
        "fine": ft,
        "seg_sum": round(seg_sum, 2),
        "other_in_frame": round(total - seg_sum, 2),
        "wall": round(wall, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="outputs/live_sixth.mp4")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--source", default="source_face_front.jpg")
    ap.add_argument("--only", default="", help="只跑名字里含这个字的配置")
    args = ap.parse_args()

    video = str((ROOT / args.video).resolve())
    if not Path(video).exists():
        print(f"[bench] 录像不存在: {video}")
        return 2

    rows = []
    for name, extra in CONFIGS:
        if args.only and args.only not in name:
            continue
        print(f"[bench] 跑 {name} ...", flush=True)
        r = run_config(name, extra, video, args.frames, args.source)
        if r:
            rows.append(r)
            print(f"         {r['fps']} FPS / {r['frame_ms']} ms/帧  命中={r['hit']}  "
                  f"分段合计={r['seg_sum']}ms 其余={r['other_in_frame']}ms")

    out = ROOT / "outputs" / "bench_pipeline_report.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 打印表 ----------------
    print("\n================ 帧率账目 ================")
    hdr = f"{'配置':<34}{'FPS':>7}{'ms/帧':>9}{'检测':>7}{'换脸':>7}{'增强':>7}{'解析':>7}{'其它':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        f = r["fine"]
        print(f"{r['name']:<34}{r['fps'] or 0:>7.2f}{r['frame_ms'] or 0:>9.1f}"
              f"{f.get('detect_ms', 0):>7.1f}{f.get('swap_model_ms', 0):>7.1f}"
              f"{f.get('enhance_ms', 0):>7.1f}{f.get('parse_ms', 0):>7.1f}"
              f"{r['other_in_frame']:>7.1f}")
    print("\n（检测/换脸/增强/解析 = 每帧平均 ms；其它 = 整帧耗时减去这四段，"
          "包含贴回几何、色调对齐、帧拷贝等）")
    print(f"[bench] 报告已存 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
