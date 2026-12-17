"""摄像头实拍分段基准：补「摄像头 + 有人脸」这块数据。

背景：
  `bench_pipeline.py` 用**录像**当输入（保证人脸命中率=1.0），拿到了每段耗时，
  但真实工况是**摄像头**。实测 WebUI 真实工况 5.5~6.5 FPS / 147~165 ms，
  比录像输入的 82.6 ms 多 ~64 ms，那 64 ms 一直拆不开。

这个脚本做同一件事，但输入换成**摄像头**：人站在镜头前，
跑几组配置（当前 / TensorRT 增强 / 关解析缓存），每组都带 `--fine-timing`，
把「检测 / 换脸 / 增强 / 解析 / 贴回 / 采集等待」逐段钉死。

⚠ 前提：跑之前摄像头和 GPU 必须空出来（先停 WebUI 的管线、推流、设备回路）。
   有人同时占着 GPU 的那组数据作废。

用法：
    python scripts\\bench_camera_pipeline.py --frames 120
    python scripts\\bench_camera_pipeline.py --only "TensorRT"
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

# (名字, 额外参数) —— 只挑最能拆账目的三组
CONFIGS = [
    ("A 当前配置(CUDA增强+解析+缓存)", ["--enhance"]),
    ("B 加TensorRT增强", ["--enhance", "--enhance-trt"]),
    ("E 关解析缓存(每帧重算)", ["--enhance", "--no-parser-cache"]),
]


def run_config(name: str, extra: list[str], frames: int, source: str, cam: int,
               width: int, height: int) -> dict | None:
    out = ROOT / "outputs" / "bench_cam_pipeline.mp4"
    metrics = ROOT / "outputs" / "bench_cam_pipeline_metrics.json"
    if metrics.exists():
        metrics.unlink()
    cmd = [
        str(PY), str(ROOT / "scripts" / "faceswap.py"),
        "--source", str(ROOT / "assets" / source),
        "--input", f"camera:{cam}",
        "--mode", "record",
        "--width", str(width), "--height", str(height),
        "--seconds", "0",
        "--max-frames", str(frames),
        "--fine-timing",
        "--no-preview",
        "--out", str(out),
        "--metrics", str(metrics),
    ] + extra
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(ROOT))
    wall = time.perf_counter() - t0
    if not metrics.exists():
        print(f"[bench] {name}: 没产出 metrics（退出码 {proc.returncode}）")
        print(proc.stdout.decode("utf-8", "replace")[-1200:])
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
        "frames": m.get("frames"),
        "write_ms": m.get("avg_write_ms"),
        "fine": ft,
        "seg_sum": round(seg_sum, 2),
        "other_in_frame": round(total - seg_sum, 2),
        "wall": round(wall, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=120, help="每组跑多少帧")
    ap.add_argument("--source", default="source_face_front.jpg")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--only", default="", help="只跑名字里含这个字的配置")
    args = ap.parse_args()

    rows = []
    for name, extra in CONFIGS:
        if args.only and args.only not in name:
            continue
        print(f"[bench] 跑 {name} ...（人请保持在镜头前）", flush=True)
        r = run_config(name, extra, args.frames, args.source, args.camera, args.width, args.height)
        if r:
            rows.append(r)
            print(f"         {r['fps']} FPS / {r['frame_ms']} ms/帧  命中={r['hit']}  "
                  f"分段合计={r['seg_sum']}ms 其余={r['other_in_frame']}ms", flush=True)

    out = ROOT / "outputs" / "bench_camera_report.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = (f"{'配置':<34}{'FPS':>7}{'ms/帧':>9}{'命中':>7}{'检测':>7}{'换脸':>7}"
           f"{'增强':>7}{'解析':>7}{'其它':>7}")
    print("\n============ 摄像头实拍分段账 ============")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        f = r["fine"]
        print(f"{r['name']:<34}{r['fps'] or 0:>7.2f}{r['frame_ms'] or 0:>9.1f}"
              f"{(r['hit'] if r['hit'] is not None else 0):>7.2f}"
              f"{f.get('detect_ms', 0):>7.1f}{f.get('swap_model_ms', 0):>7.1f}"
              f"{f.get('enhance_ms', 0):>7.1f}{f.get('parse_ms', 0):>7.1f}"
              f"{r['other_in_frame']:>7.1f}")
    print(f"\n[bench] 报告已存 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
