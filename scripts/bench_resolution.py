# -*- coding: utf-8 -*-
"""分辨率基准：同一段画面，量每个分辨率下换脸管线一帧要多久（GPU 计算，不含采集等待）。

背景（2026-12-16 paul 问「1080P/2K 行不行」）：
  * 物理摄像头 Web Camera 支持 MJPEG 1920x1080@30 / 2560x1440@30（YUYV 档才只有 5/2 fps）
    → 采集端不是瓶颈。
  * 瓶颈在换脸计算：720p 实测 ~82-104 ms/帧（约 10-12 fps）。
  * 所以「1080P 能不能用」必须实测，而不是拍脑袋。

做法：把一段 1280x720 的人脸录像用 ffmpeg 预缩放成各档，喂给 faceswap.py
（video 输入会按视频原生分辨率处理，--width/--height 只对摄像头生效），
带 --fine-timing 量出每段耗时。

⚠ 跑之前先停 WebUI 的管线（摄像头/GPU 别被占用），跑完再起回来。
⚠ 竖屏 1080x1920 / 1440x2560 是用 transpose 把横屏片子转 90° 得到的，
   只用来量「这个像素量的计算耗时」——不代表竖屏采集已经实现。

用法：
    python scripts\\bench_resolution.py            # 默认 5 档
    python scripts\\bench_resolution.py --frames 60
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
DIR = ROOT / "outputs" / "resbench"
SOURCE = "ComfyUI_00005_ppjkk_1780915109.png"

CASES = [
    ("640x480", "src_640x480.mp4"),
    ("1280x720", "src_1280x720.mp4"),
    ("1920x1080", "src_1920x1080.mp4"),
    # 2026-12-16 加：横屏 2K（WebUI 下拉框新增的档位），真跑一遍而不是外推
    ("2560x1440", "src_2560x1440.mp4"),
    # ⚠ 下面两档是 transpose 出来的竖屏片，人脸侧躺 → 检测命中率只有 ~0.33/0.38，
    #   走的是快速路径，**测出来的 fps 不是真实值**（已作废，竖屏档位也不做）
    ("1080x1920", "src_1080x1920.mp4"),
    ("1440x2560", "src_1440x2560.mp4"),
]


def run_one(name: str, video: Path, frames: int, enhance: bool) -> dict | None:
    metrics = DIR / f"metrics_{name}.json"
    if metrics.exists():
        metrics.unlink()
    cmd = [
        str(PY), str(ROOT / "scripts" / "faceswap.py"),
        "--source", str(ROOT / "assets" / SOURCE),
        "--input", f"video:{video}",
        "--mode", "preview",
        "--seconds", "120",
        "--max-frames", str(frames),
        "--fine-timing",
        "--no-preview",
        "--metrics", str(metrics),
    ]
    if enhance:
        cmd += ["--enhance", "--enhance-trt"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(ROOT))
    wall = time.perf_counter() - t0
    if not metrics.exists():
        print(f"[bench] {name}: 没产出 metrics (rc={p.returncode})")
        print(p.stdout.decode("utf-8", "replace")[-800:])
        return None
    m = json.loads(metrics.read_text(encoding="utf-8"))
    return {
        "name": name, "fps": m.get("fps"), "frame_ms": m.get("avg_frame_ms"),
        "frames": m.get("frames"), "hit": m.get("face_hit_rate"),
        "fine": m.get("fine_timing") or {}, "wall": round(wall, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--no-enhance", action="store_true")
    ap.add_argument("--only", default="",
                    help="只跑这几档（逗号分隔，如 2560x1440）；不写=跑全部")
    args = ap.parse_args()
    enhance = not args.no_enhance
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    rows = []
    for name, fn in CASES:
        if only and name not in only:
            continue
        v = DIR / fn
        if not v.exists():
            print(f"[bench] 缺视频 {v}，跳过")
            continue
        print(f"[bench] {name} ...", flush=True)
        r = run_one(name, v, args.frames, enhance)
        if r:
            rows.append(r)
            f = r["fine"]
            print(f"        {r['fps']} fps / {r['frame_ms']:.1f} ms  命中={r['hit']}  "
                  f"检测={f.get('detect_ms', 0):.1f} 换脸={f.get('swap_model_ms', 0):.1f} "
                  f"增强={f.get('enhance_ms', 0):.1f} 解析={f.get('parse_ms', 0):.1f} "
                  f"贴回={f.get('enhance_paste_ms', 0) + f.get('tone_ms', 0):.1f}", flush=True)

    out = DIR / ("report_enhance.json" if enhance else "report_plain.json")
    # --only 时合并进原报告（别把其它档位的实测数据冲掉）
    if only and out.exists():
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            keep = [r for r in old if r.get("name") not in {r2["name"] for r2 in rows}]
            merged = {r["name"]: r for r in keep}
            for r in rows:
                merged[r["name"]] = r
            order = [n for n, _ in CASES]
            rows = sorted(merged.values(), key=lambda r: order.index(r["name"])
                          if r.get("name") in order else 999)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench] 报告 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
