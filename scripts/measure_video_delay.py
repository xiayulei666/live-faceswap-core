# -*- coding: utf-8 -*-
"""端到端实测「画面延迟」到底加了多少毫秒（唇音对齐用）。

为什么要有这个：
唇音对齐的原理是「把画面压住 N 毫秒」。但光是「代码里 delay=N」不算数——
真正要证明的是：**发出去的这一帧，比它被采集到的时候老了 N 毫秒**。
所以这里在管线里挂两个探针：
  · 采集探针：每帧从摄像头/视频读出来时打时间戳
  · 发送探针：每帧推给 MJPEG 出口时打时间戳
然后用「同一帧对象」把两次时间戳对上，算出这一帧的真实年龄。

跑法（先关掉其它换脸管线，同一个摄像头不能被两个进程用）：
    & "C:\\AI\\live-faceswap\\.venv\\Scripts\\python.exe" scripts\\measure_video_delay.py --delay 300
    & "C:\\AI\\live-faceswap\\.venv\\Scripts\\python.exe" scripts\\measure_video_delay.py --delay 0

注意：为了能把帧对上，跑的是**直通模式**（不做换脸），
这样「发出去的帧」和「读进来的帧」是同一个对象，能精确配对。
直通模式下没有检测/换脸/GPU 负载 → 测到的就是纯延迟。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import faceswap  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=int, default=300, help="画面延迟毫秒")
    ap.add_argument("--input", default="camera:0")
    ap.add_argument("--source", default="assets/source_face_paul.jpg")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--port", type=int, default=13011)
    ap.add_argument("--swap", action="store_true", help="开换脸（默认直通：只测纯延迟，不吃 GPU）")
    ap.add_argument("--enhance", action="store_true", help="开 GFPGAN 增强")
    ap.add_argument("--trt", action="store_true", help="增强走 TensorRT")
    args = ap.parse_args()

    swap_flag = ROOT / "outputs" / "delay_probe_swap_off.flag"
    if args.swap:
        swap_flag.write_text("on", encoding="utf-8")
    else:
        swap_flag.unlink(missing_ok=True)

    flag = ROOT / "outputs" / "video_delay.flag"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text(str(args.delay), encoding="utf-8")

    src = Path(args.source)
    if not src.is_absolute():
        src = ROOT / src

    in_map: dict[int, tuple[float, object]] = {}
    out_map: dict[int, float] = {}
    order: deque = deque()
    latencies: list[float] = []

    orig_read = faceswap.InputSource.read
    orig_push = faceswap.MjpegSink.push
    orig_swap = faceswap.FaceSwapper.swap_frame

    def read(self):
        f = orig_read(self)
        if f is not None:
            t = time.perf_counter()
            in_map[id(f)] = (t, f)
            order.append(id(f))
            # 只保留最近 5 秒的帧，防止内存涨
            while order and t - in_map[order[0]][0] > 5.0:
                in_map.pop(order.popleft(), None)
        return f

    def swap_frame(self, frame):
        """换脸模式下，发出去的帧是**新对象**，靠这里把「输入帧的时间戳」传下去。"""
        t_in = in_map.get(id(frame))
        out, n = orig_swap(self, frame)
        if t_in is not None:
            out_map[id(out)] = t_in[0]
        return out, n

    def push(self, frame):
        t = time.perf_counter()
        t_in = out_map.get(id(frame))
        if t_in is None:
            hit = in_map.get(id(frame))
            t_in = hit[0] if hit else None
        if t_in is not None:
            latencies.append((t - t_in) * 1000.0)
        return orig_push(self, frame)

    faceswap.InputSource.read = read
    faceswap.MjpegSink.push = push
    faceswap.FaceSwapper.swap_frame = swap_frame

    sys.argv = [
        "faceswap.py",
        "--source", str(src),
        "--input", args.input,
        "--mode", "record",
        "--seconds", str(args.seconds),
        "--width", str(args.width),
        "--height", str(args.height),
        "--display", f"{args.width}x{args.height}",
        "--mjpeg-port", str(args.port),
        "--out", str(ROOT / "outputs" / f"delay_probe_{args.delay}.mp4"),
        "--metrics", str(ROOT / "outputs" / f"delay_probe_{args.delay}_metrics.json"),
        "--live-stats", str(ROOT / "outputs" / f"delay_probe_{args.delay}_stats.json"),
        "--swap-toggle", str(swap_flag),  # 不存在=直通
        "--flip-toggle", str(ROOT / "outputs" / "delay_probe_flip.flag"),
        "--video-delay-toggle", str(flag),
        "--no-preview",
    ]
    # 让 flip 开关文件不存在 → 不翻转（保持帧对象不变）
    (ROOT / "outputs" / "delay_probe_flip.flag").unlink(missing_ok=True)

    print(f"[probe] 画面延迟档位 = {args.delay} ms，输入 = {args.input}", flush=True)
    if args.enhance:
        sys.argv.append("--enhance")
    if args.trt:
        sys.argv.append("--enhance-trt")
    rc = faceswap.main()

    # 前 2 秒是缓冲预热期（缓冲还没填满），不算
    warm = [x for x in latencies[10:]]
    res = {
        "delay_ms_setting": args.delay,
        "rc": rc,
        "matched_frames": len(latencies),
        "used_frames": len(warm),
        "median_latency_ms": round(statistics.median(warm), 1) if warm else None,
        "mean_latency_ms": round(statistics.mean(warm), 1) if warm else None,
        "p10_ms": round(statistics.quantiles(warm, n=10)[0], 1) if len(warm) > 10 else None,
        "p90_ms": round(statistics.quantiles(warm, n=10)[8], 1) if len(warm) > 10 else None,
        "fps": round(len(latencies) / args.seconds, 2) if args.seconds else None,
    }
    print("PROBE_RESULT " + json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
