"""验证「设备回路」那一路画面确实会跟着换脸开关在「原始 / 换脸」之间切换。

为什么要专门验这个：
  页面上预览区默认显示的是**设备回路**（读回虚拟摄像头），
  所以「关掉换脸 → 预览区变成原始画面」这条链路，**最终要验的是设备回路那一路**，
  不能只验管线输出（13005）。

怎么验得准：
  摄像头前没人 → 换脸与否画面一样，测不出来。
  所以这里把管线输入换成一段**带人脸的录像**（`outputs\\live_sixth.mp4`），
  这样「换脸」和「直通」两帧一定有差别（脸上那块被换了）。
  录像当输入不占摄像头。

用法：
    python scripts\\verify_loopback_switch.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vcam_device
VCAM_DEVICE = vcam_device.device_name()
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def call(base: str, path: str, body: dict | None = None, timeout: float = 30.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers,
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


def fetch_jpeg(url: str, timeout: float = 25.0) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            buf = b""
            while len(buf) < 1 << 20:
                chunk = r.read(16384)
                if not chunk:
                    break
                buf += chunk
                if b"Content-Length:" in buf:
                    head, _, rest = buf.partition(b"\r\n\r\n")
                    length = None
                    for line in head.split(b"\r\n"):
                        if line.lower().startswith(b"content-length:"):
                            length = int(line.split(b":", 1)[1].strip())
                    if length and len(rest) >= length:
                        return rest[:length]
            return buf
    except Exception:  # noqa: BLE001
        return b""


def mean_abs_diff(a: bytes, b: bytes) -> float:
    if not a or not b:
        return 0.0
    import cv2
    import numpy as np

    ia = cv2.imdecode(np.frombuffer(a, np.uint8), cv2.IMREAD_COLOR)
    ib = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if ia is None or ib is None:
        return 0.0
    if ia.shape != ib.shape:
        ib = cv2.resize(ib, (ia.shape[1], ia.shape[0]))
    return float(np.mean(np.abs(ia.astype(np.int16) - ib.astype(np.int16))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:13008")
    ap.add_argument("--video", default="outputs/live_sixth.mp4")
    ap.add_argument("--source", default="source_face_front.jpg")
    ap.add_argument("--keep-running", action="store_true", help="验完不关管线")
    args = ap.parse_args()
    base = args.base

    video = ROOT / args.video
    if not video.exists():
        print(f"[verify] 录像不存在: {video}", file=sys.stderr)
        return 2

    print("[verify] 停掉现有管线（换录像输入，不占摄像头）")
    call(base, "/api/pipeline/stop", {})
    time.sleep(2)

    print("[verify] 用带人脸的录像当输入启动管线")
    st, txt = call(base, "/api/pipeline/start",
                    {"source": args.source, "enhance": False, "trt": False,
                     "width": 1280, "height": 720, "input": f"video:{args.video}"})
    print("  ", txt[:160])
    if st != 200:
        return 2
    time.sleep(10)

    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    stats = state.get("pipeline", {}).get("stats") or {}
    hit = stats.get("face_hit_rate")
    print(f"[verify] 管线 frames={stats.get('frames')} 人脸命中率={hit}")
    if not hit:
        print("[verify] 录像里没检出人脸，这段验证不成立，先停下")
        call(base, "/api/pipeline/stop", {})
        return 2

    print("[verify] 起虚拟摄像头 + 设备回路")
    call(base, "/api/vcam/start", {"device": VCAM_DEVICE, "width": 1280, "height": 720})
    call(base, "/api/vcam/preview/start", {})
    time.sleep(8)

    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    pipe_url = state["preview_url"]
    lb_url = state["loopback_url"]
    print(f"[verify] 管线输出 {pipe_url} / 设备回路 {lb_url}")

    lb_swap = fetch_jpeg(lb_url)
    pipe_swap = fetch_jpeg(pipe_url)
    print(f"[verify] 换脸中：设备回路 {len(lb_swap)}B / 管线输出 {len(pipe_swap)}B")

    # 对照组：同一模式下再取一帧（输入是冻结画面 → 两帧只差 JPEG 噪声）
    time.sleep(2)
    lb_swap2 = fetch_jpeg(lb_url)
    pipe_swap2 = fetch_jpeg(pipe_url)
    ctrl_lb = mean_abs_diff(lb_swap, lb_swap2)
    ctrl_pipe = mean_abs_diff(pipe_swap, pipe_swap2)
    print(f"[verify] 对照组（同模式两帧的差 = 噪声底）：设备回路 {ctrl_lb:.3f} / 管线输出 {ctrl_pipe:.3f}")

    print("[verify] 关闭换脸（直通原画面）")
    st, txt = call(base, "/api/swap/set", {"on": False})
    print("  ", txt[:120])
    time.sleep(6)
    lb_pass = fetch_jpeg(lb_url)
    pipe_pass = fetch_jpeg(pipe_url)
    print(f"[verify] 直通中：设备回路 {len(lb_pass)}B / 管线输出 {len(pipe_pass)}B")

    d_lb = mean_abs_diff(lb_swap, lb_pass)
    d_pipe = mean_abs_diff(pipe_swap, pipe_pass)
    print(f"[verify] 平均像素差：设备回路 {d_lb:.3f} / 管线输出 {d_pipe:.3f}")

    # 存图当证据（换脸/直通 各一张，设备回路那一路）
    out = ROOT / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("loopback_switch_swap.jpg", lb_swap),
        ("loopback_switch_passthrough.jpg", lb_pass),
        ("pipe_switch_swap.jpg", pipe_swap),
        ("pipe_switch_passthrough.jpg", pipe_pass),
    ):
        if data:
            (out / name).write_bytes(data)
            print(f"[verify] 已存 {out / name}")

    ok_pipe = d_pipe > 0.5
    ok_lb = d_lb > 0.5
    print(f"[verify] {'[PASS]' if ok_pipe else '[FAIL]'} 管线输出：换脸/直通 两帧确实不同")
    print(f"[verify] {'[PASS]' if ok_lb else '[FAIL]'} 设备回路：换脸/直通 两帧确实不同")

    call(base, "/api/swap/set", {"on": True})
    if not args.keep_running:
        print("[verify] 收尾：停管线（释放资源）")
        call(base, "/api/vcam/preview/stop", {})
        call(base, "/api/vcam/stop", {})
        call(base, "/api/pipeline/stop", {})
    return 0 if (ok_pipe and ok_lb) else 1


if __name__ == "__main__":
    sys.exit(main())
