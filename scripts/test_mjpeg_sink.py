"""MJPEG 出口自测（不碰 GPU / 不碰摄像头）。

验证三件事：
1. /snapshot.jpg 返回合法 JPEG（magic bytes + 可解码）
2. /stream 返回 multipart，且能连续拿到多帧（是活的流，不是一张死图）
3. 端口被占用时能明确报错而不是静默失败

用法：
    python scripts\\test_mjpeg_sink.py
"""

from __future__ import annotations

import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mjpeg_sink import MjpegSink  # noqa: E402

PORT = 13006
OK = "  [PASS]"
FAIL = "  [FAIL]"


def check(name: str, cond: bool, extra: str = "") -> bool:
    print(f"{OK if cond else FAIL} {name}{(' — ' + extra) if extra else ''}")
    return cond


def main() -> int:
    results = []

    # --- 1. snapshot ---
    sink = MjpegSink(port=PORT, quality=85)
    sink.start()
    print(f"[test] MJPEG 服务已起: {sink.url}")
    frame = np.zeros((720, 1280, 3), np.uint8)
    cv2.putText(frame, "frame-0", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4)
    sink.push(frame)

    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/snapshot.jpg", timeout=5) as r:
        data = r.read()
        ctype = r.headers.get("Content-Type")
    results.append(check("snapshot 返回 200 + image/jpeg", ctype == "image/jpeg", str(ctype)))
    results.append(check("snapshot 是合法 JPEG", data[:2] == b"\xff\xd8", f"{len(data)} bytes"))
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    results.append(check("snapshot 可解码且尺寸 1280x720", img is not None and img.shape[:2] == (720, 1280),
                          str(None if img is None else img.shape)))

    # --- 2. stream 是活的（能拿到多帧） ---
    got = {"n": 0, "last": b""}

    def reader():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/stream", timeout=10) as r:
                buf = b""
                deadline = time.time() + 8
                while time.time() < deadline and got["n"] < 5:
                    chunk = r.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    got["n"] = buf.count(b"--livefaceswapframe")
                    got["last"] = buf[-64:]
        except Exception as e:  # noqa: BLE001
            print("[test] stream 读取异常:", e)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    for i in range(1, 40):
        f = np.zeros((720, 1280, 3), np.uint8)
        cv2.putText(f, f"frame-{i}", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4)
        sink.push(f)
        time.sleep(0.03)
    t.join(timeout=12)
    results.append(check("stream 连续收到多帧（是活流）", got["n"] >= 3, f"收到 {got['n']} 个分界标记"))
    results.append(check("stream 带 boundary 分界", b"livefaceswapframe" in got["last"] or got["n"] >= 3))

    st = sink.stats()
    results.append(check("stats 记录了编码耗时", st["encode_ms_avg"] is not None, f"avg={st['encode_ms_avg']} ms"))

    # --- 2b. OBS 页面路由 ---
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/obs", timeout=5) as r:
        html = r.read().decode("utf-8", "replace")
        ctype = r.headers.get("Content-Type")
    results.append(check("/obs 返回 HTML", "text/html" in (ctype or ""), str(ctype)))
    results.append(check("/obs 已把端口替换成实际端口", f":{PORT}/stream" in html, "占位符应被替换"))
    results.append(check("/obs 里 img.src 是 JS 后设的（避免 load 永不触发）",
                          "img.src" in html and "<img id=\"cam\" alt=" in html))
    sink.stop()

    # --- 3. 端口占用 ---
    s2 = MjpegSink(port=PORT)
    s2.start()
    s3 = MjpegSink(port=PORT)
    err = None
    try:
        s3.start()
    except OSError as e:
        err = e
    results.append(check("端口被占用时明确报错", isinstance(err, OSError), str(err)))
    s2.stop()
    s3.stop()

    passed = sum(1 for r in results if r)
    print(f"[test] {passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
