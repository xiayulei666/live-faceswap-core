"""诊断：MJPEG 预览客户端会不会把管线堵慢？

背景：
  - 手动跑（没人连 13005）：msmf + 换脸 + 命中 1.0 = **93.9 ms/帧**
  - WebUI 原生跑（浏览器页面连着 13005）：**132~137 ms/帧**
  差 ~40ms，怀疑是 MJPEG 出口往浏览器写数据时被拖住（后台标签页被浏览器节流，
  socket 缓冲写满 → 管线线程卡在 send 上）。

这个脚本分三段：
  阶段1 无客户端      → 基线
  阶段2 挂一个「慢客户端」（故意读得很慢）→ 看管线是否被拖住
  阶段3 杀掉客户端    → 看是否立刻恢复

用法：
    python scripts\\diag_client_stall.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
OUT = ROOT / "outputs"
URL = "http://127.0.0.1:13005/stream"


def read_stats(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}


def main() -> int:
    flag = OUT / "swap_on.flag"
    flag.write_text("on", encoding="ascii")
    live = OUT / "diag_stall_live.json"
    metrics = OUT / "diag_stall_metrics.json"
    for p in (live, metrics):
        p.unlink(missing_ok=True)

    cmd = [
        str(PY), str(ROOT / "scripts" / "faceswap.py"),
        "--source", str(ROOT / "assets" / "source_face_front.jpg"),
        "--input", "camera:0", "--mode", "both",
        "--width", "1280", "--height", "720",
        "--backend", "msmf", "--display", "1280x720",
        "--seconds", "0", "--max-frames", "900",
        "--enhance", "--fine-timing", "--no-preview",
        "--mjpeg-port", "13005",
        "--swap-toggle", str(flag),
        "--out", str(OUT / "diag_stall.mp4"),
        "--metrics", str(metrics),
        "--live-stats", str(live),
    ]
    print("[stall] 起管线 …", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, cwd=str(ROOT))
    time.sleep(12)  # 等模型加载 + 摄像头就绪

    def snap(tag: str) -> dict:
        s = read_stats(live)
        ft = s.get("fine_timing") or {}
        print(f"[stall] {tag:<14} fps={s.get('fps')} ms={s.get('avg_frame_ms')} "
              f"p95={s.get('p95_frame_ms')} 命中={s.get('face_hit_rate')} "
              f"客户端={(s.get('mjpeg') or {}).get('clients')} "
              f"解析={(s.get('region_parser') or {}).get('parse_ms_avg')} "
              f"增强={ft.get('enhance_ms')}", flush=True)
        return s

    s1 = snap("阶段1 无客户端")

    stop = threading.Event()

    def slow_client():
        try:
            r = urllib.request.urlopen(URL, timeout=30)
            while not stop.is_set():
                chunk = r.read(512)
                if not chunk:
                    break
                time.sleep(0.35)   # 故意读得很慢（≈1.4 KB/s）
        except Exception:
            pass

    print("[stall] 挂一个慢客户端 …", flush=True)
    th = threading.Thread(target=slow_client, daemon=True)
    th.start()
    time.sleep(22)
    s2 = snap("阶段2 挂慢客户端")

    stop.set()
    try:
        th.join(timeout=3)
    except Exception:
        pass
    time.sleep(18)
    s3 = snap("阶段3 客户端已断")

    print("\n==== 结论 ====")
    for tag, s in (("无客户端", s1), ("慢客户端", s2), ("断开后", s3)):
        print(f"  {tag:<8} {s.get('avg_frame_ms')} ms/帧   fps={s.get('fps')}")
    d = (s2.get("avg_frame_ms") or 0) - (s1.get("avg_frame_ms") or 0)
    print(f"\n  挂上慢客户端后，每帧增加 {d:.1f} ms"
          f"  →  {'确认：预览客户端会拖慢管线' if d > 8 else '基本没有影响'}")

    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
