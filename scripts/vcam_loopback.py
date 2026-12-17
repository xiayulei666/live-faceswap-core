"""把虚拟摄像头设备**读回来**，在 Web 页面里显示「别的软件看到的那一路画面」。

为什么要绕一圈读回来：
  虚拟摄像头是「写进去」的设备。页面里想看的是「读出来」的效果（设备回路），
  这样才能确认推给 OBS / 微信 / 会议软件的那一路到底长什么样，
  而不是只看自己这一侧的输出。

为什么用 ffmpeg 而不是 OpenCV：
  本机实测 OpenCV 按**设备名**打不开 OBS Virtual Camera（CAP_DSHOW / CAP_MSMF / CAP_ANY 全失败），
  只有索引 3 能开且不稳定；ffmpeg 的 dshow 能按名字读（本机实测通过，见 README）。

实测记录（2026-12-13）：
  - **推流进程在跑时**，ffmpeg 读到 1280x720@30（16:9，和摄像头一致）。
  - **推流没跑时**，设备回落到 640x480（4:3，空白/黑）。
    → 所以预览区的长宽比要按「实际读到的分辨率」显示，不能写死 16:9。

用法：
    python scripts\\vcam_loopback.py --device "OBS Virtual Camera" --port 13007

状态 JSON（给 WebUI 读）：
    python scripts\\vcam_loopback.py --stats outputs\\loopback_stats.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
# 虚拟摄像头设备名的唯一真源（2026-12-16：设备改名，见 scripts\vcam_device.py）
import vcam_device  # noqa: E402

VCAM_DEVICE = vcam_device.device_name()

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


# --------------------------------------------------------------------------- 工具
def find_ffmpeg(explicit: str = "") -> str:
    """找 ffmpeg：显式参数 → 环境变量 → 本机常见位置 → PATH。"""
    if explicit:
        return explicit
    env = os.environ.get("LIVE_FSWAP_FFMPEG", "")
    if env and Path(env).exists():
        return env
    ai = Path("C:/AI")
    if ai.is_dir():
        for p in sorted(ai.glob("ffmpeg-*/bin/ffmpeg.exe")):
            return str(p)
        for p in sorted(ai.glob("ffmpeg*/bin/ffmpeg.exe")):
            return str(p)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError(
        "找不到 ffmpeg。装一个（解压到 C:\\AI\\ffmpeg-<版本>\\）或用 --ffmpeg 指定，"
        "也可以设环境变量 LIVE_FSWAP_FFMPEG。"
    )


def jpeg_size(data: bytes) -> tuple[int, int]:
    """从 JPEG 字节里读出 (宽, 高)（找 SOF 段）。读不出就 (0, 0)。"""
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return w, h
        i += 2 + seg_len
    return 0, 0


def iter_jpeg_frames(buf: bytearray):
    """从字节流里切出完整 JPEG 帧（SOI ... EOI）。返回 (帧, 剩余缓冲)。"""
    while True:
        s = buf.find(SOI)
        if s < 0:
            # 头部残留丢掉（保留最后 1 字节，防止 FFD8 被切在两个块之间）
            if len(buf) > 1:
                del buf[:-1]
            return
        if s > 0:
            del buf[:s]
        e = buf.find(EOI, 2)
        if e < 0:
            return
        frame = bytes(buf[: e + 2])
        del buf[: e + 2]
        yield frame


def _write_stats(path: str, data: dict) -> None:
    if not path:
        return
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# --------------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="读回虚拟摄像头设备并以 MJPEG 暴露（本机预览用）")
    ap.add_argument("--device", default=VCAM_DEVICE, help="DirectShow 视频设备名（默认取 vcam_device 唯一真源）")
    ap.add_argument("--port", type=int, default=13007, help="MJPEG 出口端口")
    ap.add_argument("--stats", default="", help="状态 JSON 输出路径（给 WebUI 读）")
    ap.add_argument("--ffmpeg", default="", help="ffmpeg 可执行文件路径（空=自动找）")
    ap.add_argument("--quality", type=int, default=5, help="ffmpeg mjpeg 质量（1-31，越小越好）")
    ap.add_argument("--fps", type=int, default=30, help="读设备时请求的帧率（设备不支持会忽略）")
    args = ap.parse_args()

    try:
        ffmpeg = find_ffmpeg(args.ffmpeg)
    except FileNotFoundError as e:
        msg = str(e)
        print(f"[loopback] {msg}", file=sys.stderr)
        _write_stats(args.stats, {"ok": False, "error": msg, "frames": 0})
        return 2
    print(f"[loopback] ffmpeg: {ffmpeg}", flush=True)

    sys.path.insert(0, str(ROOT / "scripts"))
    from mjpeg_sink import MjpegSink  # noqa: E402

    try:
        sink = MjpegSink(port=args.port, quality=85)
        sink.start()
    except OSError as e:
        msg = f"起 MJPEG 出口失败: {e}"
        print(f"[loopback] {msg}", file=sys.stderr)
        _write_stats(args.stats, {"ok": False, "error": msg, "frames": 0})
        return 2
    print(f"[loopback] 设备回路出口: {sink.url}", flush=True)

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-fflags", "nobuffer", "-flush_packets", "1",
        "-f", "dshow", "-i", f"video={args.device}",
        "-f", "mjpeg", "-q:v", str(args.quality),
        "pipe:1",
    ]
    print(f"[loopback] 读取设备: {args.device}", flush=True)

    frames = 0
    t0 = time.perf_counter()
    last_report = t0
    width = height = 0
    buf = bytearray()
    stopping = False
    try:
        while not stopping:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            print(f"[loopback] ffmpeg 已启动 (pid={proc.pid})", flush=True)
            try:
                while True:
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    buf += chunk
                    for jpeg in iter_jpeg_frames(buf):
                        w, h = jpeg_size(jpeg)
                        if w:
                            width, height = w, h
                        sink.push_jpeg(jpeg)
                        frames += 1
                        now = time.perf_counter()
                        if now - last_report >= 1.0:
                            last_report = now
                            fps = frames / max(now - t0, 1e-6)
                            print(
                                f"[loopback] 已读 {frames} 帧（{fps:.1f} fps，{width}x{height}）",
                                flush=True,
                            )
                            _write_stats(
                                args.stats,
                                {
                                    "ok": True,
                                    "device": args.device,
                                    "frames": frames,
                                    "fps": round(fps, 2),
                                    "width": width,
                                    "height": height,
                                    "error": None,
                                },
                            )
            except Exception as e:  # noqa: BLE001
                print(f"[loopback] 读流出错: {type(e).__name__}: {e}", flush=True)
            finally:
                try:
                    proc.stdout.close()
                except Exception:  # noqa: BLE001
                    pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            # 设备被占用 / 推流停了 → 等一会儿重连
            print("[loopback] ffmpeg 退出，2s 后重连 ...", flush=True)
            _write_stats(
                args.stats,
                {
                    "ok": False,
                    "device": args.device,
                    "frames": frames,
                    "fps": 0.0,
                    "width": width,
                    "height": height,
                    "error": "读设备的 ffmpeg 退出了，正在重连",
                },
            )
            time.sleep(2.0)
    except KeyboardInterrupt:
        stopping = True
    finally:
        try:
            sink.stop()
        except Exception:  # noqa: BLE001
            pass

    _write_stats(
        args.stats,
        {
            "ok": True,
            "device": args.device,
            "frames": frames,
            "fps": 0.0,
            "width": width,
            "height": height,
            "error": None,
            "stopped": True,
        },
    )
    print(f"[loopback] 已停止，共读 {frames} 帧", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
