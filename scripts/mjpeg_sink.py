"""MJPEG HTTP 出口（给 OBS / 浏览器 / 推流软件取流）。

用途：把实时换脸后的画面推成一个本机 HTTP MJPEG 流，
OBS 用「浏览器源」直接引 http://127.0.0.1:<port>/stream 就能收。

说明：
- 只监听 127.0.0.1，不对外暴露。
- 每个客户端一个线程（ThreadingHTTPServer），慢客户端不会拖住采集循环。
- 帧是「最新一帧覆盖」语义（丢帧不排队），延迟低、不会越积越慢。

实测/使用记录：
- 2026-12-13 首次实现，配合 faceswap.py --mjpeg-port 使用。
"""

from __future__ import annotations

import threading
import time
import sys
import socket as _socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

BOUNDARY = "livefaceswapframe"


class _ExclusiveServer(ThreadingHTTPServer):
    """不允许「同端口第二个实例」。

    Windows 上 http.server 默认 allow_reuse_address=True = SO_REUSEADDR，
    第二个实例会直接抢同一个端口（连接随机落到谁手里），是个隐蔽的坑。
    这里关掉它，让端口冲突直接抛错。
    """

    allow_reuse_address = False
    request_queue_size = 8

    def handle_error(self, request, client_address):
        """客户端断开（浏览器关页 / 刷新）是常态，不该打一屏堆栈。"""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class MjpegSink:
    """把 BGR 帧编码成 JPEG 并以 multipart/x-mixed-replace 推给浏览器。"""

    def __init__(self, port: int = 13005, quality: int = 85, host: str = "127.0.0.1"):
        self.port = int(port)
        self.quality = int(quality)
        self.host = host
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()
        self._latest: Optional[bytes] = None
        self._seq = 0
        self._encode_ms: list[float] = []
        self._clients = 0
        self._lock = threading.Lock()

    # ---------- 生命周期 ----------
    def start(self) -> None:
        if self._server is not None:
            return
        # 先用「独占」的普通 socket 探一下端口：占用时立刻给出明确错误
        probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        try:
            probe.bind((self.host, self.port))
        except OSError as e:
            probe.close()
            raise OSError(
                f"端口 {self.host}:{self.port} 已被占用（另一个 live-faceswap 实例？），换一个端口"
            ) from e
        probe.close()
        sink = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # 静音访问日志
                pass

            def _send_headers(self, ctype: str, length: Optional[int] = None):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                if length is not None:
                    self.send_header("Content-Length", str(length))
                self.end_headers()

            def do_GET(self):  # noqa: N802
                path = self.path.split("?")[0]
                if path == "/snapshot.jpg":
                    data = sink._get_latest()
                    if data is None:
                        self.send_error(503, "no frame yet")
                        return
                    self._send_headers("image/jpeg", len(data))
                    self.wfile.write(data)
                    return
                if path in ("/", "/obs", "/obs.html"):
                    sink._serve_obs_page(self)
                    return
                if path in ("/stream", "/stream.mjpeg"):
                    sink._serve_stream(self)
                    return
                self.send_error(404, "not found")

        self._server = _ExclusiveServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        with self._cond:
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._server = None
        self._thread = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/stream"

    @property
    def snapshot_url(self) -> str:
        return f"http://{self.host}:{self.port}/snapshot.jpg"

    # ---------- 数据 ----------
    def push(self, frame: np.ndarray) -> None:
        """把一帧 BGR 画面编码并推给所有订阅者（非阻塞）。"""
        t0 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._cond:
            self._latest = data
            self._seq += 1
            self._cond.notify_all()
        with self._lock:
            self._encode_ms.append((time.perf_counter() - t0) * 1000)
            if len(self._encode_ms) > 2000:
                del self._encode_ms[:1000]

    def push_jpeg(self, data: bytes) -> None:
        """直接推一段已经编码好的 JPEG（不再二次编码）。

        用途：设备回路（vcam_loopback.py）拿到的就是 ffmpeg 编码好的 JPEG，
        直接推出去省掉一次 decode+encode。
        """
        if not data:
            return
        with self._cond:
            self._latest = bytes(data)
            self._seq += 1
            self._cond.notify_all()

    def _get_latest(self) -> Optional[bytes]:
        with self._cond:
            return self._latest

    def _obs_html(self) -> str:
        """OBS 浏览器源页面（读 assets/obs_source.html，占位符替换成实际端口）。"""
        page = Path(__file__).resolve().parent.parent / "assets" / "obs_source.html"
        try:
            html = page.read_text(encoding="utf-8")
        except OSError:
            html = (
                "<!DOCTYPE html><html><body style='margin:0;background:#000'>"
                "<img id='cam' style='width:100%;height:100%;object-fit:contain'>"
                "</body></html>"
            )
        return html.replace("__PORT__", str(self.port))

    def _serve_obs_page(self, handler: BaseHTTPRequestHandler):
        data = self._obs_html().encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(data)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        try:
            handler.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_stream(self, handler: BaseHTTPRequestHandler):
        sink = self
        with sink._lock:
            sink._clients += 1
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            handler.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            handler.send_header("Pragma", "no-cache")
            handler.end_headers()
            last_seq = -1
            while True:
                with sink._cond:
                    if sink._seq == last_seq:
                        sink._cond.wait(timeout=2.0)
                    seq = sink._seq
                    data = sink._latest
                if data is None or seq == last_seq:
                    continue
                last_seq = seq
                try:
                    handler.wfile.write(
                        b"--" + BOUNDARY.encode() + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                    )
                except (BrokenPipeError, ConnectionResetError):
                    break
        finally:
            with sink._lock:
                sink._clients -= 1

    # ---------- 指标 ----------
    def stats(self) -> dict:
        with self._lock:
            enc = list(self._encode_ms)
            clients = self._clients
        return {
            "url": self.url,
            "snapshot_url": self.snapshot_url,
            "clients": clients,
            "encode_ms_avg": round(float(np.mean(enc)), 2) if enc else None,
            "encode_ms_p95": round(float(np.percentile(enc, 95)), 2) if enc else None,
        }
