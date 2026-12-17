#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 /pcm 监听流录成 wav（拿来"自己听"和做包络对比）。

用法：python diag_record_pcm.py <秒数> <输出wav> [端口]
"""
from __future__ import annotations

import socket
import sys
import time

import numpy as np
import soundfile as sf

RATE = 48000


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    out = sys.argv[2] if len(sys.argv) > 2 else r"C:\AI\live-faceswap\outputs\diag\audio\pcm_capture.wav"
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 13006

    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(b"GET /pcm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    buf = b""
    while b"\r\n\r\n" not in buf:
        d = s.recv(4096)
        if not d:
            raise SystemExit("连接被关")
        buf += d
    buf = buf.split(b"\r\n\r\n", 1)[1]

    chunks = []
    total = 0
    t_end = time.perf_counter() + seconds
    while total < seconds * RATE:
        s.settimeout(1.0)
        try:
            d = s.recv(65536)
        except socket.timeout:
            continue
        if not d:
            break
        buf += d
        use = len(buf) - (len(buf) % 2)
        chunks.append(buf[:use])
        buf = buf[use:]
        total += use // 2
    s.close()

    data = np.frombuffer(b"".join(chunks), dtype=np.int16).astype(np.float32) / 32768.0
    sf.write(out, data, RATE)
    print(f"录了 {data.size/RATE:.1f}s → {out}")
    print(f"峰值 {20*np.log10(np.max(np.abs(data))+1e-12):.1f} dB   "
          f"均值 {20*np.log10(np.sqrt(np.mean(data**2))+1e-12):.1f} dB")


if __name__ == "__main__":
    main()
