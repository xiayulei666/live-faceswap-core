"""诊断：逐张统计 PNG 的像素统计，判断「画面是黑的 / 冻结的旧帧 / 正常」。

用法：
    python scripts\\diag_frame_stats.py outputs\\diag\\loop13005.png outputs\\diag\\loop13007.png ...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def load(path: Path):
    try:
        import cv2
    except ImportError:
        cv2 = None
    data = np.fromfile(path, dtype=np.uint8)
    if cv2 is not None:
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img[:, :, ::-1]  # BGR -> RGB
    # 退路：纯 numpy 解 PNG（只支持 8bit RGB）
    import struct
    import zlib
    buf = path.read_bytes()
    assert buf[:8] == b"\x89PNG\r\n\x1a\n", "not png"
    pos = 8
    idat = b""
    w = h = None
    while pos < len(buf):
        ln = struct.unpack(">I", buf[pos:pos + 4])[0]
        typ = buf[pos + 4:pos + 8]
        data_chunk = buf[pos + 8:pos + 8 + ln]
        if typ == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", data_chunk[:10])
            assert depth == 8 and color == 2, f"unsupported png {depth}/{color}"
        elif typ == b"IDAT":
            idat += data_chunk
        elif typ == b"IEND":
            break
        pos += 12 + ln
    raw = zlib.decompress(idat)
    stride = w * 3
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = np.frombuffer(raw[p + 1:p + 1 + stride], dtype=np.uint8).astype(np.int32)
        p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 1:
            cur = line.copy()
            for i in range(3, stride):
                cur[i] = (cur[i] + cur[i - 3]) & 0xFF
        elif ft == 2:
            cur = (line + prev) & 0xFF
        elif ft == 3:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - 3] if i >= 3 else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - 3] if i >= 3 else 0
                b = prev[i]
                c = prev[i - 3] if i >= 3 else 0
                pp = a + b - c
                pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        else:
            raise ValueError(f"bad filter {ft}")
        prev = cur
        out[y] = cur.astype(np.uint8)
    return out.reshape(h, w, 3)


def stats(path: Path) -> dict:
    img = load(path).astype(np.float32)
    g = img.mean(axis=2)
    return {
        "file": path.name,
        "size": f"{img.shape[1]}x{img.shape[0]}",
        "mean": round(float(img.mean()), 2),
        "std": round(float(img.std()), 2),
        "min": int(img.min()),
        "max": int(img.max()),
        "black_ratio": round(float((g < 8).mean()), 4),
        "white_ratio": round(float((g > 245).mean()), 4),
        "bright_ratio": round(float((g > 40).mean()), 4),
        "p5": round(float(np.percentile(g, 5)), 2),
        "p50": round(float(np.percentile(g, 50)), 2),
        "p95": round(float(np.percentile(g, 95)), 2),
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(stats(Path(p)))
