"""读 Voicemeeter 面板上的路由按钮状态（每条输入条的 A / B 亮没亮）。

为什么必须有这个工具：
Voicemeeter 一旦崩溃重启，**所有输入条的路由会被清空**（实测：重启后
Voicemeeter Input 那条的 A/B 全灭 → 变声写进去也不会进任何母线 → 全部静音）。
而路由状态**只存在于界面和注册表里，代码完全看不见** —— 本项目以前
只能靠人肉盯界面，于是出了「长时间没响应 → 以为坏了」的事故。

判读方式：抓 Voicemeeter 主窗口的图，按钮中心区域的平均亮度。
  · 选中 = 亮绿色（明显亮）
  · 未选 = 深灰绿（暗）

用法：
    python scripts\\vm_panel_state.py            # 打印路由表
    python scripts\\vm_panel_state.py --shot out.png
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import struct
import sys
from pathlib import Path

OUT = Path(r"C:\AI\live-faceswap\outputs\diag")


# ---------- 窗口与截图 ----------
def _user32():
    u = ctypes.windll.user32
    u.EnumWindows.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    u.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
    u.GetWindowTextW.argtypes = [ctypes.c_void_p, wt.LPWSTR, ctypes.c_int]
    u.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wt.RECT)]
    u.PrintWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    return u


def find_window(title: str) -> int:
    u = _user32()
    found = [0]

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def cb(h, _l):
        n = u.GetWindowTextLengthW(h)
        if n:
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(h, buf, n + 1)
            if buf.value == title:
                found[0] = h
                return False
        return True

    u.EnumWindows(cb, None)
    return found[0]


def capture(hwnd: int, path: Path, move_to=(60, 60, 980, 660)) -> tuple[int, int]:
    u = _user32()
    u.MoveWindow.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_bool]
    u.MoveWindow(hwnd, *move_to, True)
    r = wt.RECT()
    u.GetWindowRect(hwnd, ctypes.byref(r))
    w, h = r.right - r.left, r.bottom - r.top
    from PIL import Image
    img = Image.new("RGB", (w, h))
    data = img.tobytes()
    dc = ctypes.windll.user32.GetWindowDC(hwnd)
    mem_dc = ctypes.windll.gdi32.CreateCompatibleDC(dc)
    bmp = ctypes.windll.gdi32.CreateCompatibleBitmap(dc, w, h)
    ctypes.windll.gdi32.SelectObject(mem_dc, bmp)
    ctypes.windll.user32.PrintWindow(hwnd, mem_dc, 2)
    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                    ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                    ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                    ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                    ("biClrImportant", ctypes.c_uint32)]
    bi = BITMAPINFOHEADER()
    bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.biWidth = w
    bi.biHeight = -h
    bi.biPlanes = 1
    bi.biBitCount = 32
    bi.biCompression = 0
    buf = ctypes.create_string_buffer(w * h * 4)
    ctypes.windll.gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bi), 0)
    ctypes.windll.gdi32.DeleteObject(bmp)
    ctypes.windll.gdi32.DeleteDC(mem_dc)
    ctypes.windll.user32.ReleaseDC(hwnd, dc)
    img = Image.frombuffer("RGB", (w, h), buf.raw, "raw", "BGRX", 0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return w, h


# ---------- 面板几何（实测自 Voicemeeter Standard 980x660）----------
# 三条输入条（列）：Stereo Input 1 / Stereo Input 2 / VIRTUAL INPUT(Voicemeeter Input)
STRIPS = [
    ("Stereo Input 1", 108),
    ("Stereo Input 2", 342),
    ("Voicemeeter Input (虚拟条)", 575),
]
ROW_A = 344
ROW_B = 397


def brightness(img, x: int, y: int, r: int = 11) -> float:
    px = img.crop((x - r, y - r, x + r, y + r)).convert("L")
    hist = px.histogram()
    total = sum(hist)
    s = sum(i * c for i, c in enumerate(hist))
    return s / total if total else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", default="")
    ap.add_argument("--threshold", type=float, default=95.0)
    args = ap.parse_args()

    hwnd = find_window("Voicemeeter Standard")
    if not hwnd:
        print("❌ 没找到 Voicemeeter Standard 窗口（Voicemeeter 没在跑？）")
        return 2
    shot = Path(args.shot) if args.shot else OUT / "vm_state.png"
    w, h = capture(hwnd, shot)
    from PIL import Image
    img = Image.open(shot)

    print(f"Voicemeeter 面板已抓取：{shot}（{w}x{h}）")
    print(f"{'输入条':<32} {'A1':<12} {'B1':<12}")
    bad = []
    for name, x in STRIPS:
        ba = brightness(img, x, ROW_A)
        bb = brightness(img, x, ROW_B)
        a_on = ba >= args.threshold
        b_on = bb >= args.threshold
        print(f"  {name:<30} {'● 亮' if a_on else '○ 暗':<10} "
              f"{'● 亮' if b_on else '○ 暗':<10}  (亮度 A={ba:.0f} B={bb:.0f})")
        if name.startswith("Voicemeeter Input"):
            if not b_on:
                bad.append("虚拟条没有进 B1 → 变声送不出去（QQ 会听不到）")
            if a_on:
                bad.append("虚拟条同时进了 A1 → 变声会进物理耳机 → 回授蜂鸣风险")
    print()
    if bad:
        for b in bad:
            print("⚠ " + b)
        print("\n修法：在 Voicemeeter 界面上，VIRTUAL INPUT「Voicemeeter Input」那条"
              "输入条只点 **B** 按钮（不要点 A）。")
    else:
        print("✅ 路由正确：变声只进 B1，不进 A1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
