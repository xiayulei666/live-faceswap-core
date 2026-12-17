# -*- coding: utf-8 -*-
"""虚拟摄像头设备名的**唯一真源**。

为什么需要这个文件（2026-12-16 实测）：
    · 腾讯 QQ 的视频采集走**自研 AVSDK/LiteAV**（AVSDKPlugin.dll + liteav.dll），
      它的 DirectShow 采集层有一份**按设备名**的黑名单/能力名单：
          liteav.dll → video/capturer/camera/win/directshow_capability_list.cc
              ["Virtual", "VoiceMeeter Output", "Stereo", "Mixed Output"]
          liteav.dll → video/capturer/camera/win/camera_device_directshow.cc
              [camera_service] : GetCameraDeviceList: device_name =
      → 设备名里带 "Virtual"（如 "OBS Virtual Camera"）可能被它直接过滤掉，
        导致 QQ 下拉里看得到、实际采集时却找不到 → 视频黑屏。
    · 显示名**不在注册表**（改注册表 CLSID 的 (default) 不影响 DirectShow 枚举），
      而是在 obs-virtualcam-module64.dll 的字符串资源里（UTF-16，两处）。
      所以真正生效的改名 = **patch dll**（等长替换）。

    本模块从注册表读 CLSID 的显示名作为**运行时真值**：
      注册表里存的名字 = 我们 patch dll 时用的名字 = 代码里用的名字 = QQ 下拉里看到的名字
      四者必须一致，改任一处都要同步改其余三处。

设备名当前值（2026-12-16）：
    OBS Virtual Camera  →  HD Pro Webcam 2026
    （刻意不含 Virtual / OBS / Screen / Capture 等可能命中腾讯名单的词）

回滚：
    python scripts\\vcam_device.py --show
    （改回方法见 README §9.25）
"""
from __future__ import annotations

import winreg

CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
REG_PATH = r"SOFTWARE\Classes\CLSID\%s" % CLSID

# 注册表读不到时的兜底（必须与 dll 里 patch 后的名字一致）
FALLBACK = "HD Pro Webcam 2026"

# 被判定为「可能命中腾讯 LiteAV 设备名名单」的关键词（改名前自检用）
RISKY_WORDS = ("virtual", "obs", "screen", "capture", "voicemeeter", "mixed output")


def device_name(default: str = FALLBACK) -> str:
    """返回当前虚拟摄像头的设备名（注册表优先）。"""
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, REG_PATH) as k:
            val, _ = winreg.QueryValueEx(k, "")
            if val and val.strip():
                return val.strip()
    except OSError:
        pass
    return default


DEVICE = device_name()

# ⚠ 两个名字必须分开（2026-12-16 实测）：
#   · PRODUCER_NAME —— **pyvirtualcam 原生后端唯一认的名字**（硬编码在 .pyd 里）。
#     传别的名字会报：
#       'obs' backend: This backend supports only the 'OBS Virtual Camera' device.
#     传这个旧名（或 device=None 自动选）**照样能打开** —— 原生后端是按 DLL 走的，
#     不靠 DirectShow 枚举名，所以外部枚举名改了也不影响它。
#   · device_name() —— **外部枚举出来的名字**（腾讯 LiteAV / Chrome / ffmpeg 看到的那个）。
#     注册表里改了 FriendlyName 就会变，腾讯按这个名字过滤设备。
PRODUCER_NAME = "OBS Virtual Camera"


def risky_words_in(name: str) -> list:
    low = name.lower()
    return [w for w in RISKY_WORDS if w in low]


if __name__ == "__main__":
    import sys
    n = device_name()
    print("当前设备名:", n)
    r = risky_words_in(n)
    print("命中风险词:", r if r else "（无）")
    if "--check" in sys.argv:
        # 顺带确认 dll 里的字符串是否已改成同名
        import re
        dll = (r"C:\AI\ai-avatar-live\vendor\obs-studio\core\win-dshow\data"
               r"\obs-virtualcam-module64.dll")
        with open(dll, "rb") as f:
            data = f.read()
        for cand in (n, "OBS Virtual Camera"):
            hits = len(re.findall(re.escape(cand.encode("utf-16-le")), data))
            print("  dll 里 %-22s UTF-16 出现 %d 次" % (cand, hits))
