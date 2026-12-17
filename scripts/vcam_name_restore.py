# -*- coding: utf-8 -*-
"""一键把虚拟摄像头设备名**改回**「OBS Virtual Camera」。

2026-12-16 为了绕过腾讯 LiteAV 的按名过滤（directshow_capability_list.cc 里
有 "Virtual"），把设备显示名改成了「HD Pro Webcam 2026」。
本脚本负责完整回滚（4 处 DeviceClasses + 3 处 Classes）。

用法：
    python scripts\\vcam_name_restore.py          # 回滚
    python scripts\\vcam_name_restore.py --show   # 只看现状
"""
from __future__ import annotations

import subprocess
import sys

OLD_DSHOW = "OBS Virtual Camera"
OLD_MF = "OBS Virtual Camera (Windows 虚拟摄像头)"
NEW_DSHOW = "HD Pro Webcam 2026"
NEW_MF = "HD Pro Webcam 2026 (Windows 虚拟摄像头)"

CLASSES_KEYS = [
    r"HKLM\SOFTWARE\Classes\CLSID\{860BB310-5D01-11d0-BD3B-00A0C911CE86}\Instance\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}",
    r"HKLM\SOFTWARE\Classes\WOW6432Node\CLSID\{860BB310-5D01-11d0-BD3B-00A0C911CE86}\Instance\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}",
]
CLASSES_DEFAULTS = [
    r"HKLM\SOFTWARE\Classes\CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}",
    r"HKLM\SOFTWARE\Classes\WOW6432Node\CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}",
]
DEVICE_CLASS_ROOTS = [
    r"HKLM\SYSTEM\CurrentControlSet\Control\DeviceClasses",
    r"HKLM\SYSTEM\ControlSet001\Control\DeviceClasses",
]


def reg(*args):
    return subprocess.run(["reg", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def find_device_class_keys():
    keys = []
    for root in DEVICE_CLASS_ROOTS:
        out = reg("query", root, "/s", "/f", NEW_MF, "/t", "REG_SZ").stdout
        cur = None
        for line in out.splitlines():
            if line.startswith("HKEY_"):
                cur = line.strip()
            elif "FriendlyName" in line and cur:
                keys.append(cur)
                cur = None
    return keys


def show():
    print("当前设备名：")
    for k in CLASSES_KEYS + CLASSES_DEFAULTS:
        r = reg("query", k, "/v", "FriendlyName" if "Instance" in k else "@")
        val = ""
        for line in r.stdout.splitlines():
            if "REG_SZ" in line:
                val = line.split("REG_SZ", 1)[1].strip()
        if not val:
            r = reg("query", k)
            for line in r.stdout.splitlines():
                if "(Default)" in line:
                    val = line.strip()
        print("  %-100s %s" % (k[-100:], val))
    for k in find_device_class_keys():
        r = reg("query", k, "/v", "FriendlyName")
        val = ""
        for line in r.stdout.splitlines():
            if "REG_SZ" in line:
                val = line.split("REG_SZ", 1)[1].strip()
        print("  %-100s %s" % (k[-100:], val))


def restore():
    n = 0
    for k in CLASSES_KEYS:
        reg("add", k, "/v", "FriendlyName", "/t", "REG_SZ", "/d", OLD_DSHOW, "/f")
        n += 1
    for k in CLASSES_DEFAULTS:
        # 默认值要用 /ve（/v "@" 在 reg add 里不是默认值）
        reg("add", k, "/ve", "/t", "REG_SZ", "/d", OLD_DSHOW, "/f")
        n += 1
    for k in find_device_class_keys():
        reg("add", k, "/v", "FriendlyName", "/t", "REG_SZ", "/d", OLD_MF, "/f")
        n += 1
    print("已回滚 %d 处。改完要**重启 QQ**才会重新枚举。" % n)
    print("（推流不需要改：生产者名一直是 'OBS Virtual Camera'，见 vcam_device.PRODUCER_NAME）")


if __name__ == "__main__":
    if "--show" in sys.argv:
        show()
    else:
        restore()
