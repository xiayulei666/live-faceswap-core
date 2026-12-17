# -*- coding: utf-8 -*-
"""给 obs-virtualcam-module64.dll 改设备显示名（等长替换，可回滚）。

为什么要改（2026-12-16 实测）：
    腾讯 QQ 的视频采集走**自研 AVSDK/LiteAV**（AVSDKPlugin.dll + liteav.dll），
    它的 DirectShow 采集层有一份**按设备名**的名单：
        liteav.dll → video/capturer/camera/win/directshow_capability_list.cc
            ["Virtual", "VoiceMeeter Output", "Stereo", "Mixed Output"]
        liteav.dll → video/capturer/camera/win/camera_device_directshow.cc
            [camera_service] : GetCameraDeviceList: device_name =
    原设备名 "OBS Virtual Camera" 里带 "Virtual" → 可能被直接过滤掉，
    表现就是：QQ 下拉里看得到它（那是 Chromium 枚举的），但腾讯采集层找不到 → 黑屏。

    显示名**不在注册表**（改 CLSID 的 (default) 不影响 DirectShow 枚举，实测），
    而是在 dll 的 UTF-16 字符串资源里 → 必须 patch dll。

约束：
    · **等长替换**（资源表有偏移表，改长度会破坏 PE 结构）
      "OBS Virtual Camera" = 18 字符 → "HD Pro Webcam 2026" = 18 字符
    · 只改**友好名**那一处；".output module" 那一处是 OBS 内部输出模块标识，
      改了可能让 OBS 本体认不出自己的输出模块 → 不动（--index 可指定）

用法：
    python scripts\\vcam_rename.py --to "HD Pro Webcam 2026"      # 改名
    python scripts\\vcam_rename.py --show                          # 看当前 dll 里的名字
    python scripts\\vcam_rename.py --restore                       # 回滚（用备份）
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

DLL = Path(r"C:\AI\ai-avatar-live\vendor\obs-studio\core\win-dshow\data\obs-virtualcam-module64.dll")
BACKUP_DIR = Path(r"C:\AI\live-faceswap\.trash\vcam_rename_backup")
OLD = "OBS Virtual Camera"
NEW = "HD Pro Webcam 2026"


def occurrences(data: bytes, name: str) -> list:
    pat = name.encode("utf-16-le")
    return [m.start() for m in re.finditer(re.escape(pat), data)]


def show() -> int:
    data = DLL.read_bytes()
    print("dll:", DLL)
    print("大小: %d 字节" % len(data))
    for nm in (OLD, NEW):
        offs = occurrences(data, nm)
        print("  %-22s UTF-16 出现 %d 次 %s" % (nm, len(offs), [hex(o) for o in offs]))
    # ASCII 版本也看一眼
    for nm in (OLD, NEW):
        c = data.count(nm.encode("ascii"))
        if c:
            print("  %-22s ASCII  出现 %d 次" % (nm, c))
    return 0


def rename(to: str, index: int = 0) -> int:
    if len(to) != len(OLD):
        print("❌ 必须是等长替换：'%s'(%d) vs '%s'(%d)" % (OLD, len(OLD), to, len(to)))
        return 2
    data = DLL.read_bytes()
    offs = occurrences(data, OLD)
    if not offs:
        print("❌ dll 里没找到 %r（可能已经改过）" % OLD)
        return 2
    if index >= len(offs):
        print("❌ index %d 越界（共 %d 处）" % (index, len(offs)))
        return 2
    off = offs[index]

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bak = BACKUP_DIR / (DLL.name + ".orig")
    if not bak.exists():
        shutil.copy2(DLL, bak)
        print("已备份原 dll ->", bak)

    patched = bytearray(data)
    patched[off:off + len(OLD.encode("utf-16-le"))] = to.encode("utf-16-le")
    patched = bytes(patched)

    tmp = DLL.with_suffix(".dll.new")
    tmp.write_bytes(patched)

    # dll 正被进程映射时不能直接覆写；用「改名换入」（loader 是 FILE_SHARE_DELETE 的）
    old_path = DLL.with_suffix(".dll.old")
    try:
        if old_path.exists():
            old_path.unlink()
    except OSError:
        pass
    try:
        os.replace(str(DLL), str(old_path))
    except OSError as e:
        print("❌ 改名原 dll 失败：%s（文件被占用）" % e)
        print("   → 关掉加载了它的进程（QQ / 推流 / 回路）再试")
        return 3
    try:
        os.replace(str(tmp), str(DLL))
    except OSError as e:
        print("❌ 换入新 dll 失败：%s → 回滚" % e)
        os.replace(str(old_path), str(DLL))
        return 3
    print("✅ 设备名已改：%r → %r（偏移 %s）" % (OLD, to, hex(off)))
    print("   原文件保留在:", old_path)
    return 0


def restore() -> int:
    bak = BACKUP_DIR / (DLL.name + ".orig")
    if not bak.exists():
        print("❌ 没有备份:", bak)
        return 2
    old_path = DLL.with_suffix(".dll.old")
    try:
        if old_path.exists():
            os.replace(str(old_path), str(DLL))
        else:
            shutil.copy2(bak, DLL)
        print("✅ 已回滚到原 dll（名字仍是 %r）" % OLD)
    except OSError as e:
        print("❌ 回滚失败：%s" % e)
        return 3
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", default=NEW)
    ap.add_argument("--index", type=int, default=0, help="改第几处出现（0=友好名）")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    if a.restore:
        return restore()
    if a.show:
        return show()
    return rename(a.to, a.index)


if __name__ == "__main__":
    sys.exit(main())
