"""用 Windows CoreAudio 查**默认播放 / 默认录音设备**（含设备 ID）。

为什么必须查这个：Voicemeeter 的 A1 是「物理输出」。
如果 Windows 的默认播放设备 = 耳机本身（不经过 Voicemeeter），
那 Voicemeeter 母线上没信号也不影响耳朵；如果 = Voicemeeter Out A1，
那 A1 上的一切都会进耳朵，**回授的环路也就成立**。

实现：ctypes 调 IMMDeviceEnumerator::GetDefaultAudioEndpoint 拿设备 ID，
再用注册表 MMDevices\{guid}\Properties 读 FriendlyName。

用法：
    python scripts\\diag_default_endpoint.py
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import winreg

CLSID_MMDeviceEnumerator = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
IID_IMMDeviceEnumerator = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"

eRender, eCapture = 0, 1
eConsole, eMultimedia, eCommunications = 0, 1, 2
ROLE = {eConsole: "控制台(默认)", eMultimedia: "多媒体", eCommunications: "通信"}


def _clsid(s: str) -> ctypes.c_void_p:
    """用 CLSIDFromString 取 GUID（比手拼 little-endian 可靠）。"""
    import uuid
    ole = ctypes.windll.ole32
    ole.CLSIDFromString.argtypes = [wt.LPCWSTR, ctypes.POINTER(ctypes.c_byte * 16)]
    ole.CLSIDFromString.restype = ctypes.c_long
    buf = (ctypes.c_byte * 16)()
    if ole.CLSIDFromString(s, ctypes.byref(buf)) != 0:
        raise OSError(f"CLSID 解析失败：{s}")
    return ctypes.cast(ctypes.byref(buf), ctypes.c_void_p)


def default_endpoint(flow: int, role: int) -> str:
    """返回默认端点的设备 ID 字符串（失败时返回 ''）。"""
    ole = ctypes.windll.ole32
    ole.CoCreateInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_uint32, ctypes.c_void_p,
                                     ctypes.POINTER(ctypes.c_void_p)]
    ole.CoCreateInstance.restype = ctypes.c_long
    obj = ctypes.c_void_p()
    hr = ole.CoCreateInstance(_clsid(CLSID_MMDeviceEnumerator),
                              None, 1, _clsid(IID_IMMDeviceEnumerator),
                              ctypes.byref(obj))
    if hr != 0 or not obj:
        return ""
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p)).contents
    get_default = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p))(vtbl[4])
    dev = ctypes.c_void_p()
    if get_default(obj, flow, role, ctypes.byref(dev)) != 0 or not dev:
        return ""
    dvtbl = ctypes.cast(dev, ctypes.POINTER(ctypes.c_void_p)).contents
    get_id = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p,
                                 ctypes.POINTER(wt.LPWSTR))(dvtbl[4])
    ptr = wt.LPWSTR()
    if get_id(dev, ctypes.byref(ptr)) != 0:
        return ""
    return ptr.value or ""


def friendly_name(endpoint_id: str) -> str:
    """设备 ID 形如 {0.0.0.00000000}.{a1b2...} → 去注册表读 FriendlyName。"""
    if not endpoint_id or "}." not in endpoint_id:
        return ""
    guid = endpoint_id.split("}.")[-1].strip("{}")
    base = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio"
    kind = "Render" if endpoint_id.startswith("{0.0.0") else "Capture"
    path = rf"{base}\{kind}\{{{guid}}}\Properties"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
            val, _ = winreg.QueryValueEx(k, "{a45c255a-adb1-4a8a-80e9-5d8b9f8b0b1b}")
            return str(val)
    except OSError:
        return ""


def main() -> int:
    print("=== Windows 默认音频端点 ===")
    for flow, fname in ((eRender, "播放"), (eCapture, "录音")):
        for role, rname in ROLE.items():
            eid = default_endpoint(flow, role)
            nm = friendly_name(eid) or "(读不到名字)"
            print(f"  {fname}·{rname:<12} = {nm}")
            if eid:
                print(f"      id = {eid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
