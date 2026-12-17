# -*- coding: utf-8 -*-
"""查本机输入/输出设备的真实格式，以及 Windows 端设备音频增强(Fx)开关状态。

只读，不开流、不占麦克风。
"""
import json
import os
import sys
import winreg

import sounddevice as sd

print("=== hostapi ===")
for i, h in enumerate(sd.query_hostapis()):
    print(i, h["name"], "| default in:", h["default_input_device"], "out:", h["default_output_device"])

print()
print("=== 输入设备 (index, name, default_sr, max_ch, hostapi) ===")
for i, d in enumerate(sd.query_devices()):
    if d["max_input_channels"] > 0:
        try:
            api = sd.query_hostapis()[d["hostapi"]]["name"]
        except Exception:
            api = "?"
        print("%3d | %-45s | sr=%6d | ch=%d | %s" % (
            i, d["name"][:45], int(d["default_samplerate"]), d["max_input_channels"], api))

print()
print("=== 输出设备 ===")
for i, d in enumerate(sd.query_devices()):
    if d["max_output_channels"] > 0:
        try:
            api = sd.query_hostapis()[d["hostapi"]]["name"]
        except Exception:
            api = "?"
        print("%3d | %-45s | sr=%6d | ch=%d | %s" % (
            i, d["name"][:45], int(d["default_samplerate"]), d["max_output_channels"], api))

print()
print("=== 系统默认输入设备 ===")
try:
    di = sd.query_devices(kind="input")
    idx = sd.default.device[0]
    d = sd.query_devices(idx)
    print("portaudio default idx:", idx, "|", d["name"], "| sr:", d["default_samplerate"])
except Exception as e:
    print("err:", e)

print()
print("=== Windows 设备 FxProperties（音频增强/降噪/回声消除）===")
# 渲染端点：RtkEndpoint 下的属性
paths = [
    (r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render", "Render"),
    (r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Capture", "Capture"),
]
fx_found = 0
for root, kind in paths:
    try:
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root)
    except OSError as e:
        print("open fail", root, e)
        continue
    i = 0
    while True:
        try:
            sub = winreg.EnumKey(k, i)
        except OSError:
            break
        i += 1
        try:
            sk = winreg.OpenKey(k, sub)
            props = winreg.QueryValueEx(sk, "Properties")[0]
        except OSError:
            continue
        name = ""
        for p, v in props:
            if p[0] == 2 and p[1] == "FriendlyName":
                try:
                    name = v.decode("utf-16-le").rstrip("\x00")
                except Exception:
                    name = str(v)
        if not name:
            continue
        # 找 FxProperties 子键
        fx = {}
        try:
            fk = winreg.OpenKey(sk, "FxProperties")
            j = 0
            while True:
                try:
                    fsub = winreg.EnumKey(fk, j)
                except OSError:
                    break
                j += 1
                try:
                    fsk = winreg.OpenKey(fk, fsub)
                    for vi in range(fsk.QueryInfoKey()[1]):
                        vn, vv, _ = winreg.EnumValue(fsk, vi)
                        fx[fsub + ":" + vn] = vv
                except OSError:
                    pass
        except OSError:
            pass
        if kind == "Capture":
            print("[%s] %s" % (kind, name))
            if fx:
                fx_found += 1
                for kk, vv in fx.items():
                    print("      ", kk, "=", vv)
            else:
                print("       (无 FxProperties 子键)")
print("有 Fx 的采集端点数:", fx_found)

print()
print("=== Voicemeeter 配置文件里的采样率 ===")
for p in [r"C:\Program Files (x86)\VB\Voicemeeter\voicemeeter.ini",
          r"C:\Program Files\VB\Voicemeeter\voicemeeter.ini",
          os.path.expandvars(r"%APPDATA%\VB\Voicemeeter\voicemeeter.ini")]:
    if os.path.exists(p):
        print("---", p)
        try:
            txt = open(p, "r", encoding="utf-8", errors="replace").read()
            for line in txt.splitlines():
                low = line.lower()
                if any(k in low for k in ("sr", "rate", "buffersize", "input", "preferred")):
                    print("   ", line[:160])
        except Exception as e:
            print("   read err", e)
    else:
        print("(no)", p)
