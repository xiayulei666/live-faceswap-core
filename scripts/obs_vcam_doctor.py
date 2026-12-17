# -*- coding: utf-8 -*-
"""一键体检：现在虚拟摄像头到底是什么状态、对方能不能看到画面。

回答三个问题（全部用客观指标判定，不猜）：
  1. 现在是谁在驱动虚拟摄像头？（OBS 本体 / pyvirtualcam / 都没）
  2. 设备对外声明的分辨率是多少？客户端要别的档位能不能打开？
  3. 从 DirectShow（腾讯 QQ 走的路）抓帧，里面是画面还是黑帧？

用法：
  python obs_vcam_doctor.py
"""
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = r"C:\AI\live-faceswap"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
FF = r"C:\AI\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"
BRIDGE = os.path.join(ROOT, "scripts", "obs_bridge.py")
DEVICE = "OBS Virtual Camera"
OUT = os.path.join(ROOT, "outputs", "obs_vcam")


def webui_state():
    try:
        with urllib.request.urlopen("http://127.0.0.1:13008/api/state", timeout=10) as r:
            return json.load(r)
    except Exception as e:
        return {"error": str(e)}


def bridge(*args):
    p = subprocess.run([PY, BRIDGE] + list(args), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    return (p.stdout or "") + (p.stderr or "")


def declared_formats():
    p = subprocess.run([FF, "-hide_banner", "-list_options", "true", "-f", "dshow",
                        "-i", "video=" + DEVICE], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=40)
    out = []
    for l in (p.stdout + p.stderr).splitlines():
        if "pixel_format" in l:
            out.append(l.strip())
    return out


def grab(tag, size=None, seconds=2.5):
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, tag + "_*.png")):
        try:
            os.remove(f)
        except OSError:
            pass
    cmd = [FF, "-hide_banner", "-loglevel", "error"]
    if size:
        cmd += ["-video_size", size]
    cmd += ["-f", "dshow", "-i", "video=" + DEVICE, "-t", str(seconds),
            "-fps_mode", "passthrough", os.path.join(OUT, tag + "_%03d.png")]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=45)
        err = (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        err = "timeout"
    files = sorted(glob.glob(os.path.join(OUT, tag + "_*.png")))
    if not files:
        return {"ok": False, "note": "打不开/0 帧", "err": err.splitlines()[-1][:120] if err else ""}
    import numpy as np
    from PIL import Image
    im = Image.open(files[-1]).convert("RGB")
    a = np.asarray(im).astype("float32")
    black = float((a.max(axis=2) < 8).mean()) * 100
    return {"ok": float(a.std()) > 3.0 and black < 90,
            "res": list(im.size), "mean": round(float(a.mean()), 1),
            "std": round(float(a.std()), 1), "black%": round(black, 2),
            "file": files[-1]}


def main():
    print("=" * 72)
    print("虚拟摄像头体检")
    print("=" * 72)

    print()
    print("[1] 谁在驱动设备")
    st = webui_state()
    if "error" in st:
        print("    WebUI 没在跑:", st["error"])
    else:
        v = st.get("vcam", {})
        print("    pyvirtualcam 推流: running=%s" % v.get("running"))
    obs_out = bridge("status")
    obs_on = False
    obs_known = False
    for line in obs_out.splitlines():
        if "虚拟摄像头状态" in line:
            obs_known = True
            obs_on = '"outputActive": true' in line
            print("    OBS 虚拟摄像头: %s" % ("在跑" if obs_on else "没跑"))
    if not obs_known:
        print("    OBS 虚拟摄像头: 查不到（OBS 可能没跑）")
    pyv_on = bool(st.get("vcam", {}).get("running")) if "error" not in st else False
    if obs_on and pyv_on:
        print("    ⚠ 两个生产者同时在驱动同一个设备 → 设备会反复被 close/open")
        print("      → 客户端正好撞上「开着但没帧」的窗口 → 对方黑屏")
        print("      修复：python scripts\\obs_vcam_switch.py on   （或 off 切回 pyvirtualcam）")
    elif obs_on:
        print("    → 单生产者（OBS 本体），状态正常")
    elif pyv_on:
        print("    → 单生产者（pyvirtualcam），状态正常")
    else:
        print("    ⚠ 没有任何生产者在推流 → 设备开着也没画面")
        print("      修复：python scripts\\obs_vcam_switch.py on")

    print()
    print("[2] 设备对外声明的分辨率（客户端要别的档位会直接打不开）")
    fmts = declared_formats()
    for l in fmts:
        print("   ", l)
    if not fmts:
        print("    设备打不开")

    print()
    print("[3] DirectShow 抓帧（= 腾讯 QQ 走的路）")
    r = grab("doc_default")
    print("    默认:", r)
    for size in ("1280x720", "640x480", "480x480"):
        g = grab("doc_" + size, size=size)
        print("    请求 %-9s -> %s" % (size, g))

    print()
    print("=" * 72)
    print("解读：")
    print("  · 「打不开/0 帧」+ 其它分辨率能开 = 客户端要的分辨率和设备声明的不一致")
    print("    → 设备只声明一档（min=max）。微信 PC 只支持 480P，所以默认 640×480；")
    print("      QQ 实际要哪一档还没查清 → 通话中跑本脚本，看它报的哪一档能开")
    print("  · 抓帧 mean=0 std=0 = 设备开着但没画面 → 查生产者是否在推流")
    print("  · 都正常 = 设备侧没问题，剩下只能靠 QQ/微信 实测对方视角")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
