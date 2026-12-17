# -*- coding: utf-8 -*-
"""OBS 接管虚拟摄像头：一条命令完成切换 / 回滚。

背景（2026-12-16 实测）：
  * pyvirtualcam 的 obs 后端，底层用的就是注册表里 OBS 自带的
    obs-virtualcam-module64.dll —— 我们和 OBS 本体在驱动**同一个**虚拟摄像头。
  * 设备侧已彻底确认健康：DirectShow（腾讯走的路）抓到的就是换脸画面。
  * 论坛里 QQ 能正常用虚拟摄像头的案例，前提都是 **OBS 本体在跑并开启虚拟摄像头**。
  所以让 OBS 本体来产帧：OBS 场景 facecam <- browser_source(http://127.0.0.1:13005/obs)
     -> OBS 虚拟摄像头输出 -> "OBS Virtual Camera" 设备。

用法：
  python obs_vcam_switch.py on       # 切到 OBS 驱动
  python obs_vcam_switch.py off      # 关 OBS 虚拟摄像头 + 恢复 pyvirtualcam 推流
  python obs_vcam_switch.py status   # 看现状 + 设备抓帧判定

注意：on/off 会停/起 WebUI 的虚拟摄像头推流（可一条命令还原）。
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
STREAM_URL = "http://127.0.0.1:13005/stream"
PAGE_URL = "http://127.0.0.1:13005/obs"
# ⚠ 设备分辨率必须和客户端（QQ/微信）要的那一档一致。
#   虚拟摄像头**只声明一个分辨率**（min=max），客户端要别的档位 → 直接打不开
#   （实测：设备 640x480 时请求 1280x720 → I/O error，0 帧）。
#   2026-12-16 改：默认值不再写死 640×480，改成**跟随当前管线分辨率**
#   （outputs/live_stats.json 的 width/height）。原因：WebUI 里把采集分辨率
#   调回 1280×720，但 on() 每次都把画布打回 640×480 → 两层对不上、画面被放大变糊。
#   要强制某一档仍可用环境变量 VCAM_W / VCAM_H 覆盖。
def _pipe_res():
    """当前管线分辨率（读不到 live_stats 就当 1280×720）。"""
    try:
        with open(os.path.join(ROOT, "outputs", "live_stats.json"), encoding="utf-8") as f:
            d = json.load(f)
        w, h = int(d.get("width") or 0), int(d.get("height") or 0)
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return 1280, 720


_DEF_W, _DEF_H = _pipe_res()
RES_W = int(os.environ.get("VCAM_W", str(_DEF_W)))
RES_H = int(os.environ.get("VCAM_H", str(_DEF_H)))


def bridge(*args):
    p = subprocess.run([PY, BRIDGE] + list(args), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=180)
    return (p.stdout or "") + (p.stderr or "")


def webui_post(path, body=None):
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:13008/api/" + path,
                                 data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:
        return "ERR %s" % e


def capture_check(tag, seconds=3):
    """从 DirectShow 抓帧（腾讯同一条路径），判断是不是画面。"""
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, tag + "_*.png")):
        try:
            os.remove(f)
        except OSError:
            pass
    pattern = os.path.join(OUT, tag + "_%03d.png")
    cmd = [FF, "-hide_banner", "-loglevel", "error",
           "-f", "dshow", "-i", "video=" + DEVICE,
           "-t", str(seconds), "-fps_mode", "passthrough", pattern]
    try:
        subprocess.run(cmd, capture_output=True, timeout=45)
    except subprocess.TimeoutExpired:
        pass
    files = sorted(glob.glob(os.path.join(OUT, tag + "_*.png")))
    if not files:
        return {"ok": False, "verdict": "抓不到帧（设备打不开）", "n": 0}
    import numpy as np
    from PIL import Image
    out = []
    for p in files:
        im = Image.open(p).convert("RGB")
        a = np.asarray(im).astype("float32")
        out.append({"mean": round(float(a.mean()), 1),
                    "std": round(float(a.std()), 1),
                    "black%": round(float((a.max(axis=2) < 8).mean()) * 100, 2),
                    "res": list(im.size)})
    last = out[-1]
    ok = last["std"] > 3.0 and last["black%"] < 90
    return {"ok": ok, "verdict": "有画面" if ok else "黑帧/静止",
            "n": len(files), "last": last, "sample": files[-1]}


def on():
    print("[1] 停掉 pyvirtualcam 推流（否则两个生产者抢同一个设备）")
    print("   ", webui_post("vcam/stop")[:120])
    print("   ", webui_post("vcam/preview/stop")[:120])

    print("[2] OBS 起（不在跑就先拉起来）")
    out = bridge("start")
    print("   ", out.strip().replace("\n", " | ")[:200])

    print("[3] 设分辨率 → 挂源 → 切场景（顺序重要：先定画布，再按画布摆场景项）")
    # 先关虚拟摄像头：OBS 在输出激活时不允许改视频设置
    print("   ", bridge("vcam", "off").strip().replace("\n", " | ")[:160])
    print("   ", bridge("setres", str(RES_W), str(RES_H)).strip().replace("\n", " | ")[:200])
    print("   ", bridge("attach", STREAM_URL).strip().replace("\n", " | ")[:400])

    print("[4] 开 OBS 虚拟摄像头")
    print("   ", bridge("vcam", "on").strip().replace("\n", " | ")[:200])

    print("[5] 等 4 秒让 OBS 出帧")
    time.sleep(4)

    print("[6] 验证：DirectShow 抓帧（= 腾讯走的路径）")
    r = capture_check("obs")
    print("   ", r)
    print()
    if r.get("ok"):
        print("设备侧已出画面。现在：把 QQ 摄像头选到「OBS Virtual Camera」，")
        print("再发起一次视频通话，看**对方**画面是不是换脸人像。")
    else:
        print("设备侧仍无画面，QQ 一定看不到。别急着测 QQ，先看上面的数据。")
    return 0 if r.get("ok") else 1


def off():
    print("[1] 关 OBS 虚拟摄像头")
    print("   ", bridge("vcam", "off").strip().replace("\n", " | ")[:200])
    print("[2] 恢复 pyvirtualcam 推流（%d×%d，跟随当前管线档位）" % (RES_W, RES_H))
    print("   ", webui_post("vcam/start", {"device": DEVICE, "width": RES_W,
                                           "height": RES_H, "fps": 30})[:300])
    time.sleep(2)
    print("[3] 验证")
    print("   ", capture_check("back"))
    return 0


def status():
    out = bridge("status")
    # 只打印关键行，省得刷屏
    for line in out.splitlines():
        if any(k in line for k in ("当前程序场景", "场景:", "虚拟摄像头状态",
                                   "输入源:", "   -", "输出:", "active:")):
            print("  ", line.strip())
    print("=== 设备抓帧（DirectShow = 腾讯路径）===")
    print("   ", capture_check("st"))
    return 0


if __name__ == "__main__":
    act = sys.argv[1].lower() if len(sys.argv) > 1 else "status"
    {"on": on, "off": off, "status": status}[act]()
