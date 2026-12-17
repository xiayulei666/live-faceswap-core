# -*- coding: utf-8 -*-
"""QQ 视频通话前的自检：把我们这边的链路逐项验一遍，定位是"我们没就绪"还是"QQ 没选对设备"。

背景（2026-12-14 paul 实测：声音和视频都传不到 QQ，对方看不到）
--------------------------------------------------------------
两个设备在系统里都是好的、也能被第二个程序同时打开：
    视频 = "OBS Virtual Camera"（虚拟摄像头，我们的推流器往里写）
    音频 = "Voicemeeter Out B1"（变声链路的出口）
真正的原因是**设备没被 QQ 选中**：
    · QQ 默认用**系统的默认摄像头**，而那个真实摄像头正被换脸管线**独占**着
      （实测：管线在跑时，第二个程序打开真实摄像头报 "device already in use"）
      → QQ 打不开 → 对方什么都看不到
    · QQ 的麦克风默认也是真实设备 → 送出去的是原声，不是变声

所以要在 **QQ 里手动选**：
    QQ 主菜单 → 设置 → 基本设置 → 音视频通话 → 摄像头 → 选 "OBS Virtual Camera"
    同一页的麦克风 → 选 "Voicemeeter Out B1"
（两个已知坑：① 切换设备要在**退出通话后**做，通话中直接切容易崩；
  ② QQ 会缓存旧设置，**切完要完全退出 QQ 再重开**。）

本脚本做的事：用"第二个消费者"的方式去开这两个设备，等于替 QQ 试开一次。
    · 能打开 → 我们这边就绪，问题在 QQ 的设备选择
    · 打不开 → 我们这边有问题（看它报什么错）

用法：
    python qq_call_check.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

FFMPEG = r"C:\AI\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"
WEBUI = "http://127.0.0.1:13008"
VCAM = "OBS Virtual Camera"
B1 = "Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)"
REAL_CAM = "Web Camera"


def state():
    try:
        with urllib.request.urlopen(WEBUI + "/api/state", timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)}


def probe(device: str, kind: str, seconds: float = 2.0):
    """像 QQ 那样去开这个设备。返回 (能否打开, 说明)。"""
    if kind == "video":
        cmd = [FFMPEG, "-hide_banner", "-f", "dshow", "-i", f"video={device}",
               "-frames:v", "1", "-f", "null", "-"]
    else:
        cmd = [FFMPEG, "-hide_banner", "-f", "dshow", "-i", f"audio={device}",
               "-t", str(seconds), "-af", "volumedetect", "-f", "null", "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=40)
    except Exception as e:  # noqa: BLE001
        return False, f"调用 ffmpeg 失败：{e}"
    out = (p.stdout or "") + (p.stderr or "")
    opened = ("Stream #0:0" in out) and ("Error opening input file" not in out)
    note = ""
    for line in out.splitlines():
        if "mean_volume" in line or "max_volume" in line:
            note += line.split("]")[-1].strip() + "  "
        if "already in use" in line:
            note += "设备被别的程序占用  "
        if "Could not run graph" in line:
            note += "打不开（可能被别人占着）  "
    if not opened and not note:
        note = "打不开"
    return opened, note.strip()


def main() -> int:
    print("=" * 72)
    print("QQ 视频通话自检")
    print("=" * 72)

    st = state()
    if st.get("_error"):
        print(f"[!] 读不到 WebUI 状态：{st['_error']}")
    else:
        p = st.get("pipeline") or {}
        v = st.get("vcam") or {}
        vo = st.get("voice") or {}
        print("\n【1】我们这边的进程")
        print(f"    换脸管线      : {'在跑' if p.get('running') else '没在跑'}")
        print(f"    虚拟摄像头    : {'在跑' if v.get('running') else '没在跑'}"
              f"（{v.get('device', '')}，已推 {((v.get('stats') or {}).get('frames_sent')) or 0} 帧）")
        print(f"    变声链路      : {'在跑' if vo.get('running') else '没在跑'}"
              f"（{vo.get('voice', '')} → {vo.get('chat_device', '')}）")
        if vo.get("running"):
            print(f"    链路延迟      : {vo.get('delay_ms')} ms"
                  f"（峰值 {vo.get('delay_max_ms')} ms）  丢块 {vo.get('drops_in')}/"
                  f"{vo.get('drops_out')}")

    print("\n【2】设备能不能被第二个程序打开（等于替 QQ 试开一次）")
    ok_v, note_v = probe(VCAM, "video")
    print(f"    虚拟摄像头 {VCAM:<22}: {'✅ 能打开' if ok_v else '❌ 打不开'}  {note_v}")
    ok_a, note_a = probe(B1, "audio")
    print(f"    变声出口   {B1[:22]:<22}: {'✅ 能打开' if ok_a else '❌ 打不开'}  {note_a}")
    ok_c, note_c = probe(REAL_CAM, "video")
    print(f"    真实摄像头 {REAL_CAM:<22}: "
          f"{'⚠️  被换脸管线占着（正常）' if not ok_c else '✅ 能打开'}  {note_c}")

    print("\n【3】结论 / 下一步")
    if ok_v and ok_a:
        print("    ✅ 我们这边就绪：虚拟摄像头和 B1 都能被外部程序打开。")
        print("    → 剩下的就是 **QQ 里没选对设备**。请照下面做：")
        print()
        print("      a) 先**退出正在进行的通话**（通话中直接切设备容易崩）")
        print("      b) QQ 主菜单 → 设置 → 基本设置 → 音视频通话")
        print("      c) 摄像头 → 选「OBS Virtual Camera」")
        print("         麦克风 → 选「Voicemeeter Out B1」")
        print("      d) **完全退出 QQ 再重开**（QQ 会缓存旧设备设置）")
        print("      e) 重新发起通话")
        print()
        print("      为什么必须手动选：QQ 默认用**系统的默认摄像头**，")
        print("      而那个真实摄像头正被换脸管线独占着（上面的实测）→ QQ 打不开 → 对方看不到。")
    else:
        print("    ❌ 我们这边有问题，先把上面打不开的设备解决：")
        if not ok_v:
            print("       · 虚拟摄像头打不开 → 看 WebUI 卡③「虚拟摄像头」是否在跑、"
                  "推流器有没有报错")
        if not ok_a:
            print("       · B1 打不开 → 看 Voicemeeter 在不在跑、变声链路是否还活着")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
