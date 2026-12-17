#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""列出本机所有音频设备（stdout 输出 JSON）。

**为什么单独一个脚本**：live-faceswap 的 `.venv` 里**没有 sounddevice**
（那是变声项目 `.venv-rvc` 才有的依赖）。要查设备就得用带 sounddevice 的解释器跑，
所以把它做成一个「跑一下就吐 JSON」的小工具，由 webui 用子进程调它。

用法（必须用带 sounddevice 的解释器）：
    C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\voice_devices.py

输出：
    {"inputs":  [{index,name,hostapi,rate,max_in,max_out}, ...],
     "outputs": [...]}
"""
from __future__ import annotations

import json
import sys

# ── 设备分类规则（2026-12-14）────────────────────────────────────────────────
# 跟变声项目 `ai-avatar-live\scripts\audio_devices.py` 里的同一套规则对齐：
#   · 「麦克风 (Web Camera)」 = 摄像头自带麦克风 = 本人说话的设备
#   · 「麦克风 (Virtual Desktop Audio)」 = Meta VR 的虚拟麦克风（**不是**本人说话）
#   · 「麦克风 (PicoStreamingMicrophone)」 = PICO 的麦克风
# 变声链路（seedvc_live.py --input auto）用的就是 AUTO_PICK_ORDER 这套，
# 网页这边必须用同一套，否则「变声吃的是摄像头麦克风，监听吃的是 VR 麦克风」→
# 两边对不上，听起来就莫名其妙。
VIRTUAL_HINTS = (
    "voicemeeter",
    "cable",
    "virtual desktop audio",
    "voicemeeter input",
    "sound mapper",
    "声音映射器",
    "microsoft",          # ⚠ "Microsoft 声音映射器 - Input" 里含 "mic"，会被子串误伤
    "线性输入",
    "line in",
    "主声音捕获",
    "pico",
    "streaming speaker",
    "阵列",
)
AUTO_PICK_ORDER = (
    "麦克风 (Web Camera)",
    "麦克风 (Webcam C170)",
    "麦克风 (Virtual Desktop Audio)",
    "麦克风 (PicoStreamingMicrophone)",
)


def _is_virtual_mic(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in VIRTUAL_HINTS)


def _is_preferred_mic(name: str) -> bool:
    """是不是「本人说话用的那个麦克风」。

    只有首选名单里的**第一个**（本机 =「麦克风 (Web Camera)」摄像头自带麦克风）
    才算真麦克风；其它名字五花八门（声卡线路输入、WDM-KS 通用名、VR 麦克风…），
    一律当「其它设备」，由人手动选。
    """
    for want in AUTO_PICK_ORDER:
        if want in name:
            return want == AUTO_PICK_ORDER[0]
    return False


def main() -> int:
    try:
        import sounddevice as sd
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"sounddevice 不可用：{exc}"}, ensure_ascii=False))
        return 2
    try:
        apis = sd.query_hostapis()
        names = {i: h["name"] for i, h in enumerate(apis)}
        devs = sd.query_devices()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"查设备失败：{exc}"}, ensure_ascii=False))
        return 3

    # **系统当前默认的录音设备**（2026-12-14 加）。
    # paul 有好几个麦克风、经常在 Windows 里切换 → 拾音必须「跟随系统」，
    # 不能把某一个设备名写死在代码里。这里取 portaudio 的默认输入设备，
    # 记下它的**名字**（同一个物理设备在 MME/DirectSound/WASAPI 下 index 不同，
    # 所以按名字标记，才能在 MME 下也认出来）。
    default_name = ""
    try:
        di = sd.default.device[0]
        if di is not None:
            default_name = str(sd.query_devices(di)["name"])
    except Exception:  # noqa: BLE001
        default_name = ""

    inputs, outputs = [], []
    for i, d in enumerate(devs):
        item = {
            "index": int(i),
            "name": d["name"],
            "hostapi": names.get(d.get("hostapi"), ""),
            "rate": int(d["default_samplerate"]),
            "max_in": int(d["max_input_channels"]),
            "max_out": int(d["max_output_channels"]),
            # 是不是「虚拟/混合」设备（2026-12-14 加）：
            #   本机默认录音设备被 Meta 的 Virtual Desktop 驱动抢成了
            #   「麦克风 (Virtual Desktop Audio)」= VR 头显麦克风，不是本人的摄像头麦克风。
            #   按名字顺序取第一个「麦克风」就会挑中它 → 监听/变声听到的是 VR 的声音，
            #   表现为「声音很奇怪、听不清原意」。这里按名字把设备分类，
            #   让上层能挑**真麦克风**。
            "virtual": _is_virtual_mic(d["name"]),
            "preferred": _is_preferred_mic(d["name"]),
            # 是不是 **系统当前默认**的录音设备（按名字判定，跨 hostapi 通用）
            "default": bool(default_name) and d["name"] == default_name,
        }
        if item["max_in"] > 0:
            inputs.append(item)
        if item["max_out"] > 0:
            outputs.append(item)
    # stdout 固定 UTF-8：控制台默认 GBK，中文设备名会编码失败
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps({"inputs": inputs, "outputs": outputs,
                      "default_input": default_name}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
