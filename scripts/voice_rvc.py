# -*- coding: utf-8 -*-
"""RVC 变声服务（14101）的客户端 —— live-faceswap 的变声后端。

为什么换掉原来的链（2026-12-15）：
  原来的两条变声链（`C:\\AI\\ai-avatar-live` 的 Seed-VC 模型链 + 本项目的
  「直接处理」DSP 链）实测都不好用：DSP 链调了两天还是不对（音高不实、
  母线一断就哑），Seed-VC 链的音色是自己录的参考音频，效果一般。
  另一个会话做出来的 `C:\\AI\\voice-changer`（**本地 RVC v2**，FastAPI，
  端口 14101）实测数据都齐：
    · 每块处理 60~85 ms（GPU），输出欠载 0、丢弃个位数
    · 端到端延迟 ≈ 222 ms（麦克风 → Voicemeeter Out B1）
    · 自检脚本确认「Voicemeeter Input → Voicemeeter Out B1」通路正常
  所以变声这一块**整个换成它**，本模块只负责跟它说话 + 看着它的命。

它是怎么跑的（`core/realtime.py`）：
  麦克风 → 重采样到 16k → RVC 引擎（f0 提取 + 音色转换）→ 重采样到输出端
  → **块级阻塞写**进输出设备（Voicemeeter Input，MME，8 声道）。
  为什么是块级阻塞写：引擎每 200 ms 出一块，声卡每 23 ms 要一次数据；
  按帧回调取必然取空 → 填零 → 声音被切成碎片（实测 16.4% 纯零、ASR 全败）。

接口文档在 `C:\\AI\\voice-changer\\docs\\API.md`（11 组接口逐条说明）。
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request

# ---- 服务的位置与端口 ------------------------------------------------------
SERVICE_DIR = r"C:\AI\voice-changer"
SERVICE_APP = os.path.join(SERVICE_DIR, "server", "app.py")
PORT = 14101
BASE = f"http://127.0.0.1:{PORT}"

# 服务用的是**系统 Python**（它自己那份 .venv 里没有 torch，装在系统 Python 上）。
# 这里不写死路径：优先用 PATH 上的 python，找不到就用系统 Python 3.12。
def service_python() -> str:
    import shutil
    exe = shutil.which("python") or shutil.which("python3")
    if exe:
        return exe
    import sys
    return sys.executable


# ---- HTTP 小工具 -----------------------------------------------------------
def _request(method: str, path: str, payload: dict | None = None,
             timeout: float = 30.0) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str, timeout: float = 30.0) -> dict:
    return _request("GET", path, None, timeout)


def post(path: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    return _request("POST", path, payload or {}, timeout)


# ---- 服务进程管理 ----------------------------------------------------------
def service_alive(timeout: float = 2.0) -> bool:
    """服务在不在（探活）。"""
    try:
        return bool(get("/api/health", timeout).get("ok"))
    except Exception:  # noqa: BLE001
        return False


def start_service(log_path: str | None = None, wait: float = 60.0) -> tuple[bool, str]:
    """把变声服务拉起来（已在跑就直接返回）。

    返回 (ok, message)。日志落盘到 live-faceswap\\logs\\voice_service.log，
    这样服务自己 print 的东西（模型加载、实时会话失败原因）能查。
    """
    if service_alive():
        return True, "变声服务已经在跑了"
    if not os.path.exists(SERVICE_APP):
        return False, f"找不到变声服务：{SERVICE_APP}"
    exe = service_python()
    log = log_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "logs", "voice_service.log")
    try:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        fh = open(log, "ab", buffering=0)
        fh.write(f"\n===== 变声服务启动 {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
                 .encode("utf-8"))
        subprocess.Popen([exe, SERVICE_APP, "--port", str(PORT)], cwd=SERVICE_DIR,
                         stdout=fh, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:  # noqa: BLE001
        return False, f"变声服务起不来：{e}"
    end = time.time() + wait
    while time.time() < end:
        if service_alive():
            return True, "变声服务已启动"
        time.sleep(0.5)
    return False, f"变声服务 {wait:.0f} 秒内没起来（看 logs\\voice_service.log）"


# ---- 业务接口 --------------------------------------------------------------
def health() -> dict:
    return get("/api/health", timeout=5)


def models(timeout: float = 30.0) -> list[dict]:
    """可用音色（RVC v2 模型）。"""
    try:
        return get("/api/models", timeout)
    except Exception:  # noqa: BLE001
        return []


def devices(timeout: float = 20.0) -> dict:
    """设备清单（输入/输出）。"""
    try:
        return get("/api/devices", timeout)
    except Exception:  # noqa: BLE001
        return {"devices": [], "default_input": -1, "default_output": -1}


def status(timeout: float = 10.0) -> dict:
    """实时会话状态。"""
    try:
        return get("/api/realtime/status", timeout)
    except Exception:  # noqa: BLE001
        return {}


def start_realtime(cfg: dict, timeout: float = 150.0) -> dict:
    """开实时变声（同步，最多等 90 秒：大索引加载慢）。"""
    return post("/api/realtime/start", cfg, timeout)


def stop_realtime(timeout: float = 30.0) -> dict:
    return post("/api/realtime/stop", {}, timeout)


def set_voice(model: str | None = None, pitch: int | None = None,
              index_rate: float | None = None, noise_gate_dbfs: float | None = None,
              timeout: float = 90.0) -> dict:
    """热切换音色 / 变调 / 噪声门限（不重启服务，下次处理块自然切过去）。

    ⚠ 只改门限时**不要传 model**：服务收到 model 会重新加载引擎（~7 秒），
    而门限本身是纯热切换。
    """
    payload: dict = {}
    if model:
        payload["model"] = model
    if pitch is not None:
        payload["pitch"] = int(pitch)
    if index_rate is not None:
        payload["index_rate"] = float(index_rate)
    if noise_gate_dbfs is not None:
        payload["noise_gate_dbfs"] = float(noise_gate_dbfs)
    return post("/api/voice", payload, timeout)


# ---- 给页面用的整理 --------------------------------------------------------
# 明显**不是麦克风**的输入端（排除名单）。
# 2026-12-15 实测：插上 EDIFIER 耳机后，Windows 的默认采集设备变成
# 「耳机 (EDIFIER W820NB 双金标版)」——它名字里没有"麦克风"，
# 按老规则会被过滤掉 → 下拉框里找不到、也选不了。
# 所以改成**排除法**：把已知的非麦克风端点排掉，其余都留。
NOT_A_MIC = (
    "voicemeeter", "vb-audio", "您听到的声音", "what u hear",
    "主声音", "立体声混音", "映射器", "speakertone", "wavetone",
)


def is_not_a_mic(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in NOT_A_MIC)


def playback_devices(dev: dict) -> list[dict]:
    """物理播放设备（耳机/音箱）—— 变声「自己听」那一路用。

    排除 Voicemeeter 的虚拟线（那条是给聊天软件的）和系统回环端点。
    """
    out: list[dict] = []
    seen: set[str] = set()
    for d in dev.get("devices", []):
        if int(d.get("max_output") or 0) < 1:
            continue
        if int(d.get("api") or 0) != 0:      # 只留 MME（实测能用，采样率也对得上）
            continue
        name = str(d.get("name") or "")
        low = name.lower()
        if "voicemeeter" in low or "vb-audio" in low:
            continue
        if "映射器" in name or "speakertone" in low:
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "index": d.get("index"), "api": d.get("api"),
                    "samplerate": d.get("samplerate")})
    return out


def default_output_name(dev: dict) -> str:
    """Windows 当前默认播放设备的名字（换耳机后页面要能看到它变了）。"""
    return str(dev.get("default_output_name") or "")


def input_devices(dev: dict) -> list[dict]:
    """能收声音的设备（去重同名，只留 MME 那条 —— 实测能用）。

    ⚠ 设备清单很长（同一个物理设备在 MME/DirectSound/WDM-KS 各有一条，
    还有一堆「您听到的声音」「主声音捕获」「Voicemeeter Out …」这种**不是麦克风**
    的输入端）。全塞进下拉框没人用得上，所以这里只留
    **MME + 名字里带「麦克风 / Microphone」**的那些。
    """
    out: list[dict] = []
    seen: set[str] = set()
    for d in dev.get("devices", []):
        if int(d.get("max_input") or 0) < 1:
            continue
        if int(d.get("api") or 0) != 0:      # 只留 MME 那条
            continue
        name = str(d.get("name") or "")
        if is_not_a_mic(name):
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "index": d.get("index"), "api": d.get("api"),
                    "samplerate": d.get("samplerate")})
    if not out:
        # 一个都没筛出来 → 退回"MME 的全部输入端"，宁可多也不给空
        for d in dev.get("devices", []):
            if int(d.get("max_input") or 0) < 1 or int(d.get("api") or 0) != 0:
                continue
            name = str(d.get("name") or "")
            if name in seen:
                continue
            seen.add(name)
            out.append({"name": name, "index": d.get("index"), "api": d.get("api"),
                        "samplerate": d.get("samplerate")})
    return out


def virtual_outputs(dev: dict) -> list[dict]:
    """Voicemeeter 的虚拟声卡线（变声往哪条写）。"""
    out: list[dict] = []
    for d in dev.get("devices", []):
        name = str(d.get("name") or "")
        low = name.lower()
        if "voicemeeter" not in low and "vb-audio" not in low:
            continue
        if int(d.get("max_output") or 0) < 1:
            continue
        # 只留 MME 那条：Voicemeeter 的 WASAPI 条目是 48 kHz，
        # 而麦克风是 44.1 kHz → 换算率不一致，块级写会不稳（另一个会话实测过）。
        if int(d.get("api") or 0) != 0:
            continue
        out.append({"name": name, "index": d.get("index"), "api": d.get("api"),
                    "samplerate": d.get("samplerate")})
    return out


def default_input_name(dev: dict) -> str:
    idx = int(dev.get("default_input", -1) or -1)
    for d in dev.get("devices", []):
        if int(d.get("index", -1)) == idx:
            return str(d.get("name") or "")
    return ""
