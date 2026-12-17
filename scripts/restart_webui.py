#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""重启 WebUI（13008）并把整条链重新拉起来。

顺序很重要：
  停：变声 → 虚拟摄像头 → 管线 → 监听 → WebUI
  起：WebUI → 管线 → 虚拟摄像头 → 变声 → 监听

用法：python restart_webui.py [--no-restart-chain]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
# 虚拟摄像头设备名的唯一真源（2026-12-16 改名后必须跟着走）
try:
    import vcam_device as _vd
    VCAM_DEVICE = _vd.device_name()
except Exception:  # noqa: BLE001
    VCAM_DEVICE = "HD Pro Webcam 2026"
PORT = 13008
BASE = f"http://127.0.0.1:{PORT}"
PYTHONW = os.path.join(ROOT, ".venv", "Scripts", "pythonw.exe")
WEBUI = os.path.join(ROOT, "scripts", "webui.py")


def api(path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:  # 服务端自己回的错误
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"ok": False, "message": f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": str(e)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_port(up: bool = True, timeout: float = 40.0) -> bool:
    import socket
    end = time.time() + timeout
    while time.time() < end:
        s = socket.socket()
        s.settimeout(0.5)
        try:
            s.connect(("127.0.0.1", PORT))
            s.close()
            if up:
                return True
        except OSError:
            if not up:
                return True
        finally:
            try:
                s.close()
            except OSError:
                pass
        time.sleep(0.4)
    return False


def stop_chain() -> None:
    log("停变声")
    api("/api/voice/stop", {})
    time.sleep(1.0)
    log("停虚拟摄像头")
    api("/api/vcam/stop", {})
    time.sleep(0.6)
    log("停管线")
    api("/api/pipeline/stop", {})
    time.sleep(1.0)
    log("停监听")
    api("/api/voice/monitor/stop", {})


def kill_webui() -> None:
    log("杀 WebUI 进程")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "stop_webui.py")],
                   timeout=90, check=False)


def start_webui() -> None:
    log("起 WebUI")
    # 把 WebUI 的 stdout/stderr **落盘**（2026-12-15 晚加）：
    # WebUI 是用 pythonw 起的（不弹窗口），stdout 之前直接丢掉了 →
    # 看门狗的提示（"监听进程退出了，自动重启"）全都看不见，
    # 排查「监听又没了」时一点线索都没有。
    LOG = os.path.join(ROOT, "logs", "webui.log")
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    fh = open(LOG, "ab", buffering=0)
    fh.write(f"\n===== WebUI 启动 {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
             .encode("utf-8"))
    subprocess.Popen([PYTHONW, WEBUI], cwd=ROOT,
                     stdout=fh, stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if not wait_port(True, 40):
        raise SystemExit("WebUI 没起来（端口 13008）")
    log("WebUI 起来了")


def start_chain() -> None:
    # Voicemeeter 是 WebUI 的子进程 → WebUI 被杀时它也跟着没了（已知坑）。
    # 没有 B1 母线就没有变声，所以起链之前先把它拉起来。
    vm = api("/api/voice/voicemeeter/start", {}, timeout=30)
    log(f"  Voicemeeter: {vm.get('message', '')[:80]}")
    log("起管线（要加载模型，最慢的一步）")
    r = api("/api/pipeline/start", {
        "source": "ComfyUI_00005_ppjkk_1780915109.png",
        "enhance": True, "trt": True, "width": 1280, "height": 720,
    }, timeout=120)
    log(f"  管线 ok={r.get('ok')} {r.get('message', '')[:120]}")
    log("起虚拟摄像头")
    r = api("/api/vcam/start", {"device": VCAM_DEVICE,
                                "width": 1280, "height": 720}, timeout=60)
    log(f"  虚拟摄像头 ok={r.get('ok')} {r.get('message', '')[:120]}")
    log("起变声（RVC 变声服务 14101）")
    # 变声本体在**另一个服务进程**里（本地 RVC v2），这里只是开它的实时会话。
    r = api("/api/voice/start", {"user": True}, timeout=180)
    log(f"  变声 ok={r.get('ok')} {r.get('message', '')[:120]}")
    time.sleep(6)
    log("起监听")
    r = api("/api/voice/monitor/start", {"source": "mic"}, timeout=60)
    log(f"  监听 ok={r.get('ok')} {r.get('message', '')[:120]}")


def main() -> None:
    only_webui = "--no-restart-chain" in sys.argv
    try:
        if not only_webui:
            stop_chain()
        kill_webui()
        time.sleep(1.5)
        start_webui()
        if not only_webui:
            start_chain()
        st = api("/api/state", None, timeout=20)
        log("最终状态：" + json.dumps({
            "pipeline": (st.get("pipeline") or {}).get("running"),
            "vcam": (st.get("vcam") or {}).get("running"),
            "voice": (st.get("voice") or {}).get("running"),
            "monitor": (st.get("monitor") or {}).get("running"),
        }, ensure_ascii=False))
    except Exception as e:  # noqa: BLE001
        log(f"出错了：{e}")
        raise


if __name__ == "__main__":
    main()
