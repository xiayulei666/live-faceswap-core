# -*- coding: utf-8 -*-
"""验证 RVC 变声的三件事（改完之后要能自己恢复原状）：

  ① 换音色（链在跑）→ **重启实时会话**（服务里的会话把引擎对象抓在手里了）
  ② 变调（链在跑）→ **不重启**，下一个处理块就生效
  ③ 变声服务被杀掉 → 点「开启变声」时 WebUI **自动把它拉起来**
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:13008"


def post(path: str, obj: dict, timeout: float = 240) -> dict:
    req = urllib.request.Request(BASE + path, data=json.dumps(obj).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str, timeout: float = 30) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def state() -> dict:
    return get("/api/state")["voice"]


def wait_blocks(v0: int, timeout: float = 30) -> int:
    """等实时会话重新开始出块（换音色后 blocks 会从 0 重新数）。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = state()
        if v.get("running") and v.get("stats", {}).get("blocks", 0) < v0:
            return v["stats"]["blocks"]
        time.sleep(1.0)
    return -1


print("=== 起始状态 ===")
v = state()
print(f"running={v['running']} model={v['model']} pitch={v['pitch']} "
      f"blocks={v['stats']['blocks']} 服务在跑={v['service_running']}")

# ---- ① 换音色 → 应该重启实时会话 ----------------------------------------
blocks_before = v["stats"]["blocks"]
t0 = time.time()
r = post("/api/voice/set", {"model": "YunXi", "user": True})
print(f"\n① 换音色: ok={r.get('ok')} {r.get('message', '')[:90]}（耗时 {time.time()-t0:.1f} 秒）")
time.sleep(3)
v = state()
print(f"   换完: model={v['model']} running={v['running']} blocks={v['stats']['blocks']} "
      f"（换之前 blocks={blocks_before}）")
print("   → blocks 归零 = 实时会话确实重启了" if v["stats"]["blocks"] < blocks_before
      else "   → blocks 没归零：会话**没有**重启")

# ---- ② 变调 → 不该重启 --------------------------------------------------
blocks_before = v["stats"]["blocks"]
r = post("/api/voice/set", {"pitch": 0, "user": True})
print(f"\n② 变调到 0 半音: ok={r.get('ok')} {r.get('message', '')[:90]}")
time.sleep(3)
v = state()
print(f"   pitch={v['pitch']} blocks={v['stats']['blocks']}（变之前 {blocks_before}）")
print("   → blocks 继续增长 = 没有重启（热切换）" if v["stats"]["blocks"] > blocks_before
      else "   → blocks 没涨：会话可能重启了")

# ---- ③ 杀掉变声服务 → WebUI 应该自动把它拉起来 --------------------------
import subprocess  # noqa: E402
out = subprocess.run(["powershell", "-NoProfile", "-Command",
                      "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                      "Where-Object { $_.CommandLine -match 'voice-changer' } | "
                      "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"],
                     capture_output=True, text=True, errors="replace")
print(f"\n③ 杀掉变声服务（{out.stdout.strip()[:60]}）")
time.sleep(2)
print(f"   现在服务在跑吗：{state()['service_running']}")
r = post("/api/voice/start", {"user": True})
print(f"   点「开启变声」: ok={r.get('ok')} {r.get('message', '')[:110]}")
v = state()
print(f"   结果: 服务在跑={v['service_running']} running={v['running']} model={v['model']} "
      f"pitch={v['pitch']} out={v.get('output_device')}")

# ---- 恢复原状 -------------------------------------------------------------
r = post("/api/voice/set", {"model": "TalkTalkAI", "pitch": 12, "user": True})
print(f"\n恢复: ok={r.get('ok')} {r.get('message', '')[:90]}")
time.sleep(3)
v = state()
print(f"最终: model={v['model']} pitch={v['pitch']} running={v['running']} "
      f"out={v.get('output_device')} 每块={v['stats']['avg_proc_ms']}ms 欠载={v['stats']['underrun']}")
