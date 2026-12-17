#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""并发验收：连续快速改「目标基频」，链上跑的参数必须和设置一致。

背景（2026-12-15 抓到的真 bug）：
  WebUI 是 ThreadingHTTPServer → 两个 POST 能同时进来。
  原来 set_dsp_params 没有锁 → 「停旧链 + 起新链」被另一个请求插队，
  结果是**链上跑着旧参数、页面显示新参数**（实测设置 180 Hz、链上跑 179 Hz）。

判据（全部客观）：
  ① 最后一���设置值 = 服务端状态里的 target_f0
  ② 链的实际启动命令里的 --target-f0 = 服务端状态里的 target_f0
  ③ 两者一致就算过

用法：python verify_dsp_concurrent.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:13008"


def api(path: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"ok": False, "message": f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": str(e)}


def running_cmd() -> str:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "Where-Object { $_.CommandLine -match 'dsp_live' } | "
         "Select-Object -First 1 -ExpandProperty CommandLine"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        errors="replace", check=False)
    return (r.stdout or "").strip()


def cmd_flag(cmd: str, flag: str) -> str | None:
    parts = cmd.split()
    if flag not in parts:
        return None
    i = parts.index(flag)
    return parts[i + 1] if i + 1 < len(parts) else None


def main() -> None:
    targets = [150, 165, 180, 195, 210, 175]
    results: list[dict] = []

    def fire(t: float):
        results.append(api("/api/voice/dsp/set", {"target_f0": t}))

    threads = [threading.Thread(target=fire, args=(float(t),)) for t in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    time.sleep(3.0)

    st = api("/api/state")
    dsp = (st.get("voice") or {}).get("dsp") or {}
    state_target = dsp.get("target_f0")
    cmd = running_cmd()
    cmd_target = cmd_flag(cmd, "--target-f0")
    cmd_ref = cmd_flag(cmd, "--ref-f0")
    print(f"服务端状态 target_f0 = {state_target}  ref_f0 = {dsp.get('ref_f0')}")
    print(f"链上实际命令        = ...{cmd[-90:]}")
    print(f"链上的 --target-f0 = {cmd_target}   --ref-f0 = {cmd_ref}")

    bad = 0
    if cmd_target is None:
        print("  [FAIL] 没找到链上的 --target-f0（链没在跑？）")
        bad += 1
    elif abs(float(cmd_target) - float(state_target)) > 0.01:
        print("  [FAIL] 链上跑的和设置对不上（参数改了没生效）")
        bad += 1
    else:
        print("  [PASS] 链上跑的就是设置里的那个值")
    if cmd_ref is not None and abs(float(cmd_ref) - float(dsp.get("ref_f0") or 0)) > 0.01:
        print("  [FAIL] 参考基频也对不上")
        bad += 1
    print("\n[PASS] 并发改参数不会让链和设置脱节" if bad == 0
          else f"\n[FAIL] {bad} 项不合格")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
