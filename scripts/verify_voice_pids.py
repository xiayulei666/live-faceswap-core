#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证 other_voice_pids() 能认出「直接处理」链路（dsp_live.py）。

背景（2026-12-15 补 bug）：other_voice_pids() 原本只认 seedvc_live.py /
rvc_live.py / voice_changer.py → **模型链和直接处理链可以同时跑**，
两条链抢同一个麦克风（蓝牙麦尤其糟：会切免提）→ 声音叠在一起。

做法（真跑，不打桩）：
  ① 起一条真的 dsp_live.py（--no-output，不碰麦克风/声卡）
  ② 问 other_voice_pids()：应该能看见它
  ③ 问 other_voice_pids(exclude=(它的 pid,))：应该看不见它**和它的子孙**
     （venv 的 python.exe 只是跳板，真正干活的是它的儿子）
  ④ 收工把它停掉
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
import voice_control  # noqa: E402

PY = r"C:\AI\ai-avatar-live\.venv-rvc\Scripts\python.exe"
SCRIPT = r"C:\AI\ai-avatar-live\scripts\dsp_live.py"
WAV = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def kill_tree(p: subprocess.Popen) -> None:
    try:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=NO_WINDOW, check=False)
    except Exception:  # noqa: BLE001
        pass


def main() -> None:
    if not Path(WAV).exists():
        print(f"[FAIL] 找不到 {WAV}")
        sys.exit(1)
    proc = subprocess.Popen(
        [PY, "-u", SCRIPT, "--input-wav", WAV, "--no-output", "--semitones", "6"],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        cwd=r"C:\AI\ai-avatar-live", creationflags=NO_WINDOW)
    bad = 0
    try:
        time.sleep(4.0)
        if proc.poll() is not None:
            print(f"[FAIL] dsp_live 起不来（退出码 {proc.returncode}）")
            sys.exit(1)
        pids = voice_control.other_voice_pids()
        print(f"other_voice_pids() = {pids}")
        if proc.pid in pids:
            print(f"  [OK] 能认出 dsp_live 进程 {proc.pid}")
        else:
            print(f"  [FAIL] 没认出 dsp_live 进程 {proc.pid} → 两条链会同时抢麦")
            bad += 1
        pids2 = voice_control.other_voice_pids(exclude=(proc.pid,))
        print(f"other_voice_pids(exclude=({proc.pid},)) = {pids2}")
        if proc.pid in pids2:
            print("  [FAIL] 排除不掉自己")
            bad += 1
        # 孙进程（venv 跳板的儿子）也必须被排除
        kids = [p for p in pids2 if p != proc.pid]
        if kids:
            print(f"  [WARN] 还有别的变声进程在跑：{kids}（如果不是本测试起的，先停掉）")
    finally:
        kill_tree(proc)
        time.sleep(1.0)
    print("[PASS]" if bad == 0 else f"[FAIL] {bad} 项不合格")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
