#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""voice_control.py 的单测（纯逻辑，不起模型、不占麦克风、不占 GPU）。

为什么单独一个文件：回归测试 test_webui.py 要占摄像头，
而变声这边要占麦克风和 GPU —— 混在一起两边都测不稳。
这里的测试全部是「拼命令 + 解析日志 + 认进程」这种纯逻辑，秒级跑完。

用法：
    .venv\\Scripts\\python.exe scripts\\test_voice_control.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import voice_control  # noqa: E402

PASS = 0
FAIL = 0


def ck(name: str, cond: bool, extra: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {extra}")


def main() -> int:
    print("=== voice_control 单测 ===")

    # 1) 解析实时指标
    lines = [
        "[live] streaming - press Ctrl+C to stop",
        "[live] block 0.180s (7938 samples), context 2.5s, steps 6",
        "[live]    0.5s  blocks=2  infer=  78.7 ms (avg   88.3, RTF 0.49)  q=0/0  overruns=0",
        "[live]   43.5s  blocks=241  infer=  73.5 ms (avg   75.2, RTF 0.42)  q=0/1  overruns=3",
    ]
    st = voice_control.parse_status(lines)
    ck("解析出 RTF", st["rtf"] == 0.42, str(st))
    ck("解析出 blocks", st["blocks"] == 241, str(st))
    ck("解析出 overruns", st["overruns"] == 3, str(st))
    ck("解析出经过时间", st["elapsed"] == 43.5, str(st))
    ck("空日志不报错", voice_control.parse_status([])["rtf"] is None)
    ck("杂行不影响解析", voice_control.parse_status(["随便一行"])["alive"] is False)

    # 2) 项目与音色表
    p = voice_control.VoiceProject()
    ok, msg = p.available()
    ck("变声项目可用", ok, msg)
    voices = p.list_voices()
    ck("读到音色表", len(voices) >= 1, str(len(voices)))
    ck("每个音色都有 name/backend/label",
       all(v.get("name") and v.get("backend") and v.get("label") for v in voices))
    ck("音色文件都在", all(v["exists"] for v in voices),
       str([v["name"] for v in voices if not v["exists"]]))

    # 3) 拼命令
    if voices:
        v0 = voices[0]
        cmd, err = p.build_cmd(v0["name"])
        ck("拼出命令", not err and len(cmd) >= 3, err)
        ck("用的是变声项目自己的解释器", str(p.python) in cmd[0], cmd[0] if cmd else "")
        ck("脚本路径在变声项目里", "ai-avatar-live" in cmd[2], cmd[2] if len(cmd) > 2 else "")
        if v0["backend"] == "seedvc":
            ck("seedvc 走 seedvc_live.py", cmd[2].endswith("seedvc_live.py"))
            ck("seedvc 带 --voice", "--voice" in cmd and v0["name"] in cmd)
            ck("seedvc 指定了注册表（绝对路径）", "--registry" in cmd)
        else:
            ck("rvc 走 rvc_live.py", cmd[2].endswith("rvc_live.py"))
            ck("rvc 带 --model", "--model" in cmd)

    cmd, err = p.build_cmd("这个音色不存在")
    ck("不存在的音色 → 报错且不给命令", bool(err) and not cmd, err)

    # 4) 进程树排除（踩过的坑：venv 的 python.exe 只是跳板）
    fake = [
        {"pid": 100, "ppid": 1, "cmd": "x"},
        {"pid": 200, "ppid": 100, "cmd": "x"},   # 跳板的儿子（真正干活的）
        {"pid": 300, "ppid": 200, "cmd": "x"},   # 孙子
        {"pid": 400, "ppid": 1, "cmd": "seedvc_live.py"},
    ]
    skip = voice_control._descendants(fake, (100,))
    ck("后代全部被排除", skip == {100, 200, 300}, str(skip))

    # 5) Voicemeeter 检测（只查在不在，不改任何东西）
    vm = voice_control.voicemeeter_running(max_age=0.0)
    ck("Voicemeeter 检测有明确结果", isinstance(vm, bool), str(vm))
    if vm:
        ck("在跑时缓存也返回 True", voice_control.voicemeeter_running(max_age=3.0) is True)

    # 6) 虚拟声卡输出线（= 选虚拟麦克风）
    lines = voice_control.virtual_output_lines(p)
    ck("能列出虚拟声卡输出线", len(lines) >= 1, str(len(lines)))
    ck("每条都有名字和说明", all(x.get("name") and x.get("note") for x in lines))
    ck("同一设备不会重复列出（按基名去重）",
       len({x["name"].split("(")[0].strip().lower() for x in lines}) == len(lines),
       str([x["name"] for x in lines]))

    # 7) 试听源（原声 / 变声后）
    srcs = voice_control.monitor_sources(p)
    keys = [s["key"] for s in srcs]
    ck("有「原声」监听源", "mic" in keys, str(keys))
    ck("有「变声后」监听源", "converted" in keys, str(keys))
    ck("每个源都有设备名", all(s.get("device") for s in srcs))

    # 8) 声音样本：加 → 删 → 撤销（真写变声项目的注册表，最后一定还原）
    import math
    import struct
    import wave

    name = "__测试样本__"
    wav = io.BytesIO()
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        frames = b"".join(struct.pack("<h", int(8000 * math.sin(i * 0.05)))
                          for i in range(22050))
        w.writeframes(frames)
    raw = wav.getvalue()
    try:
        ok, msg = p.add_sample(name, raw, "test.wav")
        ck("添加声音样本成功", ok, msg)
        ck("音色表里出现新样本", any(v["name"] == name for v in p.list_voices()))
        ok, msg = p.delete_sample(name)
        ck("删除声音样本成功", ok, msg)
        ck("音色表里已经没有它", not any(v["name"] == name for v in p.list_voices()))
        tid = msg
        ok, msg = p.undo_sample(tid)
        ck("撤销删除成功", ok, msg)
        ck("音色表里又回来了", any(v["name"] == name for v in p.list_voices()))
    finally:
        # 一定要清干净：别给变声项目留下测试音色
        try:
            p.delete_sample(name)
        except Exception:  # noqa: BLE001
            pass
    ck("清理后音色表里没有测试样本",
       not any(v["name"] == name for v in p.list_voices()))

    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
