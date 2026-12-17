# -*- coding: utf-8 -*-
"""管线已经在跑的情况下，fp16 vs fp32 的变声链对照（同一时刻、同一负载）。

要分清两个混淆变量
------------------
第一次「均衡档」压力测试时延迟从 98ms 涨到 417ms、输入丢块 101 次。当时有两个
可能的原因：
    A. 那一轮跑的是 **fp16**（旧代码还没把 fp16 关掉）
    B. 那一轮是 **管线冷启动**（TensorRT 引擎首次编译 + cuDNN autotune，GPU 吃满）
后来用当前代码（fp32）重跑，同样条件下延迟稳在 87~92ms、丢块 0 —— 两种解释都说得通。
这个脚本在**管线已经热起来之后**分别跑 fp16 / fp32，把两个变量分开。

用法：
    python ab_fp16_under_load.py --seconds 35
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

VOICE = Path(r"C:\AI\ai-avatar-live")
RPY = VOICE / ".venv-rvc" / "Scripts" / "python.exe"
SEEDVC = VOICE / "scripts" / "seedvc_live.py"
REG = VOICE / "voices" / "voices.json"
OUT = Path(r"C:\AI\live-faceswap\outputs\voice_ab")

RE_RTF = re.compile(r"RTF\s+([\d.]+)")
RE_DELAY = re.compile(r"delay=([\d.]+)ms\(max\s+([\d.]+)\)")
RE_DROPS = re.compile(r"drops=(\d+)/(\d+)")


def get_json(url, timeout=20.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url, payload, timeout=90.0):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_one(tag: str, fp16: bool, seconds: float, block: float, steps: int):
    out_wav = OUT / f"L_{tag}.wav"
    cmd = [str(RPY), "-u", str(SEEDVC),
           "--voice", "gongxiao", "--registry", str(REG),
           "--input", "耳机 (EDIFIER W820NB 双金标版)",
           "--output", "Voicemeeter In 2",      # 不上 B1 母线，别干扰正在用的链路
           "--tap", str(out_wav),
           "--seconds", str(seconds),
           "--seed", "1234",
           "--steps", str(steps), "--cfg", "0.3", "--block-time", str(block)]
    if fp16:
        cmd.append("--fp16")
    lines = []
    p = subprocess.Popen(cmd, cwd=str(VOICE), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1)

    def reader():
        for ln in p.stdout:
            lines.append(ln)
            if "[live]" in ln:
                print("   ", ln.rstrip(), flush=True)
    t = threading.Thread(target=reader, daemon=True)
    t.start()
    p.wait(timeout=seconds + 60)
    t.join(timeout=5)

    rtfs, delays, dmax = [], [], []
    di = do = 0
    for ln in lines:
        m = RE_RTF.search(ln)
        if m:
            rtfs.append(float(m.group(1)))
        m = RE_DELAY.search(ln)
        if m:
            delays.append(float(m.group(1)))
            dmax.append(float(m.group(2)))
        m = RE_DROPS.search(ln)
        if m:
            di = int(m.group(1))
            do = int(m.group(2))
    res = {
        "组": tag,
        "fp16": fp16,
        "block": block,
        "steps": steps,
        "RTF均值": round(sum(rtfs) / len(rtfs), 3) if rtfs else None,
        "RTF最大": round(max(rtfs), 3) if rtfs else None,
        "延迟中位ms": round(sorted(delays)[len(delays) // 2], 1) if delays else None,
        "延迟最大ms": round(max(delays), 1) if delays else None,
        "峰值ms": round(max(dmax), 1) if dmax else None,
        "输入丢块": di,
        "输出丢块": do,
    }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=35.0)
    ap.add_argument("--port", type=int, default=13008)
    ap.add_argument("--block", type=float, default=0.12)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--order", default="fp32-first",
                    help="跑哪个先：fp32-first / fp16-first（换顺序复测用，"
                         "排除「谁先跑谁占便宜」的顺序效应）")
    a = ap.parse_args()
    base = "http://127.0.0.1:%d" % a.port

    st = get_json(base + "/api/state")
    p = st.get("pipeline") or {}
    started_here = False
    if not p.get("running"):
        print("管线没在跑 → 先启动（这一步会吃掉冷启动开销）")
        src = (st.get("faces") or [{}])[0].get("name") or "source_face_front.jpg"
        r = post_json(base + "/api/pipeline/start",
                      {"source": src, "enhance": True, "trt": True,
                       "width": 1280, "height": 720})
        print("  ", r.get("message"))
        started_here = True
        time.sleep(25)          # 等管线彻底热起来（引擎编译、预热都过去）
    print("管线已热。开始对照：\n")

    rows = []
    order = (("fp16", True), ("fp32", False)) if a.order == "fp16-first" \
        else (("fp32", False), ("fp16", True))
    for tag, fp16 in order:
        print("--- %s ---" % tag, flush=True)
        rows.append(run_one(tag, fp16, a.seconds, a.block, a.steps))
        print("   结果：", json.dumps(rows[-1], ensure_ascii=False), flush=True)
        time.sleep(5)

    if started_here:
        try:
            post_json(base + "/api/pipeline/stop", {})
        except Exception as e:  # noqa: BLE001
            print("停管线失败：", e)

    out = OUT / "fp16_under_load.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n%-8s %-6s %-8s %-8s %-10s %-8s" % ("组", "fp16", "RTF均值", "RTF最大", "延迟中位", "丢块入/出"))
    for r in rows:
        print("%-8s %-6s %-8s %-8s %-10s %-8s" % (
            r["组"], r["fp16"], r["RTF均值"], r["RTF最大"],
            r["延迟中位ms"], "%s/%s" % (r["输入丢块"], r["输出丢块"])))
    print("结果已写：", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
