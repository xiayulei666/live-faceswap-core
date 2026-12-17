#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量一量：变声开着的时候，换脸管线掉不掉帧。

为什么要有这个脚本（V1.1 集成时加的）：
  变声（Seed-VC）和换脸（inswapper + GFPGAN + TensorRT）都要占 GPU，
  16GB 卡两边一起跑会不会互相拖慢，**只能实测**，不能猜。

口径（踩过的坑）：
  - 页面上的 FPS 是 **30 帧滚动平均**，会骗人 → 这里用
    「一段时间内累计帧数的增量 ÷ 时间」算长期帧率。
  - **必须同时看 face_hit_rate**：没有检出人脸的帧走的是快路径，
    帧率高但根本没换脸，这种数据一律作废。
  - 变声启动要 11 秒（模型加载 + 预热）→ 开变声后要先等它稳定再采样。

用法（换脸管线要先在页面上启动，或本脚本帮你启动）：
    .venv\\Scripts\\python.exe scripts\\measure_voice_impact.py --seconds 30
    .venv\\Scripts\\python.exe scripts\\measure_voice_impact.py --voice gongxiao --seconds 40
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:13008"
STATS = r"C:\AI\live-faceswap\outputs\live_stats.json"


def api(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body or {}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as f:
        return json.loads(f.read())


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=20) as f:
        return json.loads(f.read())


def read_stats() -> dict:
    try:
        with open(STATS, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def sample(seconds: float, label: str) -> dict:
    """采一段样：返回 {fps, frames, hit, ms, ok}。hit 太低 → 作废。"""
    a = read_stats()
    t0 = time.time()
    time.sleep(seconds)
    b = read_stats()
    dt = time.time() - t0
    df = int(b.get("frames") or 0) - int(a.get("frames") or 0)
    fps = df / dt if dt > 0 else 0.0
    hit = b.get("face_hit_rate")
    ok = hit is not None and hit >= 0.5
    print(f"  [{label}] {df} 帧 / {dt:.1f}s = {fps:.1f} FPS | "
          f"单帧 {b.get('avg_frame_ms')} ms | 人脸命中率 {hit} | "
          f"{'有效' if ok else '⚠ 作废（没检出人脸）'}")
    return {"label": label, "fps": round(fps, 2), "frames": df, "seconds": round(dt, 1),
            "hit": hit, "ms": b.get("avg_frame_ms"), "ok": ok}


def main() -> int:
    ap = argparse.ArgumentParser(description="测变声对换脸帧率的影响")
    ap.add_argument("--voice", default="gongxiao", help="用哪个音色（默认 gongxiao）")
    ap.add_argument("--seconds", type=float, default=30.0, help="每段采样多少秒")
    ap.add_argument("--warmup", type=float, default=15.0,
                    help="开变声后等它稳定多少秒再采样（模型加载 + 预热 ≈ 11s）")
    args = ap.parse_args()

    st = get("/api/state")
    pipe = (st.get("pipeline") or {}).get("running")
    # 管线也可以是**手动**起的（比如喂一个带脸的视频做对照实验），
    # 那时 WebUI 里显示「没在跑」，但 live_stats.json 在实时刷新 → 照样能量。
    fresh = False
    try:
        fresh = (time.time() - os.path.getmtime(STATS)) < 10.0
    except OSError:
        fresh = False
    if not (pipe or fresh):
        print("[测] 换脸管线没在跑（WebUI 里点「启动换脸」，或手动起一条管线）")
        return 2

    print("=== 基线：变声没开 ===")
    base = sample(args.seconds, "变声关")

    print(f"=== 开变声（{args.voice}）===")
    r = api("/api/voice/set", {"voice": args.voice})
    print(f"  {r.get('message')}")
    if not r.get("ok"):
        print("[测] 变声没起来，这一轮作废")
        return 3
    time.sleep(args.warmup)
    withv = sample(args.seconds, "变声开")

    print("=== 关变声，回到基线 ===")
    r = api("/api/voice/set", {"voice": "off"})
    print(f"  {r.get('message')}")
    time.sleep(5)
    after = sample(args.seconds, "变声关（复测）")

    print("\n=== 结论 ===")
    drop = base["fps"] - withv["fps"]
    pct = (drop / base["fps"] * 100) if base["fps"] else 0.0
    back = after["fps"]
    print(f"  变声关：{base['fps']} FPS（复测 {back} FPS）")
    print(f"  变声开：{withv['fps']} FPS  → 掉了 {drop:.2f} FPS（{pct:.1f}%）")
    if base["ok"] and withv["ok"] and after["ok"]:
        print("  三段都检出了人脸 → 数据有效")
        if pct <= 10:
            print("  判定：变声对换脸帧率影响很小（≤10%）")
        else:
            print("  判定：变声明显拖慢换脸，需要调参数或分时启用")
    else:
        print("  ⚠ 有人脸命中率不达标 → 这组数字不可用，重测")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
