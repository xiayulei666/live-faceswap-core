# -*- coding: utf-8 -*-
"""实时链路压力测试：变声 + 换脸同时跑，实测链路延迟与丢块。

为什么要有这个
--------------
旁路 A/B（--input-wav）测的是**纯算法链路**：block 0.12 时实测 70~80ms。
但 paul 反馈的是**真实使用**下「延迟差不多 2 秒」。两者的差就在：
    麦克风设备缓冲 + 声卡/Voicemeeter 重采样 + GPU 排队 + 软件缓冲
这里把整条实时链路拉起来（真麦克风 → 变声 → Voicemeeter；同时换脸管线吃 GPU），
然后每 2 秒读一次页面状态里的：
    · 链路延迟（输入采集 → 输出产出，滑动平均 + 峰值）
    · 丢块数（输入侧 / 输出侧）
    · RTF（GPU 够不够）
    · 换脸帧率
最后打印汇总表。

⚠ 会真的占用摄像头和麦克风，跑之前确认没人正在用。
用法：
    python live_stress_test.py [--seconds 60] [--port 13008]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request


def get_json(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, payload: dict, timeout: float = 60.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=13008)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--voice", default="gongxiao")
    ap.add_argument("--profile", default="", help="变声档位 key（fast/balanced/clear）")
    ap.add_argument("--out", default=r"C:\AI\live-faceswap\outputs\live_stress.json")
    a = ap.parse_args()
    base = "http://127.0.0.1:%d" % a.port

    st = get_json(base + "/api/state")
    src = (st.get("faces") or [{}])[0].get("name") or st.get("source")

    if a.profile:
        print("切档位到 %s ..." % a.profile)
        r = post_json(base + "/api/voice/profile/set", {"profile": a.profile})
        print("  ", r.get("message"))
        time.sleep(1)
    print("用源脸：", src)

    print("启动变声（%s）..." % a.voice)
    r = post_json(base + "/api/voice/set", {"voice": a.voice, "user": True})
    print("  ", r.get("message"))
    # 变声要先 warmup（CUDA 预热）再开麦，等它进入 running
    for _ in range(40):
        time.sleep(1)
        s = get_json(base + "/api/state")
        if (s.get("voice") or {}).get("running"):
            break
    print("启动换脸管线（吃 GPU，制造真实竞争）...")
    r = post_json(base + "/api/pipeline/start",
                  {"source": src, "enhance": True, "trt": True,
                   "width": 1280, "height": 720})
    print("  ", r.get("message"))

    samples = []
    t_end = time.time() + a.seconds
    try:
        while time.time() < t_end:
            time.sleep(2)
            try:
                s = get_json(base + "/api/state")
            except Exception as e:  # noqa: BLE001
                print("读状态失败：", e)
                continue
            v = s.get("voice") or {}
            p = s.get("pipeline") or {}
            pstats = p.get("stats") or {}
            row = {
                "t": round(a.seconds - (t_end - time.time()), 1),
                "voice_running": v.get("running"),
                "delay_ms": v.get("delay_ms"),
                "delay_max_ms": v.get("delay_max_ms"),
                "rtf": v.get("rtf"),
                "drops_in": v.get("drops_in"),
                "drops_out": v.get("drops_out"),
                "overruns": v.get("overruns"),
                "pipe_running": p.get("running"),
                "fps": pstats.get("fps"),
                "face_hit_rate": pstats.get("face_hit_rate"),
            }
            samples.append(row)
            print("t=%5.1fs  延迟 %sms(max %s)  RTF %s  丢块 %s/%s  帧率 %s" % (
                row["t"], row["delay_ms"], row["delay_max_ms"], row["rtf"],
                row["drops_in"], row["drops_out"], row["fps"]), flush=True)
    finally:
        print("收尾：停管线、停变声")
        try:
            post_json(base + "/api/pipeline/stop", {})
        except Exception as e:  # noqa: BLE001
            print("  停管线失败：", e)
        try:
            post_json(base + "/api/voice/stop", {})
        except Exception as e:  # noqa: BLE001
            print("  停变声失败：", e)

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    delays = [r["delay_ms"] for r in samples if r.get("delay_ms") is not None]
    if delays:
        print("\n=== 汇总 ===")
        print("链路延迟：最小 %.0fms  中位 %.0fms  最大 %.0fms" % (
            min(delays), sorted(delays)[len(delays) // 2], max(delays)))
    print("丢块合计：输入 %s / 输出 %s" % (
        max([r.get("drops_in") or 0 for r in samples] or [0]),
        max([r.get("drops_out") or 0 for r in samples] or [0])))
    fps = [r["fps"] for r in samples if r.get("fps")]
    if fps:
        print("换脸帧率：最低 %.1f  中位 %.1f" % (
            min(fps), sorted(fps)[len(fps) // 2]))
    print("原始数据：", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
