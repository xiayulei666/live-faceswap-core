#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""一键体检：把今晚三件事的**客观指标**一次跑出来（paul 明天自己跑也行）。

跑什么
------
1. 变声服务状态：线程限制 / CPU 占用 / GPU 利用率 / 显存 / 欠载
2. 变声门限当前档位与统计（不改档位，只看）
3. 摄像头设备清单 + 虚拟摄像头是否可用
4. 换脸管线/虚拟摄像头状态 + 「摄像头被抢」标志
5. 回归测试是否还全绿（可选 --tests）

用法
----
    python scripts\check_tonight.py            # 状态体检
    python scripts\check_tonight.py --tests    # 加上跑回归测试
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(r"C:\AI\live-faceswap")
VC = r"C:\AI\voice-changer"
PY312 = r"C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe"

OK = "\033[92m✅\033[0m"
WARN = "\033[93m⚠\033[0m"
BAD = "\033[91m❌\033[0m"


def get(url, timeout=12):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", action="store_true", help="顺便跑回归测试")
    a = ap.parse_args()

    print("=" * 64)
    print("1. 变声服务（14101）")
    print("=" * 64)
    st = get("http://127.0.0.1:14101/api/realtime/status")
    if "_error" in st:
        print(f"  {BAD} 服务没起来：{st['_error']}")
    else:
        th = st.get("threads", {})
        cpu = st.get("cpu", {})
        print(f"  运行中: {st.get('running')}   模型: {st.get('model_loaded')}")
        print(f"  线程限制: torch={th.get('torch_threads')} faiss={th.get('faiss_threads')} "
              f"OMP_WAIT_POLICY={th.get('omp_wait_policy')} (核数 {th.get('cpu_count')})")
        print(f"  CPU 占用: {cpu.get('cpu_percent')}%   线程数: {cpu.get('num_threads')}   "
              f"显存: {cpu.get('gpu_mem_mb')} MB   GPU: {cpu.get('gpu_util_percent')}%")
        print(f"  每块耗时: 平均 {st.get('avg_proc_ms'):.1f} ms / 最大 {st.get('max_proc_ms'):.1f} ms"
              f"   欠载 {st.get('underrun')}   迟到 {st.get('late')}")
        print(f"  门限档位: {st.get('noise_gate_dbfs')} dBFS (paul 自己调，我不动)   "
              f"当前输入 {st.get('in_db'):.1f} dBFS   被挡块数 {st.get('gated')}")
        print(f"  OLA: {st.get('cfg', {}).get('ola')}   ola_ctx={st.get('cfg', {}).get('ola_ctx')}   "
              f"索引率 index_rate={st.get('cfg', {}).get('index_rate')}")
        print(f"  引擎实际生效: index_rate={st.get('engine_index_rate')}   "
              f"pitch={st.get('engine_pitch')}   x_pad={st.get('engine_x_pad')} "
              f"(t_pad={st.get('engine_t_pad')} 样本)   模型={st.get('engine_model')}")
        threads = get("http://127.0.0.1:14101/api/threads")
        print(f"  /api/threads: {json.dumps(threads, ensure_ascii=False)}")

    print()
    print("=" * 64)
    print("2. 换脸 + 虚拟摄像头（13008）")
    print("=" * 64)
    ws = get("http://127.0.0.1:13008/api/state")
    if "_error" in ws:
        print(f"  {BAD} WebUI 没起来：{ws['_error']}")
    else:
        p = ws.get("pipeline", {})
        v = ws.get("vcam", {})
        sw = ws.get("swap", {})
        stt = p.get("stats", {}) or {}
        print(f"  换脸管线: 运行中={p.get('running')}   换脸开关={sw.get('enabled')}   "
              f"直通={sw.get('passthrough')}")
        print(f"  帧数: {stt.get('frames')}   FPS: {stt.get('fps')}   "
              f"单帧: {stt.get('avg_frame_ms')} ms")
        if stt.get("camera_lost"):
            print(f"  {WARN} 摄像头被别的程序占着（已等 {stt.get('camera_lost_sec')} 秒）"
                  f"—— 管线在等，放开就自动恢复")
        else:
            print(f"  摄像头: 正常")
        vst = v.get("stats", {}) or {}
        print(f"  虚拟摄像头: 运行中={v.get('running')}   设备={v.get('device')}   "
              f"已推 {vst.get('frames_sent')} 帧 / {vst.get('fps')} fps")

    print()
    print("=" * 64)
    print("3. 摄像头设备清单")
    print("=" * 64)
    ffmpeg = r"C:\AI\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"
    if os.path.exists(ffmpeg):
        try:
            p = subprocess.run([ffmpeg, "-hide_banner", "-f", "dshow", "-i", "dummy"],
                               capture_output=True, text=True, timeout=20,
                               encoding="utf-8", errors="ignore")
            for line in (p.stderr or "").splitlines():
                if "(video)" in line:
                    print(f"  {line.strip()}")
        except Exception as e:  # noqa: BLE001
            print(f"  枚举失败: {e}")
    print("  提示：QQ 里要选 OBS Virtual Camera（选完完全退出 QQ 再重开）")

    if a.tests:
        print()
        print("=" * 64)
        print("4. 回归测试")
        print("=" * 64)
        for name, cmd in (
                ("变声控制", [PY312, str(ROOT / "scripts" / "test_voice_control.py")]),
                ("DSP 链", [r"C:\AI\ai-avatar-live\.venv-rvc\Scripts\python.exe",
                            str(ROOT / "scripts" / "test_dsp_chain.py")]),
        ):
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                                   encoding="utf-8", errors="ignore")
                tail = [ln for ln in (p.stdout or "").splitlines()
                        if "通过" in ln or "失败" in ln or "结果" in ln]
                print(f"  {name}: {tail[-1] if tail else '（无输出）'}")
            except Exception as e:  # noqa: BLE001
                print(f"  {name}: 失败 {e}")


if __name__ == "__main__":
    main()
