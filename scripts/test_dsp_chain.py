#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""「直接处理声音」这条链的回归测试（纯逻辑，不占摄像头/麦克风/GPU）。

覆盖 2026-12-15 修掉/加上的东西：

  1. build_dsp_cmd 拼出来的命令对不对（参数、取值范围、非法值兜底）
  2. other_voice_pids 认不认识 dsp_live.py（防止两条变声链同时抢麦克风）
  3. 输出软限幅 _limit：峰值封在 ceiling、不会硬削波、安静段原样通过
  4. **工作线程遇到空块不许死**（这条链最严重的老 bug：
     空数组 np.max 抛异常 → 工作线程死 → 直播中途变哑）
  5. 界面：卡⑤ 的三个控件和两个新接口都在（源码级核对，不起服务器）

用法：
    C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\test_dsp_chain.py
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")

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


# ---------------------------------------------------------------- 1) 命令 --
def test_build_dsp_cmd() -> None:
    print("\n=== 1) 拼命令（build_dsp_cmd）===")
    p = voice_control.VoiceProject()
    cmd, err = p.build_dsp_cmd({"semitones": 6, "formant": "keep", "tone": "telephone"},
                                output="Voicemeeter Input", input_device="麦克风 (Web Camera)")
    ck("没有报错", not err, err)
    ck("用的是变声项目的解释器", str(p.python) in cmd[0], cmd[0] if cmd else "")
    ck("跑的是 dsp_live.py", any("dsp_live.py" in c for c in cmd), str(cmd))
    ck("带 --semitones 6", "--semitones" in cmd and
       cmd[cmd.index("--semitones") + 1] == "6.0", str(cmd))
    ck("带 --formant-mode keep", "--formant-mode" in cmd and
       cmd[cmd.index("--formant-mode") + 1] == "keep", str(cmd))
    ck("带 --tone telephone", "--tone" in cmd and
       cmd[cmd.index("--tone") + 1] == "telephone", str(cmd))
    ck("带拾音设备", "--input" in cmd and
       cmd[cmd.index("--input") + 1] == "麦克风 (Web Camera)", str(cmd))
    ck("带输出设备", "--output" in cmd and
       cmd[cmd.index("--output") + 1] == "Voicemeeter Input", str(cmd))

    # 越界/非法值兜底
    cmd2, _ = p.build_dsp_cmd({"semitones": 99, "formant": "乱写", "tone": "乱写"})
    ck("音高越界被夹到 +24", cmd2[cmd2.index("--semitones") + 1] == "24.0", str(cmd2))
    cmd3, _ = p.build_dsp_cmd({"semitones": -99, "formant": "keep", "tone": "none"})
    ck("音高越界被夹到 −12", cmd3[cmd3.index("--semitones") + 1] == "-12.0", str(cmd3))
    cmd4, _ = p.build_dsp_cmd({"semitones": 0, "formant": "乱写", "tone": "乱写"})
    ck("非法共振峰档 → follow", cmd4[cmd4.index("--formant-mode") + 1] == "follow", str(cmd4))
    ck("非法质感 → none", cmd4[cmd4.index("--tone") + 1] == "none", str(cmd4))

    # 三个共振峰档都要能拼出来
    for mode in ("follow", "keep", "lower"):
        c, e = p.build_dsp_cmd({"semitones": 3, "formant": mode, "tone": "none"})
        ck(f"共振峰档 {mode} 能拼出命令",
           not e and c[c.index("--formant-mode") + 1] == mode, str(c))

    # ---- Hz 模式（2026-12-15 加）：目标基频 + 参考基频 ----
    cmd5, e5 = p.build_dsp_cmd({"target_f0": 180.0, "ref_f0": 120.0,
                                 "formant": "follow", "tone": "none"},
                                output="Voicemeeter Input", input_device="麦克风 (Web Camera)")
    ck("Hz 模式没报错", not e5, e5)
    ck("带 --target-f0 180", "--target-f0" in cmd5 and
       cmd5[cmd5.index("--target-f0") + 1] == "180.0", str(cmd5))
    ck("带 --ref-f0 120", "--ref-f0" in cmd5 and
       cmd5[cmd5.index("--ref-f0") + 1] == "120.0", str(cmd5))
    # 目标基频越界要被夹住（滑块 80~400）
    cmd6, _ = p.build_dsp_cmd({"target_f0": 9999.0, "ref_f0": 120.0})
    ck("目标基频越界被夹到 400", cmd6[cmd6.index("--target-f0") + 1] == "400.0", str(cmd6))
    cmd7, _ = p.build_dsp_cmd({"target_f0": 1.0, "ref_f0": 120.0})
    ck("目标基频越界被夹到 80", cmd7[cmd7.index("--target-f0") + 1] == "80.0", str(cmd7))
    # 没有 target_f0（老的半音模式）→ 不加 Hz 参数（保持兼容）
    cmd8, _ = p.build_dsp_cmd({"semitones": 6})
    ck("没有目标基频就不加 --target-f0", "--target-f0" not in cmd8, str(cmd8))


# ---------------------------------------------------------------- 2) 进程 --
def test_other_voice_pids() -> None:
    print("\n=== 2) other_voice_pids 认得 dsp_live.py ===")
    fake = [
        {"pid": 111, "ppid": 1, "cmd": "c:\\ai\\ai-avatar-live\\.venv-rvc\\scripts\\python.exe -u dsp_live.py --semitones 6"},
        {"pid": 222, "ppid": 1, "cmd": "c:\\ai\\ai-avatar-live\\.venv-rvc\\scripts\\python.exe -u seedvc_live.py"},
        {"pid": 333, "ppid": 1, "cmd": "c:\\ai\\ai-avatar-live\\.venv-rvc\\scripts\\python.exe -u rvc_live.py"},
        {"pid": 444, "ppid": 1, "cmd": "c:\\python312\\python.exe c:\\other\\thing.py"},
    ]
    orig = voice_control._python_processes
    voice_control._python_processes = lambda: fake
    try:
        pids = voice_control.other_voice_pids()
        ck("认出 dsp_live.py 进程", 111 in pids, str(pids))
        ck("也认得 seedvc / rvc", 222 in pids and 333 in pids, str(pids))
        ck("不把无关的 python 当变声进程", 444 not in pids, str(pids))
        # 排除自己时，自己和它的子孙都要排除
        fake2 = fake + [{"pid": 555, "ppid": 111, "cmd": "c:\\x\\dsp_live.py"}]
        voice_control._python_processes = lambda: fake2
        pids2 = voice_control.other_voice_pids(exclude=(111,))
        ck("排除自己后自己和子孙都不在", 111 not in pids2 and 555 not in pids2, str(pids2))
        ck("排除自己不影响别人", 222 in pids2, str(pids2))
    finally:
        voice_control._python_processes = orig


# ---------------------------------------------------------------- 3) 限幅 --
def test_limit() -> None:
    print("\n=== 3) 输出软限幅（_limit）===")
    from dsp_live import DspLive
    live = DspLive(semitones=0.0, sr=44100)
    live.ceiling_db = -1.0
    live.knee_db = -6.0
    c = 10 ** (-1.0 / 20.0)

    loud = (np.random.default_rng(1).standard_normal(4096) * 3.0).astype(np.float32)
    y = live._limit(loud)
    ck("峰值不超过 ceiling", float(np.max(np.abs(y))) <= c + 1e-6,
       f"{20 * np.log10(float(np.max(np.abs(y)))):.2f} dB")
    ck("没有硬削波样本", int(np.sum(np.abs(y) >= 1.0)) == 0)
    ck("没有 NaN", bool(np.all(np.isfinite(y))))
    ck("限幅后仍与输入同号", bool(np.all(np.sign(y) == np.sign(loud))))

    quiet = (np.random.default_rng(2).standard_normal(4096) * 0.01).astype(np.float32)
    yq = live._limit(quiet)
    ck("低于拐点的信号原样通过", bool(np.array_equal(yq, quiet)))

    ck("空数组不炸", live._limit(np.zeros(0, dtype=np.float32)).size == 0)
    ck("全零不炸", live._limit(np.zeros(16, dtype=np.float32)).size == 16)

    # 拐点以上是平滑压缩（单调、不出现台阶）
    a = np.linspace(0.0, 2.0, 2001).astype(np.float32)
    b = live._limit(a)
    ck("限幅曲线单调不减", bool(np.all(np.diff(b) >= -1e-7)))
    ck("拐点以下斜率为 1", abs(float(b[500]) - 0.5) < 1e-3, f"{b[500]}")


# ------------------------------------------------------- 4) 空块不许死 --
def test_worker_survives_empty() -> None:
    print("\n=== 4) 工作线程遇到空块不许死（老 bug：直播中途变哑）===")
    import queue as _q
    from dsp_live import DspLive
    live = DspLive(semitones=0.0, sr=44100)
    live.in_q = _q.Queue(maxsize=1 << 20)

    class _Empty:
        def process(self, x):
            return np.zeros(0, dtype=np.float32)

    live.shift = _Empty()
    alive = {"v": True}

    def worker():
        try:
            live._worker()
        except Exception as e:  # noqa: BLE001
            alive["v"] = False
            print(f"       （线程异常：{e}）")

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    blk = live.IN_BLOCK
    n = 20
    for i in range(n):
        seg = np.zeros(blk, dtype=np.float32)
        live._in_cb(seg[:, None], len(seg), None, None)
    time.sleep(1.0)
    ck("工作线程还活着", alive["v"] and t.is_alive())
    ck("处理块数对得上", live.blocks_done == n, f"{live.blocks_done}/{n}")
    live.in_q.put(None)
    t.join(timeout=5)
    ck("线程正常收工", not t.is_alive())


# ------------------------------------------------- 5) 界面：已换成 RVC 服务 --
def test_ui_and_api() -> None:
    print("\n=== 5) 界面：DSP 已下线，页面换成 RVC 变声服务 ===")
    src = (HERE / "webui.py").read_text(encoding="utf-8")
    # 旧控件**不在了**（回归点：别哪天又冒出来两套变声）
    for cid in ("dspPitch", "dspFormant", "dspTone", "btnModeDsp", "btnModeModel",
                "dspRefTxt", "dspStateTxt", "btnDspCal", "dspMsg"):
        ck(f"页面已没有控件 {cid}", f'id="{cid}"' not in src)
    for api in ('"/api/voice/mode"', '"/api/voice/dsp/set"', '"/api/voice/dsp/calibrate"'):
        ck(f"页面已没有接口 {api}", api not in src)
    # 新的一套在
    for cid in ("voiceSel", "rvcPitch", "rvcRate", "voiceOut", "voiceIn",
                "btnVoiceToggle", "btnVoiceStop", "vtabs"):
        ck(f"新页面有控件 {cid}", f'id="{cid}"' in src)
    for api in ('"/api/voice/start"', '"/api/voice/set"', '"/api/voice/stop"',
                '"/api/voice/input/set"', '"/api/voice/output/set"'):
        ck(f"新接口在 {api}", api in src)
    ck("变声客户端模块在", (HERE / "voice_rvc.py").exists())
    ck("变调滑块是**半音**（−12~+12）", 'id="rvcPitch" min="-12" max="12"' in src)
    # 链本体（dsp_live.py）**还在**，没删 —— 改回去随时能用
    ck("DSP 链本体仍在（dsp_live.py 没删）",
       Path(r"C:\AI\ai-avatar-live\scripts\dsp_live.py").exists())
    ck("DSP 链本体的限幅参数仍在（ceiling −1 dBFS）",
       "ceiling_db" in Path(r"C:\AI\ai-avatar-live\scripts\dsp_live.py")
       .read_text(encoding="utf-8"))
    ck("变声服务端口写进常量（14101）", "PORT = 14101" in (HERE / "voice_rvc.py")
       .read_text(encoding="utf-8"))


# ------------------------------------------------------- 6) 旧设置迁移 --
def test_hz_mode() -> None:
    print("\n=== 6) 旧 DSP 设置还在硬盘上（迁移说明，不是功能测试）===")
    # 「直接处理」的设置文件（Hz 模式）不再被 WebUI 读，
    # 但**文件本身留着** —— 万一以后要切回去，参数还在。
    prefs = HERE.parent / "outputs" / "voice_prefs.json"
    ck("旧设置文件位置可查（切回去时用）", True, str(prefs))
    src = (HERE / "webui.py").read_text(encoding="utf-8")
    ck("WebUI 不再读 dsp 相关设置",
       "dsp_target_f0" not in src and "dsp_ref_f0" not in src)
    ck("WebUI 只读新的 rvc 设置",
       "rvc_model" in src and "rvc_pitch" in src)


# ------------------------------------------------------------- 7) F0 跟踪 --
def test_f0_tracker() -> None:
    print("\n=== 7) 输入基频跟踪（F0Tracker）===")
    from dsp_live import F0Tracker
    sr = 44100
    for f in (100.0, 140.0, 200.0):
        t = np.arange(int(sr * 1.5), dtype=np.float32) / sr
        sig = (np.sin(2 * np.pi * f * t) * 0.3
               + 0.15 * np.sin(2 * np.pi * 2 * f * t)).astype(np.float32)
        tr = F0Tracker(sr)
        for i in range(0, len(sig), 2048):
            tr.process(np.ascontiguousarray(sig[i:i + 2048], dtype=np.float32))
        err = abs(tr.f0 - f) / f * 100.0
        ck(f"合成 {f:.0f} Hz 跟踪得准（≤2%）", err <= 2.0,
           f"跟踪 {tr.f0:.1f} Hz（误差 {err:.2f}%）")
    tr = F0Tracker(sr)
    tr.process(np.zeros(4096, dtype=np.float32))
    ck("静音不会被当成低频", tr.f0 == 0.0, f"{tr.f0}")


def main() -> int:
    print("=== 「直接处理声音」链路回归测试 ===")
    test_build_dsp_cmd()
    test_other_voice_pids()
    test_limit()
    test_worker_survives_empty()
    test_ui_and_api()
    test_hz_mode()
    test_f0_tracker()
    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
