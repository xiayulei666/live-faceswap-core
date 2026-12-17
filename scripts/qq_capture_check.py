"""QQ 视频通话「对方看不到画面」的一键自检 / 修复脚本。

—— 背景与已验证事实（2026-12-14）——

设备侧（我们的换脸链路）已彻底排除：
  * 用**与 QQ 完全相同的采集栈**（本机 Chromium = QQ 的 Electron 同款
    Media Foundation 路径）逐个试开设备：
      - "OBS Virtual Camera (Windows 虚拟摄像头)" → 1280x720@30，有画面（mean≈87）
      - "OBS Virtual Camera"                       → 1280x720@30，有画面（mean≈87）
    四种分辨率约束（1280x720 / 640x480 / 1920x1080 / 640x360）全部能出画面。
  * ffmpeg dshow 直读 OBS Virtual Camera → 1280x720 NV12 一帧，内容是换脸后的脸。
  * 设备回路（13007）两帧 md5 不同 → 在持续更新，不是冻结的旧帧。
  * OBS VC 只支持 1280x720@30（nv12 / yuv420p / yuyv422 三种像素格式）。

QQ 侧的实测现象：
  * QQ 的 `video_capture.mojom.VideoCaptureService` 进程**加载了**
    `obs-virtualcam-module64.dll` → 说明它**确实打开过** OBS Virtual Camera；
  * 但 20 秒内该进程 CPU 只涨 0.047s ≈ 0 → **设备开着，却一帧都没在拉**；
  * QQ 下拉里有两个同名的 `OBS Virtual Camera`（一条是 MF 枚举的
    「Windows 虚拟摄像头」实例，一条是 dshow 实例），选错/没生效都会黑屏；
  * **已知坑**：QQ 通话中直接切摄像头会崩、切完必须**完全退出 QQ 重开**才生效
    （本项目 README 里早就有这条记录）。
  * 另一个候选原因：真实摄像头 `Web Camera` 被换脸管线**独占**
    （第二个程序打开会报 NotReadableError: Device in use）；如果 QQ 实际
    仍在用 Web Camera（切换没生效），表现就是「对方黑屏、本地不报错」。

—— 判据（用 QQ 自己进程的数字，不靠猜）——
  真的在采集 = video_capture 进程 CPU 持续上涨（>1%/s）且加载了 obs 模块。
  开着设备但不拉帧 = 加载了 obs 模块但 CPU ≈ 0  ← 当前就是这个状态。

用法：
    python scripts\\qq_capture_check.py              # 只检查当前状态（不动通话）
    python scripts\\qq_capture_check.py --watch 30   # 连续采样 30 秒
    python scripts\\qq_capture_check.py --restart    # 完全退出并重开 QQ，再检查
                                                       # （会断掉当前通话，慎用）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

PS = "powershell"
QQ_EXE = r"C:\Program Files\Tencent\QQNT\QQ.exe"


def ps(cmd: str) -> str:
    r = subprocess.run([PS, "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return (r.stdout or "").strip()


def ps_json(cmd: str):
    """执行一段 PS 并把输出解析成 JSON。

    注意：PS 里用 @(...) 包一层，保证单值也输出成数组（否则 json.loads 出来
    是个标量，后面 for 遍历会炸 —— 这个坑踩过一次）。
    """
    out = ps(f"@({cmd}) | ConvertTo-Json -Compress")
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    if data is None:
        return []
    if not isinstance(data, list):
        data = [data]
    return data


def video_capture_pids() -> list[int]:
    rows = ps_json(
        "Get-CimInstance Win32_Process -Filter \"Name='QQ.exe'\" | "
        "Where-Object { $_.CommandLine -match 'video_capture' } | "
        "ForEach-Object { $_.ProcessId }"
    )
    return [int(str(r).strip()) for r in rows if str(r).strip().isdigit()]


def cpu_of(pid: int) -> float:
    rows = ps_json(f"try {{ (Get-Process -Id {pid} -ErrorAction Stop).CPU }} catch {{ 0 }}")
    try:
        return float(str(rows[0]).strip())
    except Exception:
        return 0.0


def obs_module(pid: int) -> bool:
    rows = ps_json(
        f"try {{ (Get-Process -Id {pid} -ErrorAction Stop).Modules | "
        "Where-Object { $_.ModuleName -match 'obs-virtualcam' } | "
        "ForEach-Object { $_.ModuleName } } catch { }"
    )
    return any("obs-virtualcam" in str(r) for r in rows)


def sample(seconds: float = 10.0) -> list[dict]:
    pids = video_capture_pids()
    if not pids:
        return []
    before = {p: cpu_of(p) for p in pids}
    t0 = time.time()
    time.sleep(seconds)
    dt = max(time.time() - t0, 1e-6)
    out = []
    for p in pids:
        after = cpu_of(p)
        out.append({
            "pid": p,
            "cpu_pct_per_s": round((after - before[p]) / dt * 100, 2),
            "obs_module": obs_module(p),
        })
    return out


def verdict(rows: list[dict]) -> tuple[str, str]:
    if not rows:
        return "未知", "没找到 QQ 的 video_capture 进程（QQ 可能没开，或版本变了）"
    for r in rows:
        if r["obs_module"] and r["cpu_pct_per_s"] > 1.0:
            return ("正在采集",
                    f"pid={r['pid']} CPU {r['cpu_pct_per_s']}%/s 且已加载 obs 模块 → "
                    "QQ 真的在从虚拟摄像头取帧")
        if r["obs_module"] and r["cpu_pct_per_s"] <= 1.0:
            return ("开着设备但不拉帧",
                    f"pid={r['pid']} 已加载 obs 模块但 CPU 只有 "
                    f"{r['cpu_pct_per_s']}%/s → 设备开着、收不到帧（黑屏根因）")
    return ("未打开虚拟摄像头",
            "QQ 的采集进程没加载 obs 模块 → 它根本没在用 OBS Virtual Camera")


def qq_running() -> bool:
    out = ps("(Get-Process QQ -ErrorAction SilentlyContinue | Measure-Object).Count")
    try:
        return int(out.strip() or "0") > 0
    except ValueError:
        return False


def real_camera_busy() -> tuple[bool, str]:
    """真实摄像头（Web Camera）现在**能不能被第二个程序打开**。

    为什么加这个（2026-12-16）
    --------------------------
    paul 实测：「在 QQ 聊天的时候，不能开启变脸（点了开启有了响应但是一会儿就没了，
    还是摄像头原本的样子）」。

    机制：QQ 视频通话会打开**同一个真实摄像头**（Web Camera）→
    换脸管线的 grabFrame 失败 → 读不到帧 → 旧代码直接退出 →
    看门狗重拉 5 次失败就放弃 → 换脸状态消失、画面退回直通原摄像头。

    2026-12-16 起管线改成「读不到帧不死掉，等摄像头放回来自动恢复」，
    所以现在这个检测的意义是：**告诉你现在摄像头在谁手里**。
    实测（diag_cam_exclusive.py）：本机摄像头**支持共享**（两个 MSMF 能同时开），
    但 MSMF 与 DSHOW 互斥 → 所以判据是「第二个程序还能不能开到画面」。
    """
    try:
        import cv2
    except ImportError:
        return False, "（本解释器没有 cv2，跳过摄像头占用检测）"
    for api, name in ((cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")):
        cap = cv2.VideoCapture(0, api)
        if not cap.isOpened():
            cap.release()
            continue
        ok = False
        t0 = time.time()
        while time.time() - t0 < 2.0:
            ret, frame = cap.read()
            if ret and frame is not None:
                ok = True
                break
        cap.release()
        if ok:
            return False, "真实摄像头现在可以被第二个程序打开（没被独占）"
    return True, "真实摄像头**打不开**（被别的程序占着 → 多半是 QQ 视频通话）"


def restart_qq() -> bool:
    print("→ 正在完全退出 QQ（含所有子进程）…")
    ps("Get-Process QQ -ErrorAction SilentlyContinue | Stop-Process -Force")
    time.sleep(3.0)
    if qq_running():
        ps("Get-Process QQ -ErrorAction SilentlyContinue | Stop-Process -Force")
        time.sleep(2.0)
    print("→ 正在重新启动 QQ…")
    subprocess.Popen([QQ_EXE], cwd=os.path.dirname(QQ_EXE))
    time.sleep(12.0)
    return qq_running()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=float, default=0.0,
                    help="连续采样多少秒（默认只采一次 10 秒）")
    ap.add_argument("--restart", action="store_true",
                    help="完全退出并重开 QQ（会断掉当前通话）")
    args = ap.parse_args()

    if args.restart:
        if not restart_qq():
            print("✗ QQ 没起来", file=sys.stderr)
            return 2
        print("✓ QQ 已重启\n")
        time.sleep(5.0)

    print("=== QQ 视频采集自检 ===")
    if args.watch > 0:
        deadline = time.time() + args.watch
        while time.time() < deadline:
            rows = sample(3.0)
            v, why = verdict(rows)
            print(f"[{time.strftime('%H:%M:%S')}] {v} | {why}", flush=True)
            time.sleep(2.0)
        rows = sample(8.0)
    else:
        rows = sample(10.0)

    v, why = verdict(rows)
    print(f"\n结论：{v}")
    print(f"依据：{why}")

    busy, busy_why = real_camera_busy()
    print(f"\n真实摄像头占用：{'⚠ 被占用' if busy else '✅ 空闲'}")
    print(f"  {busy_why}")
    if busy:
        print("  → 如果你的换脸管线正在跑，它会**等**摄像头放回来后自动恢复"
              "（2026-12-16 起的行为）；不用重启。")
        print("  → 但画面会停在最后一帧 → 想让 QQ 看到**换脸后**的画面，"
              "QQ 里必须选 OBS Virtual Camera。")

    print("\n补充判读：")
    print("  · 结论是「正在采集」→ 画面链路通；如果对方仍黑屏，问题在 QQ 的推流/编码，"
          "换个 app（微信/钉钉）交叉验证。")
    print("  · 结论是「开着设备但不拉帧」或「未打开虚拟摄像头」→ "
          "在 QQ 设置里重新选一次 OBS Virtual Camera，然后**完全退出 QQ 再重开**"
          "（通话中切设备不生效是 QQ 的已知行为）。")
    print("  · 下拉里有两条同名的 OBS Virtual Camera：一条是 MF 枚举的"
          "「Windows 虚拟摄像头」实例，一条是 dshow 实例；"
          "两条本机都实测能出画面，选错也会黑屏。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
