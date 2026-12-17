"""**通话期间**监视 QQ 的视频采集：谁在拉帧、拉的是不是虚拟摄像头。

为什么要专门盯「通话期间」：
  之前只在空闲时测过，QQ 的 video_capture 进程会加载 obs 虚拟摄像头驱动
  （说明设备确实被打开过），但 CPU 恒为 0% → 设备开着、帧没到。
  而同款 Chromium 采集栈（cdp_cam_capture.py）却能拿到完整画面。
  → 差别只能出现在**通话真正开始的那几十秒**，空闲时测不出来。

本脚本盯三件事：
  1) 每个 QQ.exe 进程的 CPU 占用（%），看谁在动
  2) 每个进程是否加载了 obs-virtualcam-module64.dll（= 真打开了虚拟摄像头）
  3) 每个进程是否加载了 ffmpeg.dll / AVSDKPlugin.dll（= 走了 QQ 自家媒体栈）

用法：
    python scripts\\qq_call_watch.py --seconds 180
    python scripts\\qq_call_watch.py --seconds 300 --out outputs\\diag\\qq_watch.log

停止：Ctrl+C
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import psutil  # type: ignore

ROOT = Path(__file__).resolve().parent.parent

WATCH_MODULES = {
    "obs-virtualcam-module64.dll": "OBS虚拟摄像头驱动",
    "ffmpeg.dll": "QQ自带ffmpeg",
    "AVSDKPlugin.dll": "QQ音视频SDK",
    "liteav.dll": "liteav",
}


def qq_pids() -> list[int]:
    out = []
    for p in psutil.process_iter(["pid", "name"]):
        try:
            if (p.info["name"] or "").lower() == "qq.exe":
                out.append(p.info["pid"])
        except Exception:
            continue
    return sorted(out)


def proc_info(pid: int, prev_cpu: dict, prev_time: float) -> tuple[dict, dict]:
    """返回 (本轮信息, 新 CPU 计数器)。"""
    info = {"pid": pid, "cpu_pct": 0.0, "mods": [], "cmd": ""}
    try:
        p = psutil.Process(pid)
        with p.oneshot():
            info["cmd"] = (p.cmdline() or [])
            for m in p.memory_maps():
                name = Path(m.path).name.lower()
                if name in WATCH_MODULES:
                    info["mods"].append(name)
            times = p.cpu_times()
            cur = times.user + times.system
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
        return info, prev_cpu
    if pid in prev_cpu:
        dt = time.time() - prev_time
        if dt > 0:
            info["cpu_pct"] = (cur - prev_cpu[pid]) / dt * 100.0
    prev_cpu[pid] = cur
    return info, prev_cpu


def brief_cmd(cmd: list[str]) -> str:
    s = " ".join(cmd)
    for key, tag in (("--utility-sub-type=", "util:"), ("--type=", "type:")):
        if key in s:
            i = s.index(key) + len(key)
            j = s.find(" ", i)
            return s[i:j if j > 0 else len(s)]
    return "main"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "diag" / "qq_call_watch.log"))
    args = ap.parse_args()

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    f = outp.open("w", encoding="utf-8")

    def log(line: str) -> None:
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()

    log(f"=== QQ 通话采集监视 开始 {time.strftime('%H:%M:%S')} / {args.seconds:.0f}s ===")
    log("（每秒一行；cpu_pct 为该进程占整机 CPU 的瞬时百分比）")

    prev_cpu: dict = {}
    t0 = time.time()
    last = time.time()
    hist: list[dict] = []
    while time.time() - t0 < args.seconds:
        now = time.time()
        parts = []
        for pid in qq_pids():
            info, prev_cpu = proc_info(pid, prev_cpu, last)
            hist.append({"t": now - t0, "pid": pid, "cpu": info["cpu_pct"], "mods": info["mods"]})
            if info["cpu_pct"] >= 0.5 or info["mods"]:
                parts.append(f"pid{pid}[{brief_cmd(info['cmd'])}] "
                             f"cpu={info['cpu_pct']:.1f}% "
                             f"{'+'.join(info['mods']) if info['mods'] else ''}")
        last = now
        if parts:
            log(f"[{time.strftime('%H:%M:%S')}] " + " | ".join(parts))
        time.sleep(args.interval)

    log("=== 结束 ===")
    log("各进程 60% 时间内累计 CPU（按峰值排序）:")
    agg: dict = {}
    for h in hist:
        a = agg.setdefault(h["pid"], {"cpu": 0.0, "max": 0.0, "mods": set()})
        a["cpu"] += h["cpu"]
        a["max"] = max(a["max"], h["cpu"])
        a["mods"].update(h["mods"])
    for pid, a in sorted(agg.items(), key=lambda kv: -kv[1]["cpu"]):
        log(f"  pid{pid}: 累计 {a['cpu']:.1f}%  峰值 {a['max']:.1f}%  模块 {','.join(sorted(a['mods'])) or '-'}")
    f.close()
    with open(str(outp) + ".json", "w", encoding="utf-8") as jf:
        json.dump(hist, jf, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
