"""停掉 live-faceswap Web 控制台及其拉起的子进程（换脸管线 / 虚拟摄像头推流）。

用 Python 而不是批处理里手写 taskkill，是因为要把**进程树**停干净：
控制台 → faceswap.py → 摄像头占用，必须一起释放，否则下一次启动会报「摄像头被占用」。

除了 PID 文件，还会**扫一遍**本项目下的残留进程（webui.py / faceswap.py / vcam_pusher.py），
把之前崩掉或被强杀留下的孤儿也清掉。

用法：
    python scripts\\stop_webui.py
"""

from __future__ import annotations

import os
import subprocess

# 起子进程时的「不要窗口」标志（Windows）：powershell / taskkill 都是控制台程序，
# 不加会在桌面弹终端窗口（2026-12-14 修）。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PID_FILE = ROOT / "logs" / "webui.pid"
SELF = os.getpid()

WATCH = ("webui.py", "faceswap.py", "vcam_pusher.py", "vcam_loopback.py")


def _ancestor_pids() -> set[int]:
    """当前进程的所有祖先 pid。

    为什么必须排除：残留清扫用的是 taskkill /T（连子孙一起杀），
    而**调用本脚本的那个 shell 就是本进程的祖先**。
    2026-12-13 实测踩过：只要某条命令行的正文里同时出现 "live-faceswap" 和
    "faceswap.py"（比如一条排查用的正则），旧逻辑就把它当成残留进程 →
    taskkill /T 把自己的 shell 一起杀了（表现为输出整段消失、退出码 1）。
    """
    out: set[int] = set()
    pid = os.getpid()
    for _ in range(24):
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\").ParentProcessId"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            # ⚠ 必须 errors="replace"：PowerShell / taskkill 的输出是**本地代码页（GBK）**，
            #   而 text=True 默认按 UTF-8 解 → 遇到中文就抛 UnicodeDecodeError。
            #   那个异常是 ValueError 的子类 → 被下面 except (OSError, ValueError) 抓住 →
            #   报成「webui.pid 用不了」，害得以为 pid 文件坏了，其实服务好好的没被停掉。
            errors="replace", check=False,
            # 无窗口标志：powershell 是控制台程序（2026-12-14 修）
            creationflags=_NO_WINDOW,
        )
        raw = (r.stdout or "").strip()
        try:
            parent = int(raw)
        except ValueError:
            break
        if parent <= 0 or parent in out:
            break
        out.add(parent)
        pid = parent
    return out


def _is_ours(cmd: str) -> bool:
    """只认「真的在跑本项目脚本」的进程。

    原来只要命令行里出现 "live-faceswap" 和其中一个脚本名就算 → 太宽了，
    任何顺口提到这些名字的进程（编辑器、AI 助手、排查命令）都会被 taskkill 掉。
    现在要求出现**完整路径** live-faceswap\\scripts\\<脚本名>。
    """
    low = cmd.lower().replace("/", "\\")
    return any(f"live-faceswap\\scripts\\{name}" in low for name in WATCH)


def kill_tree(pid: int) -> bool:
    if os.name == "nt":
        r = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # 同上：taskkill 的中文输出是 GBK → 必须宽松解码，否则抛 UnicodeDecodeError
            errors="replace",
            check=False,
            # 无窗口标志：taskkill 是控制台程序（2026-12-14 修）
            creationflags=_NO_WINDOW,
        )
        return r.returncode == 0
    try:
        import signal

        os.kill(pid, signal.SIGTERM)
        return True
    except OSError:
        return False


def find_orphans() -> list[tuple[int, str]]:
    """找本项目相关的残留进程（排除自己和自己的所有祖先）。"""
    out: list[tuple[int, str]] = []
    if os.name == "nt":
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            errors="replace", check=False,
            # 无窗口标志：powershell 是控制台程序（2026-12-14 修）
            creationflags=_NO_WINDOW,
        )
        raw = (r.stdout or "").strip()
        if not raw:
            return out
        import json

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return out
        if isinstance(data, dict):
            data = [data]
        protected = _ancestor_pids() | {SELF}
        for item in data:
            pid = int(item.get("ProcessId", 0))
            cmd = item.get("CommandLine") or ""
            if pid in (0,) or pid in protected:
                continue
            # 只认「完整路径指向本项目脚本」的进程（见 _is_ours 的说明）
            if _is_ours(cmd):
                out.append((pid, cmd))
    return out


def main() -> int:
    killed = []
    if PID_FILE.exists():
        pid = 0
        try:
            # 宽松读：这个文件可能正被服务写（以前直接 read_text 会读到半截乱码，
            # 实测报 UnicodeDecodeError → 以为「内容不对」→ 服务根本没被停掉）
            raw = PID_FILE.read_bytes().decode("ascii", "ignore").strip()
            pid = int(raw)
        except (OSError, ValueError) as e:
            # 说清楚到底怎么了（原来只写「内容不对」，查起来很痛苦）
            try:
                shown = PID_FILE.read_bytes()[:80]
            except OSError:
                shown = b"<unreadable>"
            print(f"[stop] webui.pid 用不了（{type(e).__name__}: {e}），内容={shown!r}，改用扫残留进程")
        else:
            # ⚠ 杀进程放在**读 pid 的 try 之外**：以前 kill 阶段的异常会被
            #   上面那个 except 抓住 → 报成「pid 文件坏了」，其实 pid 好好的、
            #   服务也没被停掉 → 白折腾一圈。
            if pid and pid != SELF:
                if kill_tree(pid):
                    killed.append((pid, "pid file"))
                else:
                    print(f"[stop] 进程 {pid} 已经不在了")
        PID_FILE.unlink(missing_ok=True)

    for pid, cmd in find_orphans():
        if kill_tree(pid):
            killed.append((pid, cmd))

    if killed:
        for pid, src in killed:
            print(f"[stop] 已停掉 pid {pid}（{src}）")
    else:
        print("[stop] 没有在跑的控制台/管线")
    return 0


if __name__ == "__main__":
    sys.exit(main())
