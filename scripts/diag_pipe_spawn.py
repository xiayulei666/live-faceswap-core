"""隔离实验：复现 webui.py 里 start_pipe 的拉起方式，看子进程到底能不能把日志写出来。

要回答的问题：WebUI 拉起的 faceswap.py 子进程**秒退且日志一个字都不写**，
而同样一条命令在命令行跑完全正常。

怀疑点：start_pipe 里 `log = open(PIPE_LOG, "ab", buffering=0)` 是个局部变量，
函数返回后就被 GC 关闭了 —— 子进程继承到的句柄是不是失效了。

用法：
    python scripts\\diag_pipe_spawn.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "logs" / "diag_spawn.log"

if LOG.exists():
    LOG.unlink()

cmd = [
    str(PY), str(ROOT / "scripts" / "faceswap.py"),
    "--source", str(ROOT / "assets" / "source_face_front.jpg"),
    "--input", "camera:0",
    "--mode", "preview",
    "--seconds", "0", "--max-frames", "20",
    "--width", "1280", "--height", "720",
    "--backend", "msmf", "--display", "1280x720",
    "--mjpeg-port", "13009",
    "--no-preview",
]

print(f"[diag] 日志初始大小 = {LOG.stat().st_size if LOG.exists() else 0}")
log = open(LOG, "ab", buffering=0)      # ← 和 webui.py 里一样的写法
proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
print(f"[diag] 子进程 pid = {proc.pid}")
del log                                 # ← 故意不保留引用（模拟函数返回后的 GC）
print("[diag] 已释放 log 引用，等 8 秒看子进程活没活、日志长没长")
for i in range(8):
    time.sleep(1)
    size = LOG.stat().st_size if LOG.exists() else 0
    print(f"  t+{i+1}s  日志={size}B  子进程退出码={proc.poll()}")
    if proc.poll() is not None:
        break
print(f"[diag] 最终日志大小 = {LOG.stat().st_size if LOG.exists() else 0}B")
if LOG.exists():
    txt = LOG.read_bytes()[-600:]
    try:
        print("[diag] 日志尾部:\n" + txt.decode("utf-8", "replace"))
    except Exception:
        print("[diag] 日志尾部(原始):", txt)
try:
    proc.terminate()
except Exception:
    pass
