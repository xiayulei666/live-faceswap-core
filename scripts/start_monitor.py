#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Start voice_monitor.py with an exact argument list.

Why: `Start-Process -ArgumentList` splits on spaces, and the device name
"Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)" contains spaces -> the
child sees "Out", "B1", "(VB-Audio..." as separate args and dies.
subprocess with a list passes the argument verbatim.

Usage:
  python scripts\\start_monitor.py
  python scripts\\start_monitor.py --device "Voicemeeter Out B1 (...)" --port 13006
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PY = r"C:\AI\ai-avatar-live\.venv-rvc\Scripts\python.exe"
SCRIPT = r"C:\AI\live-faceswap\scripts\voice_monitor.py"
LOG = r"C:\AI\live-faceswap\logs\webui_voice_monitor.log"
ERR = r"C:\AI\live-faceswap\logs\webui_voice_monitor.err"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)")
    ap.add_argument("--port", type=int, default=13006)
    args = ap.parse_args()

    cmd = [PY, "-u", SCRIPT, "--device", args.device, "--port", str(args.port)]
    Path(LOG).parent.mkdir(parents=True, exist_ok=True)
    out = open(LOG, "wb", buffering=0)
    err = open(ERR, "wb", buffering=0)
    p = subprocess.Popen(cmd, stdout=out, stderr=err,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    print("monitor pid=%d device=%r port=%d" % (p.pid, args.device, args.port))
    print("cmd: %s" % " ".join(cmd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
