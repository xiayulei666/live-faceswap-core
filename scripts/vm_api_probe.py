"""探测 VoicemeeterRemote64.dll 的参数顺序（每个组合单独进程试，崩了不影响别的）。

背景：官方头文件里 VmApi_* 和 VBVMR_* 的参数顺序不一样，
直接猜会 access violation（整个进程挂掉）。
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

DLL = r"C:\Program Files (x86)\VB\Voicemeeter\VoicemeeterRemote64.dll"

CHILD = r'''
import ctypes, json, sys
DLL = r"{dll}"
d = ctypes.CDLL(DLL)
d.VBVMR_Login.argtypes = [ctypes.POINTER(ctypes.c_int)]
d.VBVMR_GetParameterFloat.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
d.VBVMR_GetParameterStringA.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
v = ctypes.c_int(0)
if d.VBVMR_Login(ctypes.byref(v)) != 0:
    print(json.dumps({{"ok": False, "err": "login"}})); raise SystemExit(0)
mode, a, b = {mode!r}, {a!r}, {b!r}
try:
    if mode == "str":
        buf = ctypes.create_string_buffer(256)
        r = d.VBVMR_GetParameterStringA(a, b, buf, 256)
        print(json.dumps({{"ok": True, "ret": r, "val": buf.value.decode("latin1","replace")}}))
    else:
        f = ctypes.c_float(0.0)
        r = d.VBVMR_GetParameterFloat(a, b, ctypes.byref(f))
        print(json.dumps({{"ok": True, "ret": r, "val": f.value}}))
except Exception as e:
    print(json.dumps({{"ok": False, "err": str(e)}}))
'''


def trial(mode: str, a: int, b: int) -> str:
    code = CHILD.format(dll=DLL, mode=mode, a=a, b=b)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=30)
    out = (p.stdout or "").strip().splitlines()
    if not out:
        return f"CRASH/无输出 rc={p.returncode}"
    try:
        d = json.loads(out[-1])
    except json.JSONDecodeError:
        return f"CRASH/非JSON rc={p.returncode} {out[-1][:120]}"
    if d.get("ok"):
        return f"ok ret={d.get('ret')} val={d.get('val')!r}"
    return f"ERR {d.get('err')}"


if __name__ == "__main__":
    print("== GetParameterStringA ==")
    for a, b in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (0, 2), (3, 0)]:
        print(f"  (a={a}, b={b}) -> {trial('str', a, b)}")
    print("== GetParameterFloat ==")
    for a, b in [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (2, 0), (0, 8)]:
        print(f"  (a={a}, b={b}) -> {trial('flt', a, b)}")
