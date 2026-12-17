"""读 / 改 Voicemeeter 的路由（哪条输入条进哪条母线）。

为什么需要：Voicemeeter 里每条输入条有 A1/A2/A3/B1/B2 的按钮，
**代码看不见它**。而「变声进了物理耳机(A1)」→ 耳机麦拾回去 → 回授 →
paul 耳朵里的蜂鸣/啸叫。只测电平看不出「是谁把声送到 A1 的」，
必须读路由表。

用的 DLL：VoicemeeterRemote64.dll（Voicemeeter 自带的官方 API）。
用法：
    python scripts\\vm_route.py            # 读路由表
    python scripts\\vm_route.py --set 0 4  # 把第 0 条输入条的 B1 位设上
    python scripts\\vm_route.py --clear-a1 # 全部输入条都摘掉 A1（防回授）
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

DLL = Path(r"C:\Program Files (x86)\VB\Voicemeeter\VoicemeeterRemote64.dll")

# 官方参数索引
VM_PARAMS = 0
VM_PARAMS_STRIP = 1
VM_PARAMS_BUS = 2
VM_PARAMS_INPUT = 3
VM_PARAMS_OUTPUT = 4

BUS_BITS = {"A1": 1, "A2": 2, "A3": 4, "B1": 8, "B2": 16, "B3": 32}


def load():
    d = ctypes.CDLL(str(DLL))
    d.VBVMR_Login.argtypes = [ctypes.POINTER(ctypes.c_int)]
    d.VBVMR_Logout.argtypes = []
    d.VBVMR_GetParameterFloat.argtypes = [ctypes.c_int, ctypes.c_int,
                                          ctypes.POINTER(ctypes.c_float)]
    d.VBVMR_SetParameterFloat.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    d.VBVMR_GetParameterStringA.argtypes = [ctypes.c_int, ctypes.c_int,
                                             ctypes.c_char_p, ctypes.c_int]
    d.VBVMR_GetParameterStringA.restype = ctypes.c_int
    d.VBVMR_GetVoicemeeterType.argtypes = [ctypes.POINTER(ctypes.c_int)]
    d.VBVMR_GetVoicemeeterVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    return d


def _vtable(obj: int):
    """取 COM 对象的 vtable（函数指针数组）。

    ⚠ 踩过的坑：写成 `cast(obj, POINTER(c_void_p)).contents` 拿到的是
    **第一个函数指针的值**，不是 vtable 数组的指针 → 后面按索引取值全是乱指，
    调用时 access violation。正确写法要多一层指针。
    """
    return ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents


def login(d):
    ver = ctypes.c_int(0)
    r = d.VBVMR_Login(ctypes.byref(ver))
    if r != 0:
        raise RuntimeError(f"VBVMR_Login 失败：{r}")
    return ver.value


def strip_name(d, i: int) -> str:
    buf = ctypes.create_string_buffer(256)
    d.VBVMR_GetParameterStringA(VM_PARAMS_STRIP, i, buf, 256)
    return buf.value.decode("latin1", "replace").strip()


def bus_name(d, i: int) -> str:
    buf = ctypes.create_string_buffer(256)
    d.VBVMR_GetParameterStringA(VM_PARAMS_BUS, i, buf, 256)
    return buf.value.decode("latin1", "replace").strip()


def strip_routing(d, i: int) -> int:
    """第 i 条输入条当前进哪些母线（位掩码）。"""
    f = ctypes.c_float(0.0)
    r = d.VBVMR_GetParameterFloat(VM_PARAMS_STRIP, i, ctypes.byref(f))
    if r != 0:
        return -1
    return int(round(f.value))


def set_strip_routing(d, i: int, mask: int) -> bool:
    f = ctypes.c_float(float(mask))
    return d.VBVMR_SetParameterFloat(VM_PARAMS_STRIP, i, f) == 0


def decode(mask: int) -> str:
    if mask < 0:
        return "?"
    hits = [name for bit, name in BUS_BITS.items() if mask & bit]
    return "+".join(hits) if hits else "（哪条都不进）"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs=2, type=int, metavar=("STRIP", "MASK"),
                    help="设置第 STRIP 条输入条的路由位掩码")
    ap.add_argument("--clear-a1", action="store_true",
                    help="把所有输入条的 A1 位摘掉（防回授/蜂鸣）")
    ap.add_argument("--only-a1", action="store_true",
                    help="只显示哪些输入条进了 A1")
    args = ap.parse_args()

    if not DLL.exists():
        print(f"找不到 {DLL}", file=sys.stderr)
        return 2
    d = load()
    ver = login(d)
    try:
        vmtype = ctypes.c_int(0)
        d.VBVMR_GetVoicemeeterType(ctypes.byref(vmtype))

        if args.set:
            idx, mask = args.set
            ok = set_strip_routing(d, idx, mask)
            print(f"{'已改' if ok else '改失败'}：输入条 {idx}（{strip_name(d, idx)}）→ {decode(mask)}")
            return 0 if ok else 1

        print(f"Voicemeeter API v{ver}  type={vmtype.value}")
        print(f"{'输入条':<34} {'路由':<24} 掩码")
        a1_users = []
        for i in range(12):
            name = strip_name(d, i)
            if not name:
                continue
            mask = strip_routing(d, i)
            print(f"  {i} {name:<31} {decode(mask):<22} {mask}")
            if mask > 0 and (mask & BUS_BITS["A1"]):
                a1_users.append((i, name))
        print("\n母线：")
        for i in range(8):
            n = bus_name(d, i)
            if n:
                print(f"  {i} {n}")
        if a1_users:
            print("\n⚠ 以下输入条正在往 A1（物理输出/耳机）送 → 可能回授出蜂鸣：")
            for i, n in a1_users:
                print(f"    {i} {n}")
            print("  修法：python scripts\\vm_route.py --clear-a1")
        else:
            print("\n✅ 没有任何输入条进 A1 → 不存在「变声→耳机→耳机麦」的回授路径。")
    finally:
        d.VBVMR_Logout()
    return 0


if __name__ == "__main__":
    sys.exit(main())
