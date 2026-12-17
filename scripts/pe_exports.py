"""列出 PE 文件的导出函数名（纯标准库解析 PE 导出表）。

用途：找 Voicemeeter 的 API DLL（VoicemeeterRemote64.dll）里有没有
VmApi_* 这套官方接口 —— 有的话就能**用代码读/改路由**
（哪条输入条进哪条母线），不用手动点 Voicemeeter 界面。

用法：
    python scripts\\pe_exports.py "C:\\Program Files (x86)\\VB\\Voicemeeter\\VoicemeeterRemote64.dll"
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path


def exports(path: Path) -> list[str]:
    d = path.read_bytes()
    if d[:2] != b"MZ":
        raise ValueError("不是 PE 文件")
    pe_off = struct.unpack_from("<I", d, 0x3C)[0]
    if d[pe_off:pe_off + 4] != b"PE\0\0":
        raise ValueError("PE 头不对")
    coff = pe_off + 4
    n_sections = struct.unpack_from("<H", d, coff + 2)[0]
    opt_size = struct.unpack_from("<H", d, coff + 16)[0]
    opt = coff + 20
    magic = struct.unpack_from("<H", d, opt)[0]
    pe32plus = magic == 0x20B
    dd_off = opt + (112 if pe32plus else 96)
    exp_rva, exp_size = struct.unpack_from("<II", d, dd_off)

    sec_off = opt + opt_size
    sections = []
    for i in range(n_sections):
        o = sec_off + i * 40
        name = d[o:o + 8].rstrip(b"\0").decode("latin1")
        vsize, vaddr, rsize, raddr = struct.unpack_from("<IIII", d, o + 8)
        sections.append((name, vaddr, vsize, raddr, rsize))

    def rva2off(rva: int) -> int:
        for _n, va, vs, ra, rs in sections:
            if va <= rva < va + max(vs, rs):
                return ra + (rva - va)
        raise ValueError(f"rva {rva} 不在任何节里")

    if not exp_rva:
        return []
    eo = rva2off(exp_rva)
    n_names = struct.unpack_from("<I", d, eo + 24)[0]
    names_rva = struct.unpack_from("<I", d, eo + 32)[0]
    no = rva2off(names_rva)
    out = []
    for i in range(n_names):
        rva = struct.unpack_from("<I", d, no + i * 4)[0]
        so = rva2off(rva)
        end = d.index(b"\0", so)
        out.append(d[so:end].decode("latin1"))
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        path = Path(p)
        print(f"=== {path.name} ===")
        try:
            for n in sorted(exports(path)):
                print("  ", n)
        except Exception as e:
            print("   读不了：", e)
