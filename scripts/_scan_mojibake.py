#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""扫一遍文档里有没有残留的乱码（UTF-8 被当 latin-1 解码的痕迹）。"""
from __future__ import annotations

import io
import re

FILES = [r"C:\AI\live-faceswap\README.md", r"C:\AI\SYSTEM_CHANGES.md"]
# 典型的乱码片段：UTF-8 字节被当 latin-1 读出来会是 "Ã¨Â§" 这种
PAT = re.compile(r"(Ã.|Â.|â[\x80-\xbf][\x80-\xbf]|ä[\x80-\xbf][\x80-\xbf][\x80-\xbf]|è[\x80-\xbf][\x80-\xbf])")


def main() -> None:
    for f in FILES:
        s = io.open(f, encoding="utf-8").read()
        hits = list(PAT.finditer(s))
        print(f"{f}: 乱码片段 {len(hits)} 处")
        for h in hits[:5]:
            j = h.start()
            print("   ", repr(s[max(0, j - 50):j + 60]))


if __name__ == "__main__":
    main()
