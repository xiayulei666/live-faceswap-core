"""核对：JS 里引用的所有 id，是否都在 HTML 里存在。

为什么必须做（2026-12-14 的老教训）：改 DOM 后忘了加某个 id，页面
一加载就报 "Cannot set properties of null"（$('x') 返回 null）。
改完 DOM 一定要跑这个。

用法：python scripts\\check_ids.py <webui.py>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")

html_ids = set(re.findall(r'\bid="([^"]+)"', src))
js_ids = set(re.findall(r'\$\("([^"]+)"\)', src))
# 动态建出来的（innerHTML 里有 id="..."）也算 HTML 侧
js_ids |= set(re.findall(r'\$\$\("([^"]+)"\)', src))

missing = sorted(js_ids - html_ids)
print(f"HTML 里的 id: {len(html_ids)} 个；JS 引用: {len(js_ids)} 个")
if missing:
    print("!! JS 引用了但 HTML 里没有：")
    for m in missing:
        print("   ", m)
    raise SystemExit(1)
print("[PASS] JS 引用的 id 全部都在 HTML 里")
