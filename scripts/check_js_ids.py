"""JS 引用到的 DOM id 必须都在 HTML 里存在 —— 改 DOM 之后必跑。

为什么：页面 JS 里 `document.getElementById('x')` 拿到 null 就直接抛
「Cannot set properties of null」，页面当场白屏。
本机踩过好几次，所以固化成脚本：改完 webui.py 的 HTML/JS 就跑一遍。

用法：
    python scripts\\check_js_ids.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "scripts" / "webui.py"

HTML_ID = re.compile(r'id="([A-Za-z0-9_\-]+)"')
JS_GET = re.compile(r"""\$\(\s*["']([A-Za-z0-9_\-]+)["']\s*\)""")
JS_GETEL = re.compile(r"""getElementById\(\s*["']([A-Za-z0-9_\-]+)["']\s*\)""")


def main() -> int:
    src = SRC.read_text(encoding="utf-8")
    html_ids = set(HTML_ID.findall(src))
    js_ids = set(JS_GET.findall(src)) | set(JS_GETEL.findall(src))
    missing = sorted(js_ids - html_ids)
    print(f"[id] HTML 里的 id: {len(html_ids)} 个；JS 引用到的 id: {len(js_ids)} 个")
    if missing:
        print(f"[id] ❌ JS 引用但 HTML 里不存在: {missing}")
        return 1
    print("[id] ✅ JS 引用的 id 全部存在")
    return 0


if __name__ == "__main__":
    sys.exit(main())
