# -*- coding: utf-8 -*-
"""把变声相关的三张卡（④声音样本 / ⑤变声器 / ⑥试听）挪到**右栏**，
贴着浏览器右边缘（2026-12-14 paul 要求：「把变声相关的卡片放到靠右边
（视频预览的右边，贴紧浏览器边缘）」）。

布局变成三栏：
    左栏 340px   ①选人脸 ②人脸替换 ③虚拟摄像头
    中栏 1fr     ⑦预览区（视频） + 运行日志
    右栏 380px   ④声音样本 ⑤变声器 ⑥试听   ← 贴紧浏览器右边缘

只改 HTML 结构 + CSS，不动任何 id、不动任何 JS 逻辑。
"""
from __future__ import annotations

import io
from pathlib import Path

P = Path(r"C:\AI\live-faceswap\scripts\webui.py")
s = io.open(P, encoding="utf-8").read()

# ── 1) 从左栏剪出三张变声卡 ────────────────────────────────────────────────
start_m = '    <div class="card">\n      <h2>④ 声音样本（变声要用谁的声音）</h2>'
end_m = '  </div>\n\n  <div>\n    <div class="card">\n      <h2>⑦ 预览区（固定区域，不弹框）</h2>'
i = s.index(start_m)
j = s.index(end_m)
cards = s[i:j].rstrip("\n")
assert cards.count("<h2>") == 3, cards.count("<h2>")          # 必须正好三张卡
assert "⑤ 变声器" in cards and "⑥ 试听" in cards
s = s[:i] + s[j:]

# ── 2) 作为第三栏插到预览栏之后（右边缘） ────────────────────────────────
tail_m = '      <pre class="log" id="pipeLog"></pre>\n    </div>\n  </div>\n</main>'
assert s.count(tail_m) == 1
s = s.replace(
    tail_m,
    '      <pre class="log" id="pipeLog"></pre>\n    </div>\n  </div>\n\n'
    '  <div class="col-voice">\n' + cards + '\n  </div>\n</main>',
)

# ── 3) CSS：main 变成三栏，右边不留 padding（贴紧浏览器边缘） ────────────
old_css = (
    "  main { display:grid; grid-template-columns: 340px 1fr; gap:16px; "
    "padding:16px; align-items:start; }"
)
new_css = (
    "  /* 三栏：左=换脸操作，中=视频预览，右=变声相关（贴紧浏览器右边缘） */\n"
    "  main { display:grid; grid-template-columns: 340px minmax(0,1fr) 380px; gap:16px;\n"
    "         padding:16px 0 16px 16px; align-items:start; }\n"
    "  main > .col-voice { padding-right:0; }\n"
    "  /* 窄屏（<1200px）：右栏整块落到下面一行，三张卡横排 */\n"
    "  @media (max-width:1200px) {\n"
    "    main { grid-template-columns: 340px minmax(0,1fr); padding:16px; }\n"
    "    main > .col-voice { grid-column:1 / -1; display:grid;\n"
    "                         grid-template-columns:repeat(3,1fr); gap:16px; align-items:start; }\n"
    "    main > .col-voice .card { margin-bottom:0; }\n"
    "  }"
)
assert s.count(old_css) == 1
s = s.replace(old_css, new_css)

io.open(P, "w", encoding="utf-8", newline="").write(s)
print("已改：变声三卡 → 右栏（贴右边缘）")
