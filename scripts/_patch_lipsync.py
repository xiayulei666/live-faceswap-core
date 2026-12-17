# -*- coding: utf-8 -*-
"""唇音对齐：RVC 变声链路的实测延迟是 222 ms（旧的 240 是 Seed-VC 链的数）。

改动：
  · VOICE_LATENCY_MS 240 → 222
  · 唇音对齐下拉里加一个 220 ms（配 RVC 推荐）
  · 提示文案改成「要完全对齐就选 220 ms」
"""
from __future__ import annotations

from pathlib import Path

p = Path(r"C:\AI\live-faceswap\scripts\webui.py")
t = p.read_text(encoding="utf-8")

old = """# 实测的变声链路端到端延迟（输入 → Voicemeeter B1 母线），用来对齐嘴和声
VOICE_LATENCY_MS = 240"""
new = """# 实测的变声链路端到端延迟（输入 → Voicemeeter B1 母线），用来对齐嘴和声。
# 2026-12-15 换成 RVC v2 服务后实测 **222 ms**；旧的 240 是 Seed-VC/DSP 链的数。
VOICE_LATENCY_MS = 222"""
assert old in t, "常量锚点"
t = t.replace(old, new)

old = '<option value="240">240 ms（完全等声音，偏慢）</option>'
new = ('<option value="220">220 ms（配 RVC 变声服务，推荐）</option>\n'
       '          <option value="240">240 ms（完全等声音，偏慢）</option>')
assert old in t, "下拉锚点"
t = t.replace(old, new)

old = '"options": [0, 60, 90, 120, 150, 190, 240, 360],'
new = '"options": [0, 60, 90, 120, 150, 190, 220, 240, 360],'
assert old in t, "options 锚点"
t = t.replace(old, new)

old = """    ? ("变声链路实测慢 " + (lip.voice_latency_ms || 240) + " ms，现在画面慢 " +
       lip.video_delay_ms + " ms（开增强推荐 90，不增强推荐 190）")
    : ("变声链路实测慢 " + (lip.voice_latency_ms || 240) + " ms（没补偿时嘴会跑在声音前面）");"""
new = """    ? ("变声链路实测慢 " + (lip.voice_latency_ms || 222) + " ms，现在画面慢 " +
       lip.video_delay_ms + " ms（要完全对齐就选 220 ms；开增强选 90，不增强选 190）")
    : ("变声链路实测慢 " + (lip.voice_latency_ms || 222) + " ms（没补偿时嘴会跑在声音前面）");"""
assert old in t, "提示锚点"
t = t.replace(old, new)

p.write_text(t, encoding="utf-8", newline="")
print("[ok] 唇音对齐延迟与选项已更新")
