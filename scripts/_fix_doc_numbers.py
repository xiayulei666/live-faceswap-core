# -*- coding: utf-8 -*-
"""修 README §9.13 和 SYSTEM_CHANGES 里不准确的数字（实测值）。"""
from __future__ import annotations

from pathlib import Path

README = Path(r"C:\AI\live-faceswap\README.md")
CHANGES = Path(r"C:\AI\SYSTEM_CHANGES.md")

r = README.read_text(encoding="utf-8")

old = """- **变调是真的**：注入一段已知人声（`test_zh.wav`，基频中位 200.7 Hz）→
  B1 上录回来的基频分布整体上移到 380~500 Hz
  （源：140~300 Hz 段 246 帧；新链路 B1：380~500 Hz 段 356 帧）→ 方向与离线 `+12` 一致。"""

new = """- **变调是真的**（注入一段已知人声 `test_zh.wav`，基频中位 200.7 Hz，再录 B1）：
  源文件的基频质量集中在 **140~300 Hz（246 帧）**；
  实时 B1 上出现 **380~500 Hz 的一大簇（356 帧）** → 方向与离线 `+12` 一致。
  ⚠ 但实时 B1 上**同时**还有 488 帧落在 180~220 Hz（没变调的那一簇）。
  离线文件 `cmp_TalkTalkAI_+12.wav` 上也是同样的「低簇 + 高簇」形状
  （低簇 100 帧 / 高簇 927 帧）→ 大概率是 **yin 在变声波形上的倍频误判**
  （同一个音被估成一半/两倍频），**但这一条还没确证**。
  想确证的话：用同一份 RVC 配置跑一次离线转换比同一段，或直接读引擎的 f0 轨迹
  （RVC 内部用 rmvpe 抽的 f0，比事后用 yin 估要准）。"""

assert old in r, "README 锚点没找到"
r = r.replace(old, new)
README.write_text(r, encoding="utf-8", newline="")
print("[ok] README §9.13 的基频描述已改成如实版本")

c = CHANGES.read_text(encoding="utf-8")
old2 = "`test_webui.py` 109/109（1 跳过）"
new2 = "`test_webui.py` **106/106**（1 跳过）、`test_dsp_chain.py` 75/75、`test_voice_control.py` 33/33"
if old2 in c:
    c = c.replace(old2, new2)
    CHANGES.write_text(c, encoding="utf-8", newline="")
    print("[ok] SYSTEM_CHANGES 的测试数字已改")
else:
    print("[--] SYSTEM_CHANGES 里没找到那个数字")
