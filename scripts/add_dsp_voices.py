#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""往音色注册表里加「直接处理」（DSP）音色。

⚠ 用 Python 读写（PowerShell 会把中文/编码搞坏）。
用法：python add_dsp_voices.py [--dry]
"""
from __future__ import annotations

import json
import os
import sys

REG = r"C:\AI\ai-avatar-live\voices\voices.json"

VOICES = {
    "dsp_up3": {
        "backend": "dsp",
        "label": "直接处理 · 变高 3 个半音（语速不变）",
        "extra": {"semitones": 3.0},
    },
    "dsp_up6": {
        "backend": "dsp",
        "label": "直接处理 · 变高 6 个半音（明显变高）",
        "extra": {"semitones": 6.0},
    },
    "dsp_down3": {
        "backend": "dsp",
        "label": "直接处理 · 变低 3 个半音（低沉）",
        "extra": {"semitones": -3.0},
    },
    "dsp_phone": {
        "backend": "dsp",
        "label": "直接处理 · 电话音质（机器人感，音高不变）",
        "extra": {"tone": "telephone", "tone_amount": 0.6},
    },
}


def main() -> None:
    with open(REG, "r", encoding="utf-8") as f:
        data = json.load(f)
    voices = dict(data.get("voices") or {})
    added = []
    for name, spec in VOICES.items():
        if name not in voices:
            added.append(name)
        voices[name] = spec
    data["voices"] = voices
    if "--dry" in sys.argv:
        print("将要新增：", added)
        print(json.dumps({k: voices[k] for k in VOICES}, ensure_ascii=False, indent=2))
        return
    tmp = REG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, REG)
    print(f"已写入 {REG}；新增 {added or '（已存在，只更新）'}")


if __name__ == "__main__":
    main()
