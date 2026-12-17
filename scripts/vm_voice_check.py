"""判断变声有没有真的送出去、以及会不会回授出蜂鸣。

判据（用**电平**，比盯界面可靠 —— Voicemeeter 崩溃重启后界面路由会被清空，
而这个脚本测的是母线上真实的信号）：

  · Voicemeeter Out B1 有信号  → 变声送出去了 → 聊天软件选 B1 就能听到
  · Voicemeeter Out A1 有信号  → 变声进了**物理输出**（耳机/音箱）
                                  → 耳机麦会把它拾回去 → **回授 → 蜂鸣/啸叫**
  · B1 没信号                  → 变声没进 B1 → 检查两件事：
                                  ① 变声链是否在跑
                                  ② Voicemeeter 里 VIRTUAL INPUT「Voicemeeter Input」
                                     那条输入条的 B 按钮是否点亮

用法：
    python scripts\\vm_voice_check.py
"""
from __future__ import annotations

import re
import subprocess
import sys

FFMPEG = r"C:\AI\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"
B1 = "Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)"
A1 = "Voicemeeter Out A1 (VB-Audio Voicemeeter VAIO)"
# 判定阈值：Voicemeeter 空母线是 -91dB，有信号一般在 -60dB 以上
SILENT_DB = -70.0


def measure(device: str, seconds: float = 4.0) -> tuple[float, float]:
    """返回 (mean_db, max_db)；录不到返回 (-120, -120)。"""
    r = subprocess.run(
        [FFMPEG, "-hide_banner", "-f", "dshow", "-i", f"audio={device}",
         "-t", str(seconds), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    out = (r.stderr or "") + (r.stdout or "")
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", out)
    mx = re.search(r"max_volume:\s*(-?[\d.]+) dB", out)
    if not m:
        return -120.0, -120.0
    return float(m.group(1)), float(mx.group(1)) if mx else -120.0


def main() -> int:
    print("=== 变声输出检查 ===")
    b_mean, b_max = measure(B1)
    print(f"  B1（聊天软件要选这个）: mean {b_mean:.1f} dB   peak {b_max:.1f} dB")
    a_mean, a_max = measure(A1)
    print(f"  A1（物理输出/耳机）  : mean {a_mean:.1f} dB   peak {a_max:.1f} dB")

    print()
    if b_mean > SILENT_DB:
        print("✅ B1 有信号 → 变声送得出去（QQ/微信里选「Voicemeeter Out B1」）")
    else:
        print("❌ B1 没信号 → 变声送不出去。检查：")
        print("     ① 变声链在跑吗（WebUI 上「变声音色」那一栏显示「运行中」）")
        print("     ② Voicemeeter 里 VIRTUAL INPUT「Voicemeeter Input」"
              "那条输入条的 B 按钮亮不亮")

    if a_mean > SILENT_DB:
        print("⚠ A1 也有信号 → 变声进了物理输出 → 耳机麦会回授 → 蜂鸣/啸叫")
        print("   修法：Voicemeeter 里那条虚拟输入条把 A 按钮点掉（只留 B）")
    else:
        print("✅ A1 静音 → 变声没进耳机 → 没有回授路径（不会蜂鸣）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
