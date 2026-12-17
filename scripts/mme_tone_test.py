"""判决实验：用 sounddevice(MME) 往 Voicemeeter Input 灌测试音，
同时录 B1 —— 判断是「MME 这条路本身不通」还是「链路的输出流坏了」。

用法：python scripts\\mme_tone_test.py [mme|ds]
"""

import sys
import threading
import time

import numpy as np
import sounddevice as sd

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from audio_devices import resolve_output  # noqa: E402

mode = (sys.argv[1] if len(sys.argv) > 1 else "mme").lower()
hostapi = "MME" if mode == "mme" else "DirectSound"
idx, name = resolve_output("Voicemeeter Input", hostapi)
print(f"[{mode}] 输出设备 index={idx} {name}")

sr = 44100
t = np.arange(int(sr * 4)) / sr
tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
stereo = np.stack([tone, tone], axis=1)


def play():
    with sd.OutputStream(device=idx, samplerate=sr, channels=2,
                         dtype="float32") as s:
        for i in range(0, len(stereo), 1024):
            s.write(stereo[i:i + 1024])


th = threading.Thread(target=play)
th.start()
time.sleep(0.5)
print("playing 4 s ...")
th.join()
print("done")
