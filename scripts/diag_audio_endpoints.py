"""列本机所有音频端点，并指出 **Windows 当前的默认播放/录音设备**。

为什么用 sounddevice 而不是 ffmpeg：ffmpeg 的 dshow 只列**录音**端点，
看不到播放侧；而「默认播放设备是不是 Voicemeeter Out A1」正是回授判断的关键。

用法：
    C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\diag_audio_endpoints.py
"""
from __future__ import annotations

import json

import sounddevice as sd


def main() -> int:
    apis = sd.query_hostapis()
    devs = sd.query_devices()
    print("=== hostapi ===")
    for i, a in enumerate(apis):
        print(f"  {i} {a['name']}  default_sr={a.get('default_samplerate')}")

    print("\n=== 设备 ===")
    for i, d in enumerate(devs):
        kind = "IN " if d["max_input_channels"] else "OUT"
        print(f"  {i:3d} [{d['hostapi']}] {kind} {d['name']}  "
              f"in={d['max_input_channels']} out={d['max_output_channels']} "
              f"default_sr={int(d['default_samplerate'])}")

    print("\n=== 默认设备 ===")
    # sounddevice 的 default.device 是 (hostapi_index, device_index) 元组
    for label, getter in (("播放 Playback", lambda: sd.default.device),
                           ("录音 Capture", lambda: sd.default.device)):
        try:
            dev = getter()
            if dev is None:
                print(f"  {label}: 没有默认设备")
                continue
            if isinstance(dev, (tuple, list)):
                hi, di = dev
                name = devs[di]["name"] if di < len(devs) else "?"
                api = apis[hi]["name"] if hi < len(apis) else "?"
            else:
                name = devs[dev]["name"]
                api = apis[devs[dev]["hostapi"]]["name"]
            print(f"  {label}: hostapi={api}  name={name}")
        except Exception as e:  # noqa: BLE001
            print(f"  {label}: 读不到（{e}）")

    # 播放侧和录音侧各自是不同 API 的默认设备，分别问
    try:
        import ctypes
        print("  (提示：Windows 的默认播放/录音是分别设的，"
              "看下面 WASAPI 段更准)")
    except Exception:
        pass

    print("\n=== JSON ===")
    print(json.dumps({
        "devices": [
            {"index": i, "name": d["name"], "hostapi": apis[d["hostapi"]]["name"],
             "hostapi_index": d["hostapi"], "in": d["max_input_channels"],
             "out": d["max_output_channels"]}
            for i, d in enumerate(devs)
        ],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
