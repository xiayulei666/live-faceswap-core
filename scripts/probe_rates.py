import sounddevice as sd
print("default output device:", sd.default.device[1])
try:
    print("  name:", sd.query_devices(sd.default.device[1])["name"])
    print("  default samplerate:", sd.query_devices(sd.default.device[1])["default_samplerate"])
except Exception as e:
    print("  err", e)
print("--- 输入设备里带 Web/Cam 的：")
for i, d in enumerate(sd.query_devices()):
    if d["max_input_channels"] > 0 and ("Web" in d["name"] or "Cam" in d["name"]):
        print(f"  [{i}] {d['name']} default_samplerate={d['default_samplerate']} in_ch={d['max_input_channels']}")
print("--- hostapis:")
for i, a in enumerate(sd.query_hostapis()):
    print(f"  [{i}] {a['name']} default_in={a['default_input_device']} default_out={a['default_output_device']}")
