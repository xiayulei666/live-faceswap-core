"""用 CDP 驱动本机 Chromium，探测「Chromium 到底能枚举/打开哪个摄像头」。

为什么需要它：QQ 的音视频通话用的是 Chromium 的 video_capture 栈（进程里能看到
video_capture.mojom.VideoCaptureService），它在 Windows 上走 **Media Foundation** 枚举设备；
而 ffmpeg 的 dshow 走 **DirectShow**。两套枚举经常不一致 —— dshow 能看到 OBS Virtual Camera，
不代表 Chromium 的 MF 枚举里也有它。这正是「设备回路有画面、QQ 里却是黑的」最可能的根因。

用法：
    python scripts\\cdp_cam_probe.py --port 9333 [--disable-mf]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PAGE = "file:///C:/AI/live-faceswap/outputs/diag/cam_probe.html"

PROBE_JS = r"""
(async () => {
  const out = {steps: []};
  const S = (m) => out.steps.push(m);
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    out.devices = devs.map(d => ({kind: d.kind, label: d.label, deviceId: d.deviceId,
                                 groupId: d.groupId}));
    S('enumerateDevices ok, count=' + devs.length);
  } catch (e) { S('enumerate failed: ' + e); }
  try {
    const s = await navigator.mediaDevices.getUserMedia({ video: true });
    const t = s.getVideoTracks()[0];
    out.trackLabel = t.label;
    out.settings = t.getSettings();
    S('getUserMedia ok: ' + t.label);
    const v = document.createElement('video');
    v.srcObject = s; v.muted = true; await v.play();
    await new Promise(r => setTimeout(r, 1500));
    const c = document.createElement('canvas');
    c.width = 320; c.height = 180;
    const cx = c.getContext('2d');
    cx.drawImage(v, 0, 0, 320, 180);
    const d = cx.getImageData(0, 0, 320, 180).data;
    let sum = 0, mn = 255, mx = 0;
    for (let i = 0; i < d.length; i += 4) {
      const g = (d[i] + d[i+1] + d[i+2]) / 3;
      sum += g; if (g < mn) mn = g; if (g > mx) mx = g;
    }
    const n = d.length / 4;
    out.pixels = {mean: +(sum/n).toFixed(1), min: mn, max: mx};
    S('pixels ' + JSON.stringify(out.pixels));
    s.getTracks().forEach(x => x.stop());
  } catch (e) { S('getUserMedia failed: ' + e.name + ' ' + e.message); }
  return JSON.stringify(out);
})()
"""


def http_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def wait_targets(port: int, timeout: float = 30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            targets = http_json(f"http://127.0.0.1:{port}/json/list")
            pages = [t for t in targets if t.get("type") == "page"]
            if pages:
                return pages
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("CDP 没起来")


async def eval_js(ws_url: str, code: str, timeout: float = 60.0):
    import websockets

    async with websockets.connect(ws_url, max_size=8 * 1024 * 1024) as ws:
        await ws.send(json.dumps({
            "id": 1, "method": "Runtime.evaluate",
            "params": {"expression": code, "awaitPromise": True, "returnByValue": True},
        }))
        deadline = time.time() + timeout
        while time.time() < deadline:
            raw = await asyncio.wait_for(ws.recv(), timeout=deadline - time.time())
            msg = json.loads(raw)
            if msg.get("id") == 1:
                res = msg.get("result", {})
                if "exceptionDetails" in res:
                    raise RuntimeError(f"JS 异常: {res['exceptionDetails']}")
                return res.get("result", {}).get("value")
    raise TimeoutError("等 CDP 结果超时")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9333)
    ap.add_argument("--disable-mf", action="store_true",
                    help="额外加 --disable-features=MediaFoundationVideoCapture（强制走 DirectShow）")
    args = ap.parse_args()

    profile = os.path.join("C:\\AI\\live-faceswap\\outputs\\diag",
                           "chrome_probe" + ("_ds" if args.disable_mf else ""))
    cmd = [
        CHROME, "--headless=new", "--disable-gpu",
        "--use-fake-ui-for-media-stream",
        "--allow-file-access-from-files",
        f"--user-data-dir={profile}",
        f"--remote-debugging-port={args.port}",
        PAGE,
    ]
    if args.disable_mf:
        cmd.insert(1, "--disable-features=MediaFoundationVideoCapture")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        pages = wait_targets(args.port)
        ws_url = pages[0]["webSocketDebuggerUrl"]
        val = asyncio.run(eval_js(ws_url, PROBE_JS))
        data = json.loads(val)
        print(json.dumps(data, ensure_ascii=False, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
