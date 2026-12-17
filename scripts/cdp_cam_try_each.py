"""逐个 videoinput deviceId 试开，报告每个设备能否打开 + 首帧像素统计。

用途：Chromium 的 MF 枚举里同一个物理设备可能出现**多条**（例如
「OBS Virtual Camera」和「OBS Virtual Camera (Windows 虚拟摄像头)」是两条不同的
deviceId，可能只有一条能真的打开并出画面）。QQ 里选错那一条 → 对方就是黑的。

用法：
    python scripts\\cdp_cam_try_each.py --port 9334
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

TRY_JS = r"""
(async () => {
  const out = {devices: [], tried: []};
  const devs = await navigator.mediaDevices.enumerateDevices();
  const vids = devs.filter(d => d.kind === 'videoinput');
  out.devices = vids.map(d => ({label: d.label, deviceId: d.deviceId}));
  for (const d of vids) {
    const rec = {label: d.label, deviceId: d.deviceId};
    try {
      const s = await navigator.mediaDevices.getUserMedia(
        {video: {deviceId: {exact: d.deviceId}}});
      const t = s.getVideoTracks()[0];
      const st = t.getSettings();
      rec.ok = true;
      rec.settings = {w: st.width, h: st.height, frameRate: st.frameRate};
      const v = document.createElement('video');
      v.srcObject = s; v.muted = true; await v.play();
      await new Promise(r => setTimeout(r, 1500));
      const c = document.createElement('canvas');
      c.width = 320; c.height = 180;
      const cx = c.getContext('2d');
      cx.drawImage(v, 0, 0, 320, 180);
      const px = cx.getImageData(0, 0, 320, 180).data;
      let sum = 0, mn = 255, mx = 0;
      for (let i = 0; i < px.length; i += 4) {
        const g = (px[i] + px[i+1] + px[i+2]) / 3;
        sum += g; if (g < mn) mn = g; if (g > mx) mx = g;
      }
      rec.pixels = {mean: +(sum / (px.length / 4)).toFixed(1), min: mn, max: mx};
      s.getTracks().forEach(x => x.stop());
    } catch (e) {
      rec.ok = false;
      rec.error = e.name + ' ' + e.message;
    }
    out.tried.push(rec);
  }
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
            pages = [t for t in http_json(f"http://127.0.0.1:{port}/json/list")
                     if t.get("type") == "page"]
            if pages:
                return pages
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("CDP 没起来")


async def eval_js(ws_url: str, code: str, timeout: float = 180.0):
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
    ap.add_argument("--port", type=int, default=9334)
    args = ap.parse_args()

    profile = os.path.join("C:\\AI\\live-faceswap\\outputs\\diag", "chrome_probe_each")
    cmd = [
        CHROME, "--headless=new", "--disable-gpu",
        "--use-fake-ui-for-media-stream",
        "--allow-file-access-from-files",
        f"--user-data-dir={profile}",
        f"--remote-debugging-port={args.port}",
        PAGE,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        pages = wait_targets(args.port)
        val = asyncio.run(eval_js(pages[0]["webSocketDebuggerUrl"], TRY_JS))
        data = json.loads(val)
        print("=== 逐个设备试开结果 ===")
        for t in data["tried"]:
            if t.get("ok"):
                px = t.get("pixels", {})
                st = t.get("settings", {})
                print(f"[OK]   {t['label']}\n"
                      f"       id={t['deviceId'][:16]}… {st.get('w')}x{st.get('h')}@{st.get('frameRate')}\n"
                      f"       像素 mean={px.get('mean')} min={px.get('min')} max={px.get('max')}")
            else:
                print(f"[FAIL] {t['label']}\n       id={t['deviceId'][:16]}… {t.get('error')}")
        with open(os.path.join(profile, "each_result.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
