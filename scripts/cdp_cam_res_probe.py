"""测 OBS Virtual Camera 在**指定分辨率**下能不能出帧。

为什么测这个：QQ 的采集栈可能按它自己要的分辨率（640x480 / 1920x1080 …）去打开设备，
而 OBS Virtual Camera 实际只跑 1280x720@30。DirectShow 协商不上时，**设备能打开、
却一帧都收不到** —— 表现就是「对方看到黑屏，本地也不报错」。
Chromium 那次默认参数能出画面，不代表加上分辨率约束后还能出。

用法：
    python scripts\\cdp_cam_res_probe.py --port 9335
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
  const out = [];
  const devs = await navigator.mediaDevices.enumerateDevices();
  const vids = devs.filter(d => d.kind === 'videoinput' && /OBS/i.test(d.label));
  const RES = [[1280,720],[640,480],[1920,1080],[640,360]];
  for (const d of vids) {
    for (const [w,h] of RES) {
      const rec = {label: d.label, req: w + 'x' + h};
      try {
        const s = await navigator.mediaDevices.getUserMedia({
          video: {deviceId: {exact: d.deviceId}, width: {ideal: w}, height: {ideal: h}}
        });
        const t = s.getVideoTracks()[0];
        const st = t.getSettings();
        const v = document.createElement('video');
        v.srcObject = s; v.muted = true; await v.play();
        await new Promise(r => setTimeout(r, 1200));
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
        const n = px.length / 4;
        rec.ok = true;
        rec.got = st.width + 'x' + st.height;
        rec.fps = st.frameRate;
        rec.mean = +(sum/n).toFixed(1);
        rec.min = mn; rec.max = mx;
        s.getTracks().forEach(x => x.stop());
      } catch (e) {
        rec.ok = false;
        rec.error = e.name + ' ' + e.message;
      }
      out.push(rec);
    }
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


async def eval_js(ws_url: str, code: str, timeout: float = 240.0):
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
    ap.add_argument("--port", type=int, default=9335)
    args = ap.parse_args()

    profile = os.path.join("C:\\AI\\live-faceswap\\outputs\\diag", "chrome_probe_res")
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
        rows = json.loads(val)
        print("=== OBS VC 按分辨率试开 ===")
        for r in rows:
            tag = "OK  " if r.get("ok") else "FAIL"
            detail = (f"拿到 {r.get('got')}@{r.get('fps')} mean={r.get('mean')}"
                      if r.get("ok") else r.get("error"))
            print(f"[{tag}] {r['label'][:38]:40s} 请求 {r['req']:10s} {detail}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
