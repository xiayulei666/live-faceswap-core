"""用 Chromium（与 QQ 同款采集栈）逐个打开摄像头设备，**把每一帧存成 PNG**。

用途：
  QQ 视频通话里对方看不到画面，可能是：
    a) QQ 选的 deviceId 指向了「没被喂帧」的那条实例；
    b) MF 那条和 dshow 那条表现不一致。
  光看像素均值分不清「黑」和「暗」，所以这里**存图**，肉眼看。

输出：outputs\\diag\\cam_capture_<序号>_<label>.png
用法：
    python scripts\\cdp_cam_capture.py --port 9336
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
OUT = r"C:\AI\live-faceswap\outputs\diag"

TRY_JS = r"""
(async () => {
  const out = [];
  const devs = await navigator.mediaDevices.enumerateDevices();
  const vids = devs.filter(d => d.kind === 'videoinput');
  for (let i = 0; i < vids.length; i++) {
    const d = vids[i];
    const rec = {idx: i, label: d.label, deviceId: d.deviceId};
    try {
      const s = await navigator.mediaDevices.getUserMedia(
        {video: {deviceId: {exact: d.deviceId}}});
      const t = s.getVideoTracks()[0];
      const st = t.getSettings();
      rec.ok = true;
      rec.settings = {w: st.width, h: st.height, frameRate: st.frameRate};
      const v = document.createElement('video');
      v.srcObject = s; v.muted = true; v.playsInline = true;
      await v.play();
      // 多等一会儿，让设备真正稳定出帧
      await new Promise(r => setTimeout(r, 2500));
      const c = document.createElement('canvas');
      c.width = 640; c.height = 360;
      const cx = c.getContext('2d');
      cx.drawImage(v, 0, 0, 640, 360);
      const dataUrl = c.toDataURL('image/png');
      rec.png = dataUrl;
      // 顺带算个方差，区分「纯色/黑」和「有内容」
      const px = cx.getImageData(0, 0, 640, 360).data;
      let sum = 0, sum2 = 0, n = px.length / 4;
      for (let k = 0; k < px.length; k += 4) {
        const g = (px[k] + px[k+1] + px[k+2]) / 3;
        sum += g; sum2 += g * g;
      }
      const mean = sum / n;
      rec.mean = +mean.toFixed(2);
      rec.std = +Math.sqrt(Math.max(sum2 / n - mean * mean, 0)).toFixed(2);
      s.getTracks().forEach(x => x.stop());
    } catch (e) {
      rec.ok = false;
      rec.error = e.name + ' ' + e.message;
    }
    out.push(rec);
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

    async with websockets.connect(ws_url, max_size=64 * 1024 * 1024) as ws:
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
    ap.add_argument("--port", type=int, default=9336)
    ap.add_argument("--out", default=OUT)
    ap.add_argument(
        "--extra-chrome-arg",
        action="append",
        default=[],
        help="额外传给 Chrome 的启动参数（可重复）；"
             "例如 --extra-chrome-arg=--video-capture-use-gpu-memory-buffer",
    )
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    profile = os.path.join(args.out, "chrome_probe_capture")
    cmd = [
        CHROME, "--headless=new", "--disable-gpu",
        "--use-fake-ui-for-media-stream",
        "--allow-file-access-from-files",
        f"--user-data-dir={profile}",
        f"--remote-debugging-port={args.port}",
        PAGE,
    ]
    cmd[1:1] = list(args.extra_chrome_arg)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        pages = wait_targets(args.port)
        val = asyncio.run(eval_js(pages[0]["webSocketDebuggerUrl"], TRY_JS))
        recs = json.loads(val)
        print("=== Chromium 采集栈逐设备抓帧 ===")
        for r in recs:
            label = (r.get("label") or "?").replace(" ", "_")
            if not r.get("ok"):
                print(f"[FAIL] #{r['idx']} {r['label']} -> {r.get('error')}")
                continue
            b64 = r.pop("png", "")
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            import base64
            path = os.path.join(args.out, f"cam_capture_{r['idx']}_{label}.png")
            with open(path, "wb") as f:
                f.write(base64.b64decode(b64))
            st = r.get("settings", {})
            print(f"[OK]   #{r['idx']} {r['label']}\n"
                  f"       id={r['deviceId'][:20]}… {st.get('w')}x{st.get('h')}@{st.get('frameRate')}\n"
                  f"       mean={r.get('mean')} std={r.get('std')}\n"
                  f"       -> {path}")
        with open(os.path.join(args.out, "cam_capture_result.json"), "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False, indent=2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
