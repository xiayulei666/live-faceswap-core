# -*- coding: utf-8 -*-
"""QQ 视频「能不能用虚拟摄像头」一键自检。

用法（明天开直播前跑一次，30~60 秒）：
    C:\\AI\\live-faceswap\\.venv\\Scripts\\python.exe C:\\AI\\live-faceswap\\scripts\\qq_vcam_doctor.py

它做四件事，每件都给出「通过 / 不通过 + 原因」：

  1. 推流进程在不在？虚拟摄像头有没有在推帧？
  2. 换脸管线在不在？MJPEG 出口有没有在出图？
  3. **用 Chromium（和 QQ 同一套采集栈）打开虚拟摄像头，读得到帧吗？**
     —— 这是最关键的一项：QQ 就是 Chromium 的 video_capture 服务，
        这里过了，QQ 侧就只剩「选哪一条设备」这种操作问题。
  4. 顺便列出 QQ 下拉里会看到哪些摄像头（照着名字选）。

退出码：0 = 全通过（QQ 侧应该能推）；1 = 有问题（看报告里标红的那条）。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
# 虚拟摄像头设备名的唯一真源（2026-12-16 改名后必须跟着走）
try:
    import vcam_device as _vd
    VCAM_DEVICE = _vd.device_name()
except Exception:  # noqa: BLE001
    VCAM_DEVICE = "HD Pro Webcam 2026"

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
WEBUI = "http://127.0.0.1:13008"
PORT = 13097

PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"></head>
<body><pre id="out">...</pre>
<script>
(async () => {
  const out=[]; const results=[];
  try{
    const devs=await navigator.mediaDevices.enumerateDevices();
    const cams=devs.filter(d=>d.kind==='videoinput');
    out.push('摄像头数量: '+cams.length);
    for(let i=0;i<cams.length;i++){
      const d=cams[i];
      const rec={index:i,label:d.label,frames:0,err:null,settings:null};
      try{
        const st=await navigator.mediaDevices.getUserMedia({video:{deviceId:{exact:d.deviceId}}});
        const v=document.createElement('video'); v.srcObject=st; v.muted=true; await v.play();
        await new Promise(r=>setTimeout(r,800));
        // ★ 数**真正的视频帧**（浏览器真正解码出一帧才回调）
        //   不能用 requestAnimationFrame —— 那数的是页面渲染帧，
        //   「打开了但一帧画面都没有」也会被数成 30~166 帧 → 误判成「有画面」。
        let f=0;
        const cnt=(now,meta)=>{f++; v.requestVideoFrameCallback(cnt);};
        v.requestVideoFrameCallback(cnt);
        await new Promise(r=>setTimeout(r,3000));
        rec.frames=f;
        const tr=v.videoTracks[0]; rec.settings=tr?tr.getSettings():null;
        st.getTracks().forEach(t=>t.stop());
      }catch(e){rec.err=String(e&&e.name||e);}
      results.push(rec);
      out.push(`[${i}] ${d.label} -> ${rec.frames>0?('✅ 真视频帧 '+rec.frames+'/3秒'):('❌ '+(rec.err||'0视频帧'))}`);
    }
    document.getElementById('out').textContent=out.join('\n');
    await fetch('/result',{method:'POST',body:JSON.stringify({lines:out,results})});
  }catch(e){
    out.push('FATAL '+e);
    await fetch('/result',{method:'POST',body:JSON.stringify({lines:out,results})});
  }
})();
</script></body></html>"""

RESULTS: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        b = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n).decode("utf-8", "replace")
        try:
            RESULTS.append(json.loads(raw))
        except Exception:
            RESULTS.append({"lines": [raw[:400]], "results": []})
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


def api(path: str) -> dict:
    try:
        with urllib.request.urlopen(WEBUI + path, timeout=8) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def _list_matching_procs(pattern: str) -> list[tuple[int, int]]:
    """列出所有「进程名是 python*.exe 且命令行含 pattern」的 (pid, parent_pid)。

    ⚠⚠ 三个必须知道的坑（都实测踩过）：

    1. **venv 的 python.exe 是个 shim**：
       `C:\\AI\\live-faceswap\\.venv\\Scripts\\python.exe` 会把任务转交给
       `C:\\Users\\...\\Python312\\python.exe` 执行（见 .venv\\pyvenv.cfg 的 home/executable）。
       所以**同一个逻辑进程在进程表里显示为父子两个**：
         pid=8440 (.venv\\python.exe, 父)  →  pid=18876 (系统 python.exe, 子)

    2. **PowerShell 的 Where-Object 会把自己算进去**：
       那个 powershell 子进程的命令行里也含 pattern。

    3. **用 `python -c` 跑本脚本时，自己这条命令行里也含 pattern**
       （因为脚本源码里有 'vcam_pusher' 这个字符串）→ 又把自己算进去。
       → 所以**必须把 pattern 拆开传**，不能原样出现在命令行里。

    所以这里的做法：
      - pattern 拆成两段拼接（'vcam_' + 'pusher.py'），命令行里只有拆开后的结果；
      - 只取「父进程不在匹配集合内」的根，再折叠 shim 父子对。
    """
    # ⚠ 拆开写：避免本进程的命令行里出现完整 pattern（把自己算进去）
    pat = pattern.replace("vcam_pusher", "vcam_" + "pusher")
    script = (
        "$p = Get-CimInstance Win32_Process | Where-Object { "
        "$_.Name -match '^python(w)?\\.exe$' "
        f"-and $_.CommandLine -match '{pat}' }}; "
        "$p | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" }"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True, text=True, errors="replace", timeout=40)
    rows = []
    for line in (out.stdout or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1])))
    return rows


def running_procs(pattern: str) -> int:
    """数「真正在执行 pattern 的**逻辑进程**」个数。

    ⚠⚠ 关键坑（实测踩过）：**venv 的 python.exe 是个 shim**。
      `C:\\AI\\live-faceswap\\.venv\\Scripts\\python.exe` 会把任务转交给
      `C:\\Users\\...\\Python312\\python.exe` 执行（见 .venv\\pyvenv.cfg 的 home/executable）。
      所以**同一个逻辑进程在进程表里显示为父子两个**：
        pid=5060 (.venv\\python.exe, 父)  →  pid=21780 (系统 python.exe, 子)
      直接数进程个数会把一个逻辑进程当成两个 → 误报「多进程抢设备」。

    判据 = 匹配的进程里，**父进程也在匹配集合内**的那些是「子」，
      剩下的才是逻辑进程的根 → 每个逻辑进程只算 1 次。
    """
    rows = _list_matching_procs(pattern)
    if not rows:
        return 0
    matched = {pid for pid, _ in rows}
    # 折叠 shim→真执行者 的父子对：
    #   某个进程的**父进程也在匹配集合里** → 它是某个 shim 的真执行者 → 归到同一个逻辑进程
    # 用并查集把这种父子链合并，最后数「组」的个数 = 逻辑进程数。
    parent_of = dict(rows)
    seen: set[int] = set()

    def root(pid: int) -> int:
        while pid not in seen:
            seen.add(pid)
            p = parent_of.get(pid)
            if p is None or p not in matched or p == pid:
                return pid
            pid = p
        return pid

    groups = {root(pid) for pid in matched}
    return len(groups)


def chromium_probe() -> dict:
    RESULTS.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    profile = os.path.join(os.environ.get("TEMP", r"C:\Windows\Temp"),
                           f"qqvcamdoc_{int(time.time())}")
    os.makedirs(profile, exist_ok=True)
    args = [CHROME, f"--user-data-dir={profile}", "--no-first-run",
            "--no-default-browser-check", "--use-fake-ui-for-media-stream",
            "--headless=new", f"http://127.0.0.1:{PORT}/"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 60
    while time.time() < deadline and not RESULTS:
        time.sleep(0.5)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    srv.shutdown()
    return RESULTS[0] if RESULTS else {"lines": ["<Chromium 没回报结果>"], "results": []}


def main() -> int:
    print("=" * 72)
    print("QQ 视频虚拟摄像头自检")
    print("=" * 72)
    ok = True

    # ---- 1. 推流进程 ----
    n_push = running_procs("vcam_pusher")
    st = api("/api/state")
    vcam_stats = (st.get("vcam") or {}).get("stats") or {}
    pipe_ok = bool((st.get("pipeline") or {}).get("running"))
    vcam_ok = bool((st.get("vcam") or {}).get("running"))
    frames = int(vcam_stats.get("frames_sent") or 0)
    fps = float(vcam_stats.get("fps") or 0)

    print("\n[1] 推流进程")
    if n_push > 1:
        print(f"    ❌ 有 {n_push} 个推流进程在跑！它们在抢同一个虚拟摄像头设备")
        print("       → 后起来的那个拿不到设备（virtual camera output could not be started）")
        print("       → 设备被反复 close/open，客户端正好撞上就一帧都收不到")
        print("       → 修法：停掉虚拟摄像头再重新开一次（WebUI 上点一下即可）")
        ok = False
    elif n_push == 1:
        print("    ✅ 推流进程在跑（1 个）")
    else:
        print("    ❌ 没有推流进程 → WebUI 里点「开启虚拟摄像头」")
        ok = False
    if vcam_ok:
        print(f"    ✅ WebUI 认为虚拟摄像头在推：{frames} 帧 / {fps:.1f} fps")
        if frames < 10:
            print("    ⚠️ 帧数很少，可能刚起来或画面源还没接上")
    else:
        print("    ❌ WebUI 里虚拟摄像头没在推")
        ok = False

    # ---- 2. 管线 / 画面源 ----
    print("\n[2] 换脸管线（画面源）")
    if pipe_ok:
        print("    ✅ 管线在跑")
    else:
        print("    ❌ 管线没在跑 → 画面源没有，虚拟摄像头推的会是占位帧")
        ok = False
    try:
        req = urllib.request.Request(WEBUI + "/api/state", method="GET")
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read(1)
    except Exception:
        pass
    try:
        with urllib.request.urlopen("http://127.0.0.1:13005/snapshot.jpg", timeout=8) as r:
            img = r.read()
        print(f"    ✅ MJPEG 出口有画面（snapshot {len(img)} 字节）")
    except Exception as e:  # noqa: BLE001
        print(f"    ⚠️ MJPEG 出口没图（{type(e).__name__}）→ 推流会推占位帧")
        ok = False

    # ---- 3. Chromium（QQ 同栈）实读 ----
    print("\n[3] Chromium（= QQ 的采集栈）实读虚拟摄像头")
    print("    （这一步要 20~40 秒）")
    r = chromium_probe()
    obs = []
    for rec in r.get("results", []):
        label = rec.get("label") or ""
        if VCAM_DEVICE in label or "OBS Virtual Camera" in label:
            obs.append((rec.get("index"), label, rec.get("frames"), rec.get("err"),
                        rec.get("settings") or {}))
    for line in r.get("lines", []):
        print("    " + line)
    good = [o for o in obs if (o[2] or 0) > 0]
    if good:
        print(f"    ✅ 虚拟摄像头可读：{len(good)}/{len(obs)} 条读到画面")
        for idx, label, fr, err, sett in good:
            res = f"{sett.get('width')}x{sett.get('height')}@{sett.get('frameRate')}" if sett else "?"
            print(f"       [{idx}] {label}  {fr} 帧/2秒  {res}")
    else:
        print("    ❌ 虚拟摄像头读不到帧")
        print("       → 看 WebUI 日志 logs\\webui_vcam.log 和 logs\\webui_pipeline.log")
        ok = False

    # ---- 4. QQ 下拉里会看到什么 ----
    print("\n[4] QQ 摄像头下拉里会出现的条目（照着名字选）")
    for rec in r.get("results", []):
        label = rec.get("label") or "(无标签)"
        mark = "✅ 有画面" if (rec.get("frames") or 0) > 0 else "⚪ 不可用"
        print(f"    [{rec.get('index')}] {label}   {mark}")
    print()
    print("    选带 'OBS Virtual Camera' 的那条（两条都行，能读到画面）。")
    print("    ⚠️ 通话中切设备**不生效** → 必须完全退出 QQ 再重开，再进通话。")

    print("\n" + "=" * 72)
    print("结论：" + ("✅ 全部通过，QQ 侧应该能推画面（记得选 OBS Virtual Camera + 重开 QQ）"
                       if ok else "❌ 有项没过，按上面标红的排查"))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
