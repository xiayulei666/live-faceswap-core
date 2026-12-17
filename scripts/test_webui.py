"""Web 控制台自验：把每个接口都跑一遍并断言（可重复跑，不看代码靠结果）。

覆盖：
  1. GET  /  页面能打开，含四块卡片的关键字
  2. GET  /api/sources  能列出源脸
  3. GET  /api/state    状态字段齐全
  4. POST /api/upload   上传一张能解码的图（用 assets 里现成的源脸），并拒绝坏文件
  5. POST /api/pipeline/start → 管线起来 → /api/state 里 running=True 且有帧数
  6. POST /api/vcam/start    → 虚拟摄像头起来（没有设备时要明确报错，不许假装成功）
  7. POST /api/vcam/stop     → 停掉
  8. POST /api/pipeline/stop  → 停掉，管线不再 running
  9. 停完之后**摄像头能被重新打开**（这是最常见的翻车点）

用法：
    python scripts\\test_webui.py --port 13008

⚠ 跑之前**必须没有别的换脸管线在跑**（先 stop_webui.bat）：
  同一个摄像头被两个进程同时用，MSMF 会直接 native 崩（退出码 0xC0000102），
  表现为「启动换脸管线」这一项直接失败，后面一片红 —— 那不是 WebUI 的锅，
  是两个进程抢摄像头。2026-12-13 实测在这个状态下跑出过 37/54。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def call(base: str, path: str, body: dict | None = None, timeout: float = 20.0):
    """body=None → GET；否则 POST JSON。返回 (status, text)。"""
    url = base + path
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


class Check:
    def __init__(self):
        self.results: list[bool] = []
        self.skipped: list[str] = []

    def __call__(self, name: str, cond: bool, extra: str = "") -> bool:
        print(("  [PASS] " if cond else "  [FAIL] ") + name + ((" — " + extra) if extra else ""))
        self.results.append(bool(cond))
        return cond

    def skip(self, name: str, why: str) -> None:
        """前提不成立时跳过（比如镜头前没人脸，换脸效果无从比较）。

        **跳过 ≠ 通过**：单独列出来，最后汇报时要看得见。
        """
        print(f"  [SKIP] {name} — {why}")
        self.skipped.append(name)

    def report(self) -> int:
        ok = sum(1 for r in self.results if r)
        print(f"[test] {ok}/{len(self.results)} 通过"
              + (f"，{len(self.skipped)} 条跳过" if self.skipped else ""))
        for s in self.skipped:
            print(f"       跳过：{s}")
        return 0 if ok == len(self.results) else 1


def camera_free() -> bool:
    """摄像头能不能被重新打开（停了之后必须能开）。"""
    try:
        import cv2

        cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
        ok = cap.isOpened()
        cap.release()
        return ok
    except Exception:  # noqa: BLE001
        return False


def fetch_jpeg(url: str, timeout: float = 20.0) -> bytes:
    """从 MJPEG 流里取第一帧的 JPEG 字节（multipart/x-mixed-replace）。"""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            buf = b""
            while len(buf) < 1 << 20:
                chunk = r.read(16384)
                if not chunk:
                    break
                buf += chunk
                if b"Content-Length:" in buf:
                    head, _, rest = buf.partition(b"\r\n\r\n")
                    length = None
                    for line in head.split(b"\r\n"):
                        if line.lower().startswith(b"content-length:"):
                            length = int(line.split(b":", 1)[1].strip())
                    if length and len(rest) >= length:
                        return rest[:length]
            return buf
    except Exception:  # noqa: BLE001
        return b""


def mean_abs_diff(jpg_a: bytes, jpg_b: bytes) -> float:
    """两张 JPEG 的平均逐像素差（判断「画面真的变了」用）。"""
    if not jpg_a or not jpg_b:
        return 0.0
    try:
        import cv2
        import numpy as np

        a = cv2.imdecode(np.frombuffer(jpg_a, np.uint8), cv2.IMREAD_COLOR)
        b = cv2.imdecode(np.frombuffer(jpg_b, np.uint8), cv2.IMREAD_COLOR)
        if a is None or b is None:
            return 0.0
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
        return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))
    except Exception:  # noqa: BLE001
        return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=13008)
    ap.add_argument("--source", default="source_face_front.jpg")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    ck = Check()

    # 0) 先把可能残留的跑的都停掉
    call(base, "/api/vcam/stop", {})
    call(base, "/api/pipeline/stop", {})
    time.sleep(2)

    # 1) 页面
    st, txt = call(base, "/")
    ck("页面可打开", st == 200 and "live-faceswap 控制台" in txt, f"HTTP {st}")
    for kw in ("选人脸", "人脸替换", "虚拟摄像头", "预览"):
        ck(f"页面含「{kw}」", kw in txt)

    # 2) 源脸列表
    st, txt = call(base, "/api/sources")
    srcs = json.loads(txt).get("sources", []) if st == 200 else []
    ck("源脸列表非空", len(srcs) >= 3, f"{len(srcs)} 张")
    ck("源脸列表含缩略图地址", all(s.get("url") for s in srcs))
    if srcs:
        st2, raw = call(base, srcs[0]["url"])
        ck("缩略图能取到", st2 == 200 and len(raw) > 100, f"HTTP {st2} {len(raw)}B")

    # 3) 状态字段
    st, txt = call(base, "/api/state")
    state = json.loads(txt) if st == 200 else {}
    ck("状态里有 pipeline/vcam/preview_url",
       all(k in state for k in ("pipeline", "vcam", "preview_url")), str(list(state.keys())))

    # 3.1) 唇音对齐（画面延迟）：档位覆盖 100~3000，改档位真的生效
    lip = state.get("lipsync", {})
    orig_delay = lip.get("video_delay_ms", 0)
    opts = lip.get("options", [])
    ck("唇音对齐档位覆盖 100~3000 ms",
       100 in opts and 3000 in opts and len([o for o in opts if o >= 100]) >= 10,
       str(opts))
    st, txt = call(base, "/api/lipsync/set", {"ms": 700})
    r = json.loads(txt) if st == 200 else {}
    ck("唇音对齐能设到 700 ms", st == 200 and r.get("ok"), str(r.get("message", "")))
    st, txt = call(base, "/api/state")
    got = json.loads(txt).get("lipsync", {}).get("video_delay_ms")
    ck("状态里的画面延迟真的变成 700", got == 700, str(got))
    st, txt = call(base, "/api/lipsync/set", {"ms": 5000})
    got2 = json.loads(txt).get("lipsync", {}).get("video_delay_ms")
    ck("超过 3000 会被钳到 3000", got2 == 3000, str(got2))
    call(base, "/api/lipsync/set", {"ms": orig_delay})   # 还原

    # 3.2) 噪声门限（灵敏度）+ 自己听那一路 + 设备清单（2026-12-15 晚加）
    vstate = state.get("voice", {})
    orig_gate = vstate.get("noise_gate_dbfs", -99.0)   # 测完要还原，别把用户的设置改了
    ck("状态里有噪声门限/输入电平/默认播放设备",
       all(k in vstate for k in ("noise_gate_dbfs", "in_db", "default_output")),
       str(list(vstate.keys())))
    ck("系统默认播放设备读得到（换耳机后页面能看到它变了）",
       bool(vstate.get("default_output")), str(vstate.get("default_output")))
    # ⚠ 回归：2026-12-15 修的 bug —— 拾音清单以前只留"名字带麦克风"的，
    #   插上 EDIFIER 耳机后系统默认采集设备变成「耳机 (EDIFIER …)」，
    #   它被过滤掉了 → 下拉里找不到、也选不了。现在必须能找到。
    sys_default_in = vstate.get("input", {}).get("candidates") or []
    cand_names = [c.get("name", "") for c in sys_default_in]
    ck("拾音清单里有 EDIFIER 耳机这类带麦设备（不再按名字过滤）",
       any("耳机" in n for n in cand_names), str(cand_names))
    ck("拾音清单里还能看到普通麦克风",
       any("麦克风" in n for n in cand_names), str(cand_names))
    st, txt = call(base, "/api/voice/set", {"noise_gate_dbfs": -45, "user": True})
    r = json.loads(txt) if st == 200 else {}
    ck("噪声门限能设成 -45", st == 200 and r.get("ok"), str(r.get("message", "")))
    st, txt = call(base, "/api/state")
    g = json.loads(txt).get("voice", {}).get("noise_gate_dbfs")
    ck("状态里的门限变成 -45", abs(float(g or 0) + 45.0) < 0.01, str(g))
    call(base, "/api/voice/set", {"noise_gate_dbfs": orig_gate, "user": True})  # 还原
    st, txt = call(base, "/api/voice/output2/set", {"device": "default"})
    r = json.loads(txt) if st == 200 else {}
    ck("「自己听」那一路能设成跟随系统默认播放设备",
       st == 200 and r.get("ok"), str(r.get("message", "")))

    # 4) 上传
    src_img = ROOT / "assets" / args.source
    data = src_img.read_bytes() if src_img.exists() else b""
    st, txt = call(base, "/api/upload?name=webui_test_face.jpg", {"x": 1})
    # 上传走的是 raw body，这里用 urllib 直接发字节
    req = urllib.request.Request(base + "/api/upload?name=webui_test_face.jpg", data=data,
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            up = json.loads(r.read().decode("utf-8"))
            ok_up = r.status == 200 and up.get("ok")
    except Exception as e:  # noqa: BLE001
        ok_up, up = False, {"message": str(e)}
    ck("上传合法图片成功", ok_up, str(up.get("message", "")))
    ck("上传的文件真的落盘", (ROOT / "assets" / "webui_test_face.jpg").exists())
    # 上传的名字不匹配 source_face* → 要登记进「已上传」列表，否则上传完在界面里看不见
    st, txt = call(base, "/api/sources")
    names = [f["name"] for f in json.loads(txt).get("sources", [])]
    ck("上传的脸在列表里能看见（上传过就能选）", "webui_test_face.jpg" in names,
       str(names))

    # 坏文件必须被拒
    req = urllib.request.Request(base + "/api/upload?name=bad.jpg", data=b"not-an-image", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            bad = json.loads(r.read().decode("utf-8"))
            ok_bad = not bad.get("ok")
    except urllib.error.HTTPError as e:
        ok_bad = True
    except Exception:  # noqa: BLE001
        ok_bad = False
    ck("坏文件被拒绝", ok_bad)

    # 5) 启停管线
    st, txt = call(base, "/api/pipeline/start",
                    {"source": "webui_test_face.jpg", "enhance": False, "trt": False,
                     "width": 1280, "height": 720})
    r = json.loads(txt) if st == 200 else {}
    ck("启动换脸管线", st == 200 and r.get("ok"), str(r.get("message", "")))
    time.sleep(8)
    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    p = state.get("pipeline", {})
    ck("管线状态 running=True", p.get("running") is True)
    ck("管线在出帧（frames>0）", (p.get("stats") or {}).get("frames", 0) > 0,
       str((p.get("stats") or {}).get("frames")))
    ck("预览地址指向 MJPEG 流", state.get("preview_url", "").endswith("/stream"), state.get("preview_url", ""))

    # 6) 虚拟摄像头
    st, txt = call(base, "/api/vcam/start", {"device": "", "width": 1280, "height": 720, "fps": 30})
    r = json.loads(txt) if st == 200 else {}
    vcam_ok = r.get("ok")
    time.sleep(4)
    st, txt = call(base, "/api/state")
    v = json.loads(txt).get("vcam", {})
    if vcam_ok:
        ck("虚拟摄像头在推流", v.get("running") is True, str(v.get("device")))
        ck("推流有帧数", (v.get("stats") or {}).get("frames_sent", 0) > 0,
           str((v.get("stats") or {}).get("frames_sent")))
    else:
        ck("没有虚拟摄像头设备时必须明确报错（不许假装成功）",
           "ok" in r and not vcam_ok, str(r.get("message", ""))[:80])

    # 7) 关虚拟摄像头
    st, txt = call(base, "/api/vcam/stop", {})
    ck("关闭虚拟摄像头", json.loads(txt).get("ok") is True if st == 200 else False)
    time.sleep(2)
    st, txt = call(base, "/api/state")
    ck("虚拟摄像头确实停了", json.loads(txt).get("vcam", {}).get("running") is False)

    # 8) 停管线
    st, txt = call(base, "/api/pipeline/stop", {})
    ck("停止换脸管线", json.loads(txt).get("ok") is True if st == 200 else False)
    time.sleep(3)
    st, txt = call(base, "/api/state")
    ck("管线确实停了", json.loads(txt).get("pipeline", {}).get("running") is False)
    # 管线没在跑时，「连输出一起翻」必须被拒（这一档是管线在最终画面上翻）
    st, txt = call(base, "/api/flip/set", {"mode": "output"})
    r = json.loads(txt) if st == 200 else {}
    ck("管线没跑时不能切「连输出一起翻」", r.get("ok") is False, str(r.get("message", ""))[:60])

    # 9) 摄像头能重新打开
    time.sleep(2)
    ck("停完之后摄像头能重新打开", camera_free())

    # 10) 页面里有「固定的虚拟摄像头预览区」
    st, txt = call(base, "/")
    ck("页面含「预览区」", "预览区" in txt)
    ck("页面含「在页面里预览这个虚拟摄像头」", "在页面里预览这个虚拟摄像头" in txt)
    ck("页面含「切到：设备回路」", "切到：设备回路" in txt)
    ck("页面含「翻转」按钮", 'id="btnFlip"' in txt and "翻转：不翻转" in txt)
    ck("页面含三档说明", "只翻我看的预览" in txt and "连输出一起翻" in txt)
    ck("页面含「预览弹窗」按钮", 'id="btnPopup"' in txt and "预览弹窗" in txt)

    # 10b) 预览弹窗页面（独立小窗口用的那个页面）
    st, txt = call(base, "/popup")
    ck("弹窗页面可打开", st == 200 and "live-faceswap 预览弹窗" in txt, f"HTTP {st}")
    ck("弹窗页面有画面容器", 'id="pimg"' in txt)
    ck("弹窗页面有关闭按钮", 'id="pclose"' in txt and "关闭" in txt)
    ck("弹窗页面有状态区（源/FPS/翻转）",
       all(k in txt for k in ('id="psrc"', 'id="pfps"', 'id="pflip"')))

    # 11) 状态字段：swap / loopback
    st, txt = call(base, "/api/state")
    state = json.loads(txt) if st == 200 else {}
    ck("状态里有 swap/loopback/loopback_url",
       all(k in state for k in ("swap", "loopback", "loopback_url")), str(list(state.keys())))

    # 12) 换脸开关（直通模式）：不重启管线就能切
    st, txt = call(base, "/api/pipeline/start",
                    {"source": "webui_test_face.jpg", "enhance": False, "trt": False,
                     "width": 1280, "height": 720})
    r = json.loads(txt) if st == 200 else {}
    ck("再次启动管线", r.get("ok") is True, str(r.get("message", "")))
    time.sleep(8)
    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    ck("刚启动时换脸是开的", state.get("swap", {}).get("enabled") is True,
       str(state.get("swap")))
    swap_frames_1 = (state.get("pipeline", {}).get("stats") or {}).get("frames", 0)

    jpg_swap = fetch_jpeg(state["preview_url"])
    ck("换脸中：预览流能取到 JPEG", len(jpg_swap) > 1000, f"{len(jpg_swap)}B")

    st, txt = call(base, "/api/swap/set", {"on": False})
    ck("关闭换脸（切直通）", json.loads(txt).get("ok") is True if st == 200 else False)
    time.sleep(3)
    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    ck("状态变成 passthrough", state.get("swap", {}).get("passthrough") is True,
       str(state.get("swap")))
    ck("直通时管线**没停**（还在出帧）", state.get("pipeline", {}).get("running") is True
       and (state.get("pipeline", {}).get("stats") or {}).get("frames", 0) > swap_frames_1,
       f"{swap_frames_1} → {(state.get('pipeline', {}).get('stats') or {}).get('frames')}")
    jpg_pass = fetch_jpeg(state["preview_url"])
    ck("直通中：预览流仍能取到 JPEG（画面切到原始）", len(jpg_pass) > 1000, f"{len(jpg_pass)}B")
    # ⚠ 镜头前**没有人脸**时，这两张图本来就该几乎一样（没有脸可换）→
    # 这条断言的前提不成立，要跳过，不能判成失败。
    # （人脸命中率要跟帧率一起看，同一个道理：没人脸走快路径，数字不能当换脸效果）
    hit = (state.get("pipeline", {}).get("stats") or {}).get("face_hit_rate")
    if hit is None or hit <= 0:
        ck.skip("直通画面与换脸画面确实不同（画面在两者间切换）",
                f"镜头前没有人脸（face_hit_rate={hit}）→ 画面本来就该一样，这条不适用")
    else:
        ck("直通画面与换脸画面确实不同（画面在两者间切换）",
           jpg_swap and jpg_pass and mean_abs_diff(jpg_swap, jpg_pass) > 0.5,
           f"平均像素差 {mean_abs_diff(jpg_swap, jpg_pass):.3f}（人脸命中率 {hit}）")

    st, txt = call(base, "/api/swap/set", {"on": True})
    ck("恢复换脸", json.loads(txt).get("ok") is True if st == 200 else False)
    time.sleep(2)

    # 12b) 左右翻转三档（管线在跑的时候切）
    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    ck("状态里有 flip.mode", "flip" in state and "mode" in state.get("flip", {}),
       str(state.get("flip")))
    flag = ROOT / "outputs" / "flip.flag"
    st, txt = call(base, "/api/flip/set", {"mode": "preview"})
    r = json.loads(txt) if st == 200 else {}
    ck("切到「只翻我看的预览」", r.get("ok") is True, str(r.get("message", ""))[:80])
    ck("开关文件写的是 preview", flag.exists() and flag.read_text(encoding="utf-8").strip() == "preview",
       flag.read_text(encoding="utf-8").strip() if flag.exists() else "文件不存在")
    time.sleep(2)
    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    ck("状态里档位变成 preview", state.get("flip", {}).get("mode") == "preview",
       str(state.get("flip")))
    ck("管线这一档不动画面（管线报的档位是 preview）",
       (state.get("pipeline", {}).get("stats") or {}).get("flip_mode") == "preview",
       str((state.get("pipeline", {}).get("stats") or {}).get("flip_mode")))
    ck("切档位没有停管线", state.get("pipeline", {}).get("running") is True)
    ck("preview 档预览流照样出图", len(fetch_jpeg(state["preview_url"])) > 1000)

    st, txt = call(base, "/api/flip/set", {"mode": "output"})
    r = json.loads(txt) if st == 200 else {}
    ck("切到「连输出一起翻」", r.get("ok") is True, str(r.get("message", ""))[:80])
    time.sleep(2)
    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    ck("管线报自己是 output 档（管线真的读到了开关）",
       (state.get("pipeline", {}).get("stats") or {}).get("flip_mode") == "output",
       str((state.get("pipeline", {}).get("stats") or {}).get("flip_mode")))
    jpg_flip = fetch_jpeg(state["preview_url"])
    ck("output 档预览流照样出图", len(jpg_flip) > 1000, f"{len(jpg_flip)}B")

    st, txt = call(base, "/api/flip/set", {"mode": "bogus"})
    r = json.loads(txt) if st == 200 else {}
    ck("乱写的档位要被拒", r.get("ok") is False, str(r.get("message", ""))[:60])

    st, txt = call(base, "/api/flip/set", {"mode": "none"})
    ck("切回「不翻转」", json.loads(txt).get("ok") is True if st == 200 else False)

    # 13) 设备回路预览（读回虚拟摄像头）
    st, txt = call(base, "/api/vcam/preview/start", {"device": "", "width": 1280, "height": 720})
    r = json.loads(txt) if st == 200 else {}
    if r.get("ok"):
        ck("设备回路预览已启动", True, r.get("message", ""))
        time.sleep(6)
        st, txt = call(base, "/api/state")
        state = json.loads(txt)
        ck("状态里 loopback.running=True", state.get("loopback", {}).get("running") is True)
        ck("设备回路有读到的帧", (state.get("loopback", {}).get("stats") or {}).get("frames", 0) > 0,
           str((state.get("loopback", {}).get("stats") or {}).get("frames")))
        jpg_lb = fetch_jpeg(state["loopback_url"])
        ck("设备回路能取到 JPEG", len(jpg_lb) > 1000, f"{len(jpg_lb)}B")
        st, txt = call(base, "/api/vcam/preview/stop", {})
        ck("停止设备回路预览", json.loads(txt).get("ok") is True if st == 200 else False)
        time.sleep(2)
        st, txt = call(base, "/api/state")
        ck("设备回路确实停了", json.loads(txt).get("loopback", {}).get("running") is False)
    else:
        # 没有可用的虚拟摄像头设备时，必须给明确的人话错误，不许假装成功
        ck("没有设备时设备回路预览必须明确报错", "ok" in r and not r.get("ok"),
           str(r.get("message", ""))[:100])

    # 14) 切换面孔（完全停止 + 选新脸 + 重启换脸）
    st, txt = call(base, "/api/state")
    state = json.loads(txt)
    st, txt = call(base, "/api/sources")
    names = [f["name"] for f in json.loads(txt).get("sources", [])]
    cur = state.get("pipeline", {}).get("source")
    if len(names) >= 2:
        target = None
        for n in names:
            if n != cur:
                target = n
                break
        st, txt = call(base, "/api/face/switch", {"source": target})
        r = json.loads(txt) if st == 200 else {}
        ck("切换面孔成功", r.get("ok") is True, str(r.get("message", ""))[:90])
        time.sleep(2)
        st, txt = call(base, "/api/state")
        state = json.loads(txt)
        ck("切换后管线用的是新脸", state["pipeline"].get("source") == target,
           f"{cur} → {state['pipeline'].get('source')}")
        ck("切换后管线仍在跑", state["pipeline"].get("running") is True)
        ck("切换后仍在出帧", (state["pipeline"].get("stats") or {}).get("frames", 0) > 0)
    else:
        ck("源脸够多才能测切换", False, f"只有 {len(names)} 张")

    # 15) 面孔管理：删除 + 撤销
    st, txt = call(base, "/api/sources")
    faces = json.loads(txt).get("sources", [])
    names = [f["name"] for f in faces]
    st, txt = call(base, "/api/state")
    cur = json.loads(txt).get("pipeline", {}).get("source")
    victim = None
    for n in reversed(names):
        if n != cur and n != "source_face_front.jpg":
            victim = n
            break
    if not victim:
        ck("有可删的面孔可测", False)
    else:
        vp = ROOT / "assets" / victim
        before_bytes = vp.read_bytes() if vp.exists() else b""
        st, txt = call(base, "/api/face/delete", {"name": victim})
        r = json.loads(txt) if st == 200 else {}
        ck("删除面孔成功", r.get("ok") is True, str(r.get("message", ""))[:90])
        ck("文件已从 assets 移走（没真删）", not vp.exists())
        st, txt = call(base, "/api/sources")
        ck("列表里已经没有这张脸", victim not in [f["name"] for f in json.loads(txt).get("sources", [])])
        ck("给出了可撤销的回收站记录", bool(r.get("trash")))
        st, txt = call(base, "/api/face/undo", {"trash": r.get("trash", "")})
        ru = json.loads(txt) if st == 200 else {}
        ck("撤销删除成功", ru.get("ok") is True, str(ru.get("message", ""))[:60])
        ck("文件回来了且内容一模一样", vp.exists() and vp.read_bytes() == before_bytes)

    # 15b) 变声（2026-12-15 换成 **RVC 变声服务**，端口 14101）：
    #      只测**接口与页面**，不真的开实时会话
    #      （真开会占麦克风 + 占 GPU + 加载模型 6 秒，还会搅乱这一轮的帧率数据；
    #        链路级实测见 README §9.13 与 scripts\diag_rvc_b1.py）
    st, txt = call(base, "/api/voice/voices")
    r = json.loads(txt) if st == 200 else {}
    ck("变声音色表能取到", st == 200 and isinstance(r.get("voices"), list),
       f"HTTP {st}")
    ck("音色表带 name/backend/label",
       all(all(k in v for k in ("name", "backend", "label")) for v in r.get("voices", [])),
       str(r.get("voices", []))[:120])
    ck("音色是 RVC 后端", all(v.get("backend") == "rvc" for v in r.get("voices", [])),
       str([v.get("backend") for v in r.get("voices", [])][:8]))
    ck("给出变声服务是否在跑", isinstance(r.get("service_running"), bool),
       str(r.get("service_running")))
    ck("给出聊天软件要选的设备", r.get("chat_device") == "Voicemeeter Out B1",
       str(r.get("chat_device")))

    st, txt = call(base, "/api/state")
    state = json.loads(txt) if st == 200 else {}
    v0 = state.get("voice") or {}
    ck("状态里有 voice 段", "running" in v0, str(list(v0))[:120])
    ck("状态里有变声后端标记", v0.get("backend") == "rvc", str(v0.get("backend")))
    ck("状态里有实时统计（每块耗时/欠载/丢弃）",
       "stats" in v0 and "avg_proc_ms" in (v0.get("stats") or {}),
       str(list(v0.get("stats") or {}))[:120])
    ck("状态里有变调半音", "pitch" in v0, str(v0.get("pitch")))

    # 不存在的音色 → 必须报错
    st, txt = call(base, "/api/voice/set", {"model": "__不存在的音色__", "user": True})
    r = json.loads(txt) if st == 200 else {}
    ck("不存在的音色被拒", r.get("ok") is False, str(r.get("message", ""))[:80])

    # 没有「用户操作」标记的请求 → 一律不执行（防页面自己把变声开起来）
    st, txt = call(base, "/api/voice/set", {"model": "TalkTalkAI"})
    r = json.loads(txt) if st == 200 else {}
    ck("没有用户操作标记的换音色请求被拒（防页面自启变声）",
       r.get("ok") is False, str(r.get("message", ""))[:90])
    st, txt = call(base, "/api/voice/start", {})
    r = json.loads(txt) if st == 200 else {}
    ck("没有用户操作标记的启动请求被拒", r.get("ok") is False,
       str(r.get("message", ""))[:90])

    # 停变声：本来就没在跑时也要给出明确结果（不能假装成功）
    st, txt = call(base, "/api/voice/stop", {})
    r = json.loads(txt) if st == 200 else {}
    ck("停变声有明确结果", "ok" in r, str(r)[:100])

    st, txt = call(base, "/")
    ck("页面含变声下拉框", 'id="voiceSel"' in txt)
    ck("页面含变调滑块（半音）", 'id="rvcPitch"' in txt and "半音" in txt)
    ck("页面含音色相似度滑块", 'id="rvcRate"' in txt)
    ck("页面含右栏页签（变声 / 试听）", 'id="vtabs"' in txt and "试听" in txt)
    ck("页面写明 B1 母线", "Voicemeeter Out B1" in txt)
    ck("页面不再有「直接处理」卡", 'id="dspPitch"' not in txt and "直接处理" not in txt)
    ck("页面不再有「声音样本」卡", 'id="voiceList"' not in txt and "声音样本" not in txt)
    ck("页面含「虚拟麦克风」下拉", 'id="voiceOut"' in txt and "虚拟麦克风" in txt)
    ck("页面含变声启停按钮", 'id="btnVoiceToggle"' in txt and 'id="btnVoiceStop"' in txt)

    # 虚拟麦克风 / 拾音设备 / 试听源
    st, txt = call(base, "/api/voice/outputs")
    r = json.loads(txt) if st == 200 else {}
    ck("能列出虚拟声卡输出线", st == 200 and isinstance(r.get("outputs"), list),
       f"HTTP {st}")
    ck("给出当前用的虚拟线", bool(r.get("current")), str(r.get("current")))

    st, txt = call(base, "/api/voice/monitor/sources")
    r = json.loads(txt) if st == 200 else {}
    keys = [s.get("key") for s in r.get("sources", [])]
    ck("有「变声后」监听源", "converted" in keys, str(keys))
    ck("有「原声」监听源", any(str(k).startswith("mic") for k in keys), str(keys))

    st, txt = call(base, "/api/voice/output/set", {"device": "__不存在的虚拟线__"})
    r = json.loads(txt) if st == 200 else {}
    ck("不存在的虚拟线被拒", r.get("ok") is False, str(r.get("message", ""))[:80])

    st, txt = call(base, "/api/voice/input/set", {"device": "__不存在的设备__"})
    r = json.loads(txt) if st == 200 else {}
    ck("不存在的拾音设备被拒", r.get("ok") is False, str(r.get("message", ""))[:80])

    st, txt = call(base, "/api/voice/monitor/start", {"source": "__不存在的源__"})
    r = json.loads(txt) if st == 200 else {}
    ck("不存在的监听源被拒", r.get("ok") is False, str(r.get("message", ""))[:80])

    st, txt = call(base, "/audio-worklet.js")
    ck("AudioWorklet 模块能取到", st == 200 and "registerProcessor" in txt, f"HTTP {st}")

    st, txt = call(base, "/")
    ck("页面含「试听」控件",
       all(k in txt for k in ('id="monSel"', 'id="btnMonStart"', 'id="btnMonStop"', "试听")))

    # 16) 收尾：管线停掉，摄像头释放
    call(base, "/api/vcam/preview/stop", {})
    call(base, "/api/vcam/stop", {})
    call(base, "/api/pipeline/stop", {})
    time.sleep(3)
    st, txt = call(base, "/api/state")
    ck("收尾：管线确实停了", json.loads(txt).get("pipeline", {}).get("running") is False)
    ck("收尾：换脸开关已清掉（不会留下脏状态）",
       not (ROOT / "outputs" / "swap_on.flag").exists())
    time.sleep(2)
    ck("收尾：摄像头能重新打开", camera_free())

    # 测试自己上传的文件别留在源脸列表里
    leftover = ROOT / "assets" / "webui_test_face.jpg"
    if leftover.exists():
        leftover.unlink()
    reg = ROOT / "outputs" / "uploaded_faces.json"
    if reg.exists():
        try:
            left = [n for n in json.loads(reg.read_text(encoding="utf-8"))
                    if n != "webui_test_face.jpg"]
            reg.write_text(json.dumps(left, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass

    return ck.report()


if __name__ == "__main__":
    sys.exit(main())
