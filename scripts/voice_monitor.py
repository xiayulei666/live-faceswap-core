#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""把某个音频设备的实时声音流给网页听（页面里的「试听」功能）。

用途：换脸那边有「预览区」，变声这边对应的就是「试听」——
  · 监听**原声**：采集麦克风（实测和变声链路可以同时开，不冲突）
  · 监听**变声后**：采集 Voicemeeter Out B1 母线

**必须用带 sounddevice 的解释器跑**（变声项目的 `.venv-rvc`）：
    C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\voice_monitor.py ^
        --device "Voicemeeter Out B1" --port 13006

传输方式：HTTP chunked **裸 PCM**（s16le / 48kHz / 单声道），
网页端用 fetch + AudioWorklet 播（这样不会有 WAV 解码的坑，也不会有片段间的缝隙）。

注意：采集端只**读**设备，不改任何系统设置。

--------------------------------------------------------------------------
2026-12-15「只监听原声也严重抖动」的最终定位与修法（请先读这一段）
--------------------------------------------------------------------------
抖动的本质不是"速率对不上"，而是**送达节奏忽快忽慢**：

  实测（scripts\diag_mon_jitter.py，15 秒窗口）：
      到达间隔 p10=0 ms、p50=10 ms、p90=50 ms、max=50.9 ms，
      >40 ms 的空洞 192 次（共 8.6 秒）。
  这个节奏和 Windows 采集端的交付节奏**一模一样**
  （回调间隔中位 0.2 ms、p95 50 ms —— 一个周期吐一批）。

  为什么以前会抖：发送端是"有多少发多少"，浏览器缓冲水位常驻在 0，
  每来一个 50 ms 的空洞，缓冲就被抽干一次 → 欠载(underrun) → 咔哒 → 抖动。

  为什么"提前发 KEEP_AHEAD"没用：内容还没被采集到就不可能先发出去，
  提前发只会把**匀速发送**这个唯一的平滑手段破坏掉（目标时刻永远在过去
  → 变成"来多少发多少" → 突发原样透传）。

  现在的做法（标准的 jitter buffer）：
  ① 服务端留一段**常驻缓冲**（BACKLOG），内容比"当下"落后 BACKLOG 秒；
     采集端出现 50 ms 空洞时，发送端从缓冲里继续发 → 送达节奏是平的。
  ② 浏览器那侧再留一段**起播缓冲**（BURST）：连接时一次性把 BURST 个样本
     发过去，把浏览器缓冲填起来；之后按内容速率匀速发。
  ③ 缓冲深度按**实测的采集空洞**自适应（3 倍最坏空洞 + 100 ms 兜底）。
  ④ 代价是延迟：延迟 ≈ BACKLOG + BURST（默认 200 + 200 = 400 ms）。
     这是"用延迟换平滑"，自己听自己时完全可接受。
"""
from __future__ import annotations

import argparse
import collections
import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


RATE = 48000
CHANNELS = 1
# 采集块大小（样本）。1024 → 每块 21.3 ms。
BLOCK = 1024

# ---------------------------------------------------------------------------
# 抖动缓冲（jitter buffer）参数 —— 2026-12-15 重写
# ---------------------------------------------------------------------------
# 环形缓冲：不管有没有客户端，采集到的内容都留在最近 RING_BLOCKS 块里，
# 新客户端连上来时从这里取"起播缓冲"和"常驻缓冲"。
RING_BLOCKS = 64            # 64 块 × 21.3 ms ≈ 1.36 秒

# 起播缓冲（BURST）：连接时**一次性**发给浏览器的样本数。
# 作用：把浏览器那侧的缓冲一次性填起来，之后服务端匀速发，
# 浏览器就一直有 ~200 ms 的余量，网络/主线程卡一下也不会断流。
BURST_SAMPLES = 9600       # 200 ms

# 常驻缓冲（BACKLOG）：服务端自己留着的、比"当下"落后这么多秒的内容。
# 采集端出现空洞（实测最长 51 ms）时，发送端从这里继续发 → 送达节奏是平的。
BACKLOG_MIN = 9600         # 最小 200 ms
BACKLOG_MAX = 24000        # 最大 500 ms
BACKLOG_GAP_GAIN = 3.0     # 按"实测最坏采集空洞"的 3 倍留
BACKLOG_BASE = 4800        # 再加 100 ms 固定兜底

# 客户端队列上限 = 常驻缓冲 + 余量。超了才丢最旧的（丢最旧会造成内容空洞，
# 属于"最后手段"，正常情况下永远用不到）。
QUEUE_SLACK = 9600          # 200 ms

# 采集回调间隔的统计窗口（个数）。400 个回调 ≈ 6 秒左右。
GAP_WINDOW = 400


def _find_input(name: str) -> int:
    import sounddevice as sd

    devs = sd.query_devices()
    if name.lower() == "auto":
        cands = [i for i, d in enumerate(devs)
                 if d["max_input_channels"] > 0 and d["name"] != "Microsoft 声音映射器 - Input"]
        if not cands:
            raise RuntimeError("没有可用的采集设备")
        return cands[0]
    for i, d in enumerate(devs):
        if name.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i
    raise RuntimeError(f"找不到采集设备：{name}")


class RateAdapter:
    """把设备送来的样本流，**精确**重采样成目标速率。

    为什么必须有（2026-12-15 实测，这是"原声也抖"的第二个根因）：
      麦克风声明 48000 Hz，实际送来的是**忽快忽慢**的（实测每秒在
      47720 ~ 48190 之间跳，平均 ≈ 47950）。
      发送端是"按内容时间轴匀速发送"的（48000 样本/秒），
      而**内容**只以平均 47950 样本/秒的速度到来
      → 发得比内容快 → 越欠越多 → 浏览器的缓冲被慢慢抽干 → 断流 → 抖动。

    做法：在采集回调里做**流式线性重采样**，
      输入速率用实测值，输出严格是 RATE 样本/秒
      → "内容时间轴"和"真实时间"严格一致。

    速率怎么估（这一步很容易估错，踩过坑）：
      · **输入速率**用最近 10 秒的**截尾平均**（去掉最大最小）——
        原来用中位数，2026-12-15 实测中位数比均值高 0.3%
        （设备一秒一秒的速率分布是**偏斜**的：中位数 ≠ 均值），
        结果输出速率只有 47,879/s 而不是 48,000/s，
        浏览器缓冲就以 ~3 ms/s 慢慢漏干 —— 听 1 分钟没事，听 10 分钟又抖。
      · **输出速率直接闭环**（2026-12-15 加）：每 4 秒量一次真实输出速率，
        误差积分进 ratio（增益 0.15，限幅 ±0.5%）。
        这样不管设备多慢多抖，输出都收敛到正好 48,000 样本/秒。
      · **限幅在 ±3%**：设备本来就在 ±0.5% 以内，
        超出这个范围的测量一定是假的（启动瞬态、别的程序抢设备）。
      · 起步阶段（前几秒）比例保持 1.0 → 输出速率 = 输入速率，
        误差只有 0.1%，浏览器 1 秒的缓冲扛得住。

    为什么用线性插值而不是 resample_poly：
      修正量只有 0.5% 左右，线性插值的误差远小于听阈；
      而且线性插值是**流式**的（状态跨块保留），不会在块边界出现相位跳变。
    """

    RATIO_MIN = 0.97        # 比例限幅（设备实际就在 ±0.5% 以内）
    RATIO_MAX = 1.03
    CORR_MAX = 0.02         # 闭环修正上限 ±2%
    CORR_TAU = 10.0         # 闭环时间常数（秒）：误差按 1/10 的比例摊到未来
    CORR_SMOOTH = 0.08      # 比例变化的平滑系数（每块一次）

    def __init__(self, out_rate: int = RATE, window: float = 10.0):
        self.out_rate = out_rate
        self.window = window
        self.buf = np.zeros(0, dtype=np.float32)
        self.pos = 0.0        # 读位置（浮点，在 buf 里）
        self.frac = 0.0       # 输出个数的小数累计
        self.in_samples = 0   # 本秒内收到的样本数
        self.sec_t0 = time.perf_counter()
        self.rates: collections.deque = collections.deque(maxlen=10)
        self.base_ratio = 1.0     # 由输入速率估出来的比例
        self.corr = 0.0            # 闭环修正（正=送少了，要往回补）
        self.ratio = 1.0      # 输入样本 / 输出样本（最终生效的）
        self.in_rate = float(out_rate)
        # 闭环对账用的累计量
        self._t_ref: float | None = None
        self._produced = 0
        self._out_window = 0
        self._out_t0 = time.perf_counter()
        self.out_rate_measured = float(out_rate)

    def _update_ratio(self) -> None:
        """每秒更新一次输入速率估计（基准比例）。"""
        now = time.perf_counter()
        dt = now - self.sec_t0
        if dt < 1.0:
            return
        rate = self.in_samples / dt
        self.in_samples = 0
        self.sec_t0 = now
        if not (1000.0 < rate < 192000.0):
            return                       # 明显不合理的测量，丢掉
        self.rates.append(rate)
        if len(self.rates) >= 3:
            rs = sorted(self.rates)
            # 截尾平均：去掉最大最小 → 既抗离群值，又不像中位数那样有偏
            core = rs[1:-1] if len(rs) >= 4 else rs
            med = sum(core) / len(core)
            self.base_ratio = max(self.RATIO_MIN, min(self.RATIO_MAX, med / self.out_rate))
            self.in_rate = med

    def _close_loop(self, n_out: int) -> None:
        """闭环：让**输出**速率正好等于 out_rate。

        做法是**累计误差积分**，不是逐窗比较：
          理想产出 = 已经过去的墙钟时间 × 48000
          实际产出 = 真正吐出来的样本数
          差多少，就按 1/CORR_TAU 的比例往回补。
        为什么不用逐窗比较（2026-12-15 踩过）：
          Windows 的采集是突发式的，一秒一秒的产出量会上下跳 ±500 样本，
          逐窗比较等于拿噪声当误差 → 修正量乱跳 → 输出速率反而稳不住
          （实测卡在 48,270/s，比 48,000 高 0.56%）。
          累计误差把噪声全滤掉了，稳态误差 → 0。
        """
        now = time.perf_counter()
        self._out_window += n_out
        odt = now - self._out_t0
        if odt >= 1.0:
            self.out_rate_measured = self._out_window / odt
            self._out_window = 0
            self._out_t0 = now

        if self._t_ref is None:
            # 等速率估计稳定了再开始对账（起播那几秒设备还没跑满）
            if len(self.rates) >= 3:
                self._t_ref = now
                self._produced = n_out
            return
        self._produced += n_out
        elapsed = now - self._t_ref
        deficit = elapsed * self.out_rate - self._produced     # >0 = 送少了
        target = max(-self.CORR_MAX, min(self.CORR_MAX,
                                         deficit / (self.out_rate * self.CORR_TAU)))
        self.corr += self.CORR_SMOOTH * (target - self.corr)
        # 送少了（corr>0）→ 比例调小 → 每个输入样本产出更多
        self.ratio = max(self.RATIO_MIN,
                         min(self.RATIO_MAX, self.base_ratio * (1.0 - self.corr)))

    def process(self, x: np.ndarray) -> np.ndarray:
        """喂进一块输入，返回该产出的输出样本（可能比输入多或少）。"""
        x = np.asarray(x, dtype=np.float32)
        self.in_samples += x.size
        self._update_ratio()
        if x.size:
            self.buf = np.concatenate([self.buf, x])
        # 每个输入样本能产出多少输出（rate>out 时要复制，rate<out 时要抽稀）
        want = (x.size / self.ratio if self.ratio > 0 else 0.0) + self.frac
        n_out = int(want)
        self.frac = want - n_out
        # 需要多少输入才够 n_out 个输出（多留 1 个用于插值）
        need = self.pos + n_out * self.ratio + 1.0
        if need > len(self.buf):
            # 输入不够（采集卡住了）→ 只产出已有的部分，剩下的这一轮不产
            n_out = int(max(0.0, (len(self.buf) - 1.0 - self.pos)) / self.ratio)
            self.frac = 0.0
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        idx = self.pos + np.arange(n_out) * self.ratio
        i0 = np.floor(idx).astype(np.int64)
        fr = (idx - i0).astype(np.float32)
        out = self.buf[i0] * (1.0 - fr) + self.buf[i0 + 1] * fr
        # 更新状态：丢掉已经用掉的输入
        self.pos = float(idx[-1]) + self.ratio
        cut = int(self.pos)
        if cut > 0:
            self.buf = self.buf[cut:]
            self.pos -= cut
        self._close_loop(out.size)
        return out.astype(np.float32)


class ClientQueue:
    """某个客户端的"待发队列"：按**样本数**计量，超上限丢最旧的。

    为什么要自己写（而不是 queue.Queue）：
      · queue.Queue 的上限是"块数"，而我们要控制的是**缓冲深度（毫秒）**；
      · 需要能随时问"现在还剩多少样本"（发送端用它做闭环调节）；
      · 丢最旧的时候不能把"常驻缓冲"整块丢掉（会造成一段内容空洞）。

    深度调节靠调用方（发送端）控制速度，这里只负责不越界。
    """

    def __init__(self, max_samples: int):
        self.max_samples = max_samples
        self._chunks: collections.deque = collections.deque()
        self._samples = 0
        self._cond = threading.Condition()
        # 服务端**自己**的写节奏统计（排除 TCP 合批/客户端读取节奏的干扰）：
        # 送达抖动到底是我们发得不匀，还是网络/客户端读得不匀，看这个。
        self.write_gaps: collections.deque = collections.deque(maxlen=200)
        self.last_write = 0.0

    def note_write(self, now: float) -> None:
        if self.last_write:
            self.write_gaps.append(now - self.last_write)
        self.last_write = now

    def write_gap_stats(self) -> dict:
        if not self.write_gaps:
            return {"n": 0}
        g = sorted(self.write_gaps)
        def pct(p: float) -> float:
            k = min(len(g) - 1, max(0, int(round(p / 100 * (len(g) - 1)))))
            return round(g[k] * 1000, 1)
        return {"n": len(g), "p50": pct(50), "p95": pct(95), "max": round(g[-1] * 1000, 1)}

    def put(self, data: bytes) -> None:
        n = len(data) // 2
        with self._cond:
            self._chunks.append(data)
            self._samples += n
            while self._samples > self.max_samples and len(self._chunks) > 1:
                old = self._chunks.popleft()
                self._samples -= len(old) // 2
            self._cond.notify()

    def get(self, timeout: float = 1.0) -> bytes:
        with self._cond:
            if not self._chunks:
                self._cond.wait(timeout)
            if not self._chunks:
                return b""
            data = self._chunks.popleft()
            self._samples -= len(data) // 2
            return data

    def samples(self) -> int:
        with self._cond:
            return self._samples

    def close(self) -> None:
        with self._cond:
            self._chunks.clear()
            self._samples = 0
            self._cond.notify_all()


class Capture:
    """后台采集线程：把 PCM 块塞进队列。

    **每个客户端有自己的队列**（2026-12-14 修）：
    原来所有 /pcm 客户端共用一个 queue，于是两个客户端各拿一半音频 ——
    实测单客户端能收到 48000 样本/秒，双客户端就只剩 24033 样本/秒
    （正好一半），浏览器按 48000 播放就会越播越慢，延迟雪崩 + 断续。
    现在每个连接各自一份，互不干扰。
    """

    def __init__(self, device: str):
        self.device = device
        self.peak = 0.0
        self.blocks = 0
        self.samples = 0          # 累计采集样本数（用来核对真实速率）
        self.out_samples = 0      # 累计**输出**样本数（重采样之后）
        self.sent_samples = 0     # 累计**发出**的样本数（发送端核对用）
        self.error = ""
        self._stream = None
        self._lock = threading.Lock()
        self._clients: list[ClientQueue] = []
        # 滚动缓冲：不管有没有客户端，采集到的都留在最近 RING_BLOCKS 块里，
        # 新客户端连上来时从这里取"起播缓冲"和"常驻缓冲"。
        self._ring: collections.deque = collections.deque(maxlen=RING_BLOCKS)
        # 最近 ~1 秒的块峰值（48 块 × 21.3 ms）→ 页面上的「实时电平」。
        # 为什么要有（2026-12-15）：原来的 peak 是**从监听开始以来的最大值**，
        # 母线中途断了它也不会掉回 0 → "听不见"这件事在页面上看不出来。
        self._peaks: collections.deque = collections.deque(maxlen=48)
        # 速率适配器：把设备实际送来的速率**精确**转成 RATE（见 RateAdapter 的说明）
        self.adapter = RateAdapter(RATE)
        # 每秒速率日志（排查用）
        self._sec_in = 0
        self._sec_out = 0
        self._sec_t0 = time.perf_counter()
        # 采集回调间隔统计（用来给抖动缓冲定深度）
        self._gaps: collections.deque = collections.deque(maxlen=GAP_WINDOW)
        self._last_cb = time.perf_counter()

    # -- 缓冲深度自适应 ---------------------------------------------------- #
    def max_gap_seconds(self) -> float:
        """最近窗口内，采集回调之间最长的一次停顿（秒）。"""
        if not self._gaps:
            return 0.0
        return max(self._gaps)

    def backlog_samples(self) -> int:
        """常驻缓冲应该留多少样本：按实测最坏空洞的 3 倍 + 100 ms 兜底。"""
        need = self.max_gap_seconds() * RATE * BACKLOG_GAP_GAIN + BACKLOG_BASE
        return int(max(BACKLOG_MIN, min(BACKLOG_MAX, need)))

    def add_client(self) -> ClientQueue:
        q = ClientQueue(self.backlog_samples() + QUEUE_SLACK)
        with self._lock:
            self._clients.append(q)
        return q

    def seed(self, want: int) -> bytes:
        """取最近 want 个样本的内容（不足就全给）。"""
        with self._lock:
            chunks = list(self._ring)
        out = bytearray()
        for c in reversed(chunks):
            if len(out) // 2 >= want:
                break
            out = bytearray(c) + out
        return bytes(out)

    def add_client_seeded(self, burst_samples: int, backlog_samples: int):
        """挂上新客户端，并把环形缓冲切成"起播缓冲"和"常驻缓冲"。

        返回 (burst_bytes, queue)：
          · burst_bytes —— 连接时**立刻**发出去的旧内容（填浏览器缓冲）
          · queue       —— 常驻缓冲（比当下落后 backlog_samples 秒）+ 后续新内容

        取缓冲和挂客户端必须在同一把锁里做：否则中间进来的那一块
        既不在缓冲里、也没进队列 → 开头少一块（21 ms 的内容空洞）。
        """
        with self._lock:
            # 从**新**往**旧**取最近 (burst + backlog) 个样本
            picked: list[bytes] = []
            total = 0
            need = burst_samples + backlog_samples
            for c in reversed(self._ring):
                picked.append(c)
                total += len(c) // 2
                if total >= need:
                    break
            picked.reverse()                    # 回到 旧 → 新
            # 前 burst_samples 是"起播缓冲"，剩下的是"常驻缓冲"
            burst = bytearray()
            n_burst = 0
            i = 0
            while i < len(picked) and n_burst < burst_samples:
                burst += picked[i]
                n_burst += len(picked[i]) // 2
                i += 1
            backlog = b"".join(picked[i:])
            q = ClientQueue(backlog_samples + QUEUE_SLACK)
            if backlog:
                q.put(backlog)
            self._clients.append(q)
            return bytes(burst), q

    def ring_samples(self) -> int:
        with self._lock:
            return sum(len(c) // 2 for c in self._ring)

    def peak_recent(self) -> float:
        """最近 ~1 秒的峰值（页面上的「实时电平」）。"""
        with self._lock:
            if not self._peaks:
                return 0.0
            return float(max(self._peaks))

    def _drop_client(self, q: ClientQueue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)
        q.close()

    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def first_client_stats(self) -> dict:
        """第一个客户端的发送端统计（写节奏 + 当前缓冲深度）。"""
        with self._lock:
            q = self._clients[0] if self._clients else None
        if q is None:
            return {}
        st = q.write_gap_stats()
        st["depth_ms"] = round(q.samples() / RATE * 1000, 1)
        return st

    def start(self) -> None:
        import numpy as np
        import sounddevice as sd

        idx = _find_input(self.device)
        self.device_name = sd.query_devices(idx)["name"]

        def cb(indata, frames, time_info, status):  # noqa: ANN001
            data = indata[:, 0].astype(np.float32)
            self.peak = max(self.peak, float(np.max(np.abs(data))) if data.size else 0.0)
            self.blocks += 1
            self.samples += data.size
            # 采集回调间隔统计：Windows 的音频引擎是**突发式**交付的
            # （实测间隔中位 0.2 ms、p95 50 ms），抖动缓冲要按最坏情况留。
            now_cb = time.perf_counter()
            self._gaps.append(now_cb - self._last_cb)
            self._last_cb = now_cb
            # 速率适配：把设备实际送来的样本**精确**转成 RATE 样本/秒
            # （设备会慢 0.5% 左右，不校正的话发送端会越欠越多 → 抖动）
            out = self.adapter.process(data)
            self.out_samples += out.size
            # 每秒打一行速率（排查用：设备真实速率到底在怎么抖）
            self._sec_in += data.size
            self._sec_out += out.size
            now = time.perf_counter()
            if now - self._sec_t0 >= 1.0:
                dt = now - self._sec_t0
                print(f"[mon] in={self._sec_in/dt:.0f} out={self._sec_out/dt:.0f} "
                      f"ratio={self.adapter.ratio:.4f} corr={self.adapter.corr:+.5f} "
                      f"blocks={self.blocks} "
                      f"maxgap={self.max_gap_seconds()*1000:.0f}ms "
                      f"backlog={self.backlog_samples()}",
                      flush=True)
                self._sec_in = 0
                self._sec_out = 0
                self._sec_t0 = now
            if out.size == 0:
                return
            chunk = (out * 32767.0).astype(np.int16).tobytes()
            with self._lock:
                self._ring.append(chunk)
                self._peaks.append(float(np.max(np.abs(out))) if out.size else 0.0)
                clients = list(self._clients)
            for q in clients:
                q.put(chunk)

        self._stream = sd.InputStream(device=idx, samplerate=RATE, channels=CHANNELS,
                                      dtype="float32", blocksize=BLOCK, callback=cb)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None


class Handler(BaseHTTPRequestHandler):
    cap: Capture = None  # type: ignore[assignment]
    # 关掉 Nagle：小块高频发送时，Nagle 会把小包攒着等 ACK，
    # 平白多出几十毫秒的抖动。实时音频流不需要这个优化。
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/state":
            body = json.dumps({
                "device": getattr(self.cap, "device_name", self.cap.device),
                "peak": round(self.cap.peak, 4),
                # 最近 ~1 秒的峰值 = 页面上的「实时电平」
                # （peak 是历史最大值，母线中途断了也看不出来 → 这次踩过的坑）
                "peak_recent": round(self.cap.peak_recent(), 4),
                "blocks": self.cap.blocks,
                "samples": self.cap.samples,
                "out_samples": self.cap.out_samples,
                "sent_samples": self.cap.sent_samples,
                # 设备**实际**送来的速率（实测）—— 页面要显示它，
                # 因为「设备速率 ≠ 声明速率」就是抖动的根因之一。
                "in_rate": round(self.cap.adapter.in_rate, 1),
                # 闭环量到的**真实输出速率** —— 必须正好是 48000，
                # 差一点点，浏览器缓冲就会慢慢漏干（听久了又抖）。
                "out_rate": round(self.cap.adapter.out_rate_measured, 1),
                "rate_corr": round(self.cap.adapter.corr, 5),
                "rate": RATE,
                "block": BLOCK,
                "clients": self.cap.client_count(),
                # 抖动缓冲体检（2026-12-15）：这两个数决定"抖不抖"
                "max_gap_ms": round(self.cap.max_gap_seconds() * 1000, 1),
                "backlog_ms": round(self.cap.backlog_samples() / RATE * 1000, 1),
                "burst_ms": round(BURST_SAMPLES / RATE * 1000, 1),
                # 服务端自己的写节奏（第一个客户端）——"发得匀不匀"的权威口径
                "write_gaps": (self.cap.first_client_stats()
                               if hasattr(self.cap, "first_client_stats") else {}),
            }, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/pcm":
            # audio/L16 = 裸 PCM(s16le)，网页端按 rate/channels 解
            self.send_response(200)
            self.send_header("Content-Type", f"audio/L16; rate={RATE}; channels={CHANNELS}")
            self._cors()
            self.end_headers()
            # 每个客户端一条自己的队列（见 Capture 的说明）
            # 先等采集端攒够一段缓冲（环形缓冲里），再切给这个客户端，
            # 这样浏览器一上手就有水位，不会因为采集端卡一下就断流。
            want_total = BURST_SAMPLES + self.cap.backlog_samples()
            deadline = time.time() + 5.0
            while self.cap.ring_samples() < want_total and time.time() < deadline:
                time.sleep(0.05)
            burst, q = self.cap.add_client_seeded(BURST_SAMPLES, self.cap.backlog_samples())
            try:
                # -- 匀速发送（2026-12-15 重写）---------------------------- #
                # 发送端的**常驻缓冲**（BACKLOG）里存着"比当下落后 BACKLOG 秒"
                # 的内容；采集端出现空洞时（实测最长 51 ms）就从这里继续发，
                # 所以**送达节奏是平的**（这才是消抖的关键）。
                # 之前是"有多少发多少"，突发原样透传 → 浏览器缓冲被抽干 → 抖。
                sent = 0
                t0 = time.perf_counter()
                if burst:
                    # ⚠ 用 sendall 而不是 wfile.write（2026-12-15 修）：
                    #   BaseHTTPRequestHandler 的 wfile 是**无缓冲**的 SocketIO，
                    #   它的 write() 只调一次 send()，**不保证写完** —— 短写会
                    #   丢掉一部分样本（听感上是一声咔哒，而且速率会慢慢偏低）。
                    #   实测就是它：浏览器收到的比服务端发出去的少 0.3%，
                    #   缓冲水位 60 秒里从 404 ms 掉到 171 ms。
                    self.connection.sendall(burst)
                    sent += len(burst) // 2
                    self.cap.sent_samples += len(burst) // 2
                    q.last_write = 0.0      # 起播缓冲不算进节奏统计
                # 调度时刻表：按内容速率推进（sent 走多少，时刻表走多少）。
                # ⚠ 起点必须把"已经发掉的起播缓冲"算进去 —— 否则发送端会在
                #   头 200 ms 里以 4.8 倍速把常驻缓冲抽干，之后又退回"有多少发多少"
                #   → 突发原样透传 → 抖动照旧（踩过一次）。
                schedule = t0 + sent / float(RATE)
                while True:
                    chunk = q.get(timeout=1.0)
                    if not chunk:
                        continue          # 采集卡住：这一块晚点发，不断流
                    n = len(chunk) // 2
                    schedule += n / float(RATE)
                    # 缓冲深度的**温和**修正（比例修正，增益 0.15，钳在 ±10 ms）。
                    # ⚠ 这里踩过坑：最初写的是"每块都把时刻表按深度误差推后"，
                    #   那个误差会**累积**（深度每块都比目标少一个块的量），
                    #   等于把发送速率一路压到 0 → 队列抽干 → 照旧突发 → 抖动。
                    #   现在改成：绝对节拍（按内容速率）+ 小比例修正，
                    #   速率的**平均值**仍然等于 R，抖动只来自采集端。
                    depth = q.samples()
                    target = self.cap.backlog_samples()
                    corr = 0.15 * (target - depth) / float(RATE)
                    corr = max(-0.010, min(0.010, corr))
                    schedule += corr
                    now = time.perf_counter()
                    if schedule < now:
                        schedule = now       # 已经迟了 → 立刻发（自动追帧）
                    if schedule > now:
                        time.sleep(schedule - now)
                    self.connection.sendall(chunk)
                    q.note_write(time.perf_counter())
                    sent += n
                    self.cap.sent_samples += n
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass   # 浏览器关掉了
            finally:
                self.cap._drop_client(q)
            return
        self.send_response(404)
        self.end_headers()

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self._cors()
        self.end_headers()


def main() -> int:
    # 退出也要留痕：2026-12-15 实测监听进程会**无日志地消失**，
    # 光看日志根本猜不到发生了什么。退出时至少留一行。
    import atexit

    def _bye() -> None:
        print(f"[monitor] 进程退出（正常路径）", flush=True)

    atexit.register(_bye)

    ap = argparse.ArgumentParser(description="把设备声音流给网页试听")
    ap.add_argument("--device", default="auto", help="采集设备名（auto = 自动选）")
    ap.add_argument("--port", type=int, default=13006, help="服务端口（默认 13006）")
    args = ap.parse_args()

    cap = Capture(args.device)
    try:
        cap.start()
    except Exception as exc:  # noqa: BLE001
        print(f"[monitor] 起不来：{exc}", flush=True)
        return 2
    print(f"[monitor] 采集 {getattr(cap, 'device_name', args.device)} @ {RATE}Hz → "
          f"http://127.0.0.1:{args.port}/pcm", flush=True)

    Handler.cap = cap
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    except BaseException as exc:  # noqa: BLE001
        import traceback
        print(f"[monitor] 异常退出：{exc}", flush=True)
        traceback.print_exc()
        return 1
    finally:
        srv.shutdown()
        cap.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
