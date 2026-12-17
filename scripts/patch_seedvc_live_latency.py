# -*- coding: utf-8 -*-
"""给 ai-avatar-live/scripts/seedvc_live.py 打「实时链路延迟 + 丢块」补丁。

要解决的三个问题（2026-12-14 paul 反馈「延迟约 2 秒」「听不清原意」）：

1) **输出队列满时直接丢掉刚算出来的块**（原 seedvc_live.py:335-337）
       try:  self.out_q.put(out, timeout=0.5)
       except queue.Full:  self.overruns += 1      # ← 这一块就没了
   丢的是**最新**的一块 → 输出时间轴上出现一个整块（120ms）的空洞，
   内容直接消失，听感上就是「断了 / 糊了」。
   改法：丢**最旧**的一块，时间轴保持连续，代价是丢一段过期音频，并计数。

2) **输入队列深 64 块**（≈1.5 秒）
   积压 = 延迟。GPU 一卡，1.5 秒的旧音频还在队列里慢慢处理 → 延迟越滚越大。
   改法：收窄到 16 块（≈0.37 秒），卡顿时丢过期音频保住实时性。

3) **链路延迟是黑箱**
   加一个「输入采集时刻 → 输出产出时刻」的滑动平均/最大值，
   打印到 [live] 行里，让页面能直接显示真实延迟，而不是靠感觉。

用法：python patch_seedvc_live_latency.py
"""
from __future__ import annotations

import io
import sys

TARGET = r"C:\AI\ai-avatar-live\scripts\seedvc_live.py"

REPLACEMENTS = [
    # 1) 队列深度 + 新计数器
    (
        """        self.in_q: queue.Queue = queue.Queue(maxsize=64)
        self.out_q: queue.Queue = queue.Queue(maxsize=64)""",
        """        # 队列深度 = 允许的最大积压。积压就是延迟：GPU 一卡，队列里的旧音频
        # 还在慢慢处理，延迟就滚起来了。64 块(1024 采样/块) ≈ 1.5 秒，太深；
        # 收到 16 块 ≈ 0.37 秒，卡顿时丢过期音频、保住实时性。
        self.in_q: queue.Queue = queue.Queue(maxsize=16)
        self.out_q: queue.Queue = queue.Queue(maxsize=16)
        self.drops_in = 0        # 输入侧丢块数（GPU 跟不上的程度）
        self.drops_out = 0       # 输出侧丢块数
        self.delay_ms = 0.0      # 链路延迟（输入采集→输出产出）滑动平均
        self.delay_max_ms = 0.0""",
    ),
    # 2) 输入回调：带上采集时间戳 + 丢块计数
    (
        """        data = np.ascontiguousarray(indata[:, 0], dtype=np.float32)
        try:
            self.in_q.put_nowait(data)
        except queue.Full:
            self.overruns += 1
            try:
                self.in_q.get_nowait()
                self.in_q.put_nowait(data)
            except queue.Empty:
                pass""",
        """        data = np.ascontiguousarray(indata[:, 0], dtype=np.float32)
        ts = time.perf_counter()      # 采集时刻，用来算链路延迟
        try:
            self.in_q.put_nowait((data, ts))
        except queue.Full:
            # 队列满 = GPU 跟不上 → 丢**最旧**的一块（过期音频），保住实时性。
            self.overruns += 1
            self.drops_in += 1
            try:
                self.in_q.get_nowait()
                self.in_q.put_nowait((data, ts))
            except queue.Empty:
                pass""",
    ),
    # 3) worker：解包时间戳
    (
        """            else:
                try:
                    chunk = self.in_q.get(timeout=0.2)
                except queue.Empty:
                    continue""",
        """            else:
                try:
                    chunk, chunk_ts = self.in_q.get(timeout=0.2)
                except queue.Empty:
                    continue""",
    ),
    # 3b) 每轮循环先给一个默认时间戳；麦克风分支会用真实采集时刻覆盖它
    (
        """        while self.running:
            if self.wav_data is not None:""",
        """        while self.running:
            # 文件输入用这个；麦克风输入会立刻被真实的采集时刻覆盖
            chunk_ts = time.perf_counter()
            if self.wav_data is not None:""",
    ),
    # 4) worker：文件输入也要有时间戳
    (
        """    def _worker(self) -> None:
        buf = np.zeros(0, dtype=np.float32)
        while self.running:""",
        """    def _worker(self) -> None:
        buf = np.zeros(0, dtype=np.float32)
        chunk_ts = time.perf_counter()
        while self.running:""",
    ),
    # 5) 算延迟 + 输出队列满时丢最旧
    (
        """                if self.tap_blocks is not None:
                    self.tap_blocks.append(out.copy())""",
        """                # 链路延迟 = 输入被采集 → 这一块算完
                d_ms = (time.perf_counter() - chunk_ts) * 1000.0
                self.delay_ms = self.delay_ms * 0.9 + d_ms * 0.1
                if d_ms > self.delay_max_ms:
                    self.delay_max_ms = d_ms
                if self.tap_blocks is not None:
                    self.tap_blocks.append(out.copy())""",
    ),
    (
        """                try:
                    self.out_q.put(out, timeout=0.5)
                except queue.Full:
                    self.overruns += 1""",
        """                try:
                    self.out_q.put(out, timeout=0.5)
                except queue.Full:
                    # 原来这里把**刚算出来的这一块**直接丢掉 → 输出时间轴上
                    # 出现一个整块（120ms）的空洞，内容就没了（听起来就是"断了"）。
                    # 改成丢**最旧**的一块：时间轴连续，代价是丢一段过期音频。
                    self.overruns += 1
                    self.drops_out += 1
                    try:
                        self.out_q.get_nowait()
                        self.out_q.put_nowait(out)
                    except queue.Empty:
                        pass""",
    ),
    # 6) 打印行加上延迟和丢块
    (
        """                print(f"[live] {el:6.1f}s  blocks={self.blocks_done}  "
                      f"infer={self.last_infer_ms:6.1f} ms (avg {avg:6.1f}, "
                      f"RTF {rtf:.2f})  "
                      f"q={self.in_q.qsize()}/{self.out_q.qsize()}  "
                      f"overruns={self.overruns}")""",
        """                print(f"[live] {el:6.1f}s  blocks={self.blocks_done}  "
                      f"infer={self.last_infer_ms:6.1f} ms (avg {avg:6.1f}, "
                      f"RTF {rtf:.2f})  "
                      f"delay={self.delay_ms:.0f}ms(max {self.delay_max_ms:.0f})  "
                      f"q={self.in_q.qsize()}/{self.out_q.qsize()}  "
                      f"drops={self.drops_in}/{self.drops_out}  "
                      f"overruns={self.overruns}")""",
    ),
    # 7) 固定随机种子 → 输出可复现（不然同参数两次跑结果不一样，A/B 无法比较）
    (
        """    ap.add_argument("--fp16", action="store_true")""",
        """    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=1234,
                    help="随机种子；固定后同一输入的输出可复现（A/B 对比必须用），"
                         "给负数则每次都随机")""",
    ),
    (
        """    live.load()""",
        """    if args.seed >= 0:
        # 固定种子：SeedVC 的 diffusion 采样默认带随机性，
        # 不固定的话同一组参数两次跑出来的高频占比能差 4 个百分点，
        # A/B 就没有可比性了。
        import torch
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"[seed] random seed fixed: {args.seed}")
    live.load()""",
    ),
]


def main() -> int:
    with io.open(TARGET, "r", encoding="utf-8") as f:
        src = f.read()
    orig = src
    for old, new in REPLACEMENTS:
        if old == new:
            continue
        if old not in src:
            print("!! 找不到要替换的片段：\n%s\n" % old[:120])
            return 1
        if src.count(old) > 1:
            print("!! 片段出现多次，先收敛：\n%s\n" % old[:120])
            return 1
        src = src.replace(old, new)
    if src == orig:
        print("没有改动")
        return 0
    with io.open(TARGET, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    print("已打补丁：", TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main())
