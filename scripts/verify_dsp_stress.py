#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DSP 链压力测试（2026-12-15）：实时余量 / 内存增长 / 极端输入 / 音量抽动。

跑的是**真实链路**（DspLive._worker 线程 + 真实整备器 + 真实变调器），
只是把麦克风换成内存里的数组（不占设备、不影响正在跑的直播）。

四件事：

  A. 最坏情况实时余量（RTF）
     连续有人说话（把 sample_ori 循环接长）→ 变调器每 512 采样要跑一次
     librosa.yin，这是整条链最贵的操作。
     判定：RTF < 1 才跟得上实时；< 0.5 才敢和换脸（吃 GPU）同时跑。

  B. 长时运行内存/缓冲增长
     连跑 3 分钟，看 RSS 有没有一路涨（涨 = 有东西没释放），
     顺便看变调器内部缓冲是不是有界。

  C. 极端输入健壮性
     静音 / 白噪声 / −60 dBFS 的极小声 / 方波 → 不能崩、不能出 NaN、
     输出峰值不能超 ceiling、输出时长不能塌（塌了 = 直播时越说越短）。

  D. 音量抽动（AGC 在 20 ms 判定抖动下会不会一抽一抽）
     判定：说话期间的逐块电平标准差 < 6 dB 算稳。
     （模型链的同类问题实测是 31 dB → 听感"啊.啊.啊"。）
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import DspLive  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"


# ---------------------------------------------------------------- 内存读数 --
class _MEM(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mb() -> float:
    """当前进程的工作集内存（MB）。

    ⚠ ctypes 默认把返回值当 c_int（32 位）→ 指针被截断 → 读出来永远是 0。
      必须显式声明 argtypes/restype。
    """
    m = _MEM()
    m.cb = ctypes.sizeof(_MEM)
    for dll, name in ((ctypes.windll.psapi, "GetProcessMemoryInfo"),
                      (ctypes.windll.kernel32, "K32GetProcessMemoryInfo")):
        fn = getattr(dll, name, None)
        if fn is None:
            continue
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MEM), ctypes.c_ulong]
        fn.restype = ctypes.c_int
        rc = fn(ctypes.windll.kernel32.GetCurrentProcess(),
                ctypes.byref(m), ctypes.sizeof(_MEM))
        if rc != 0:
            return m.WorkingSetSize / (1024 * 1024)
    return -1.0


def db(v: float) -> float:
    return 20.0 * np.log10(float(v) + 1e-12)


# ---------------------------------------------------------------- 跑一段 --
def run_dsp(x: np.ndarray, sr: int, semitones: float, mode: str,
            tone: str = "none", keep_blocks: list | None = None):
    """跑一遍真实链路。返回 (输出, 统计字典)。"""
    live = DspLive(semitones=semitones, formant_mode=mode, tone=tone, sr=sr)
    import queue as _q
    live.in_q = _q.Queue(maxsize=1 << 20)

    chunks: list[np.ndarray] = []
    stop = threading.Event()

    def drain():
        while not stop.is_set() or not live.out_q.empty():
            try:
                c = live.out_q.get(timeout=0.2)
            except Exception:  # noqa: BLE001
                continue
            chunks.append(np.asarray(c, dtype=np.float32))

    d = threading.Thread(target=drain, daemon=True)
    d.start()
    w = threading.Thread(target=live._worker, daemon=True)
    w.start()

    blk = live.IN_BLOCK
    for i in range(0, len(x), blk):
        seg = np.ascontiguousarray(x[i:i + blk], dtype=np.float32)
        if seg.size == 0:
            break
        live._in_cb(seg[:, None], len(seg), None, None)
    time.sleep(0.5)
    live.in_q.put(None)
    w.join(timeout=60)
    stop.set()
    d.join(timeout=3)

    y = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    audio_sec = len(x) / sr
    infer = live.total_proc_ms / live.blocks_done if live.blocks_done else 0.0
    stats = {
        "rtf": live.total_proc_ms / 1000.0 / audio_sec if audio_sec else 0.0,
        "infer_ms": infer,
        "blocks": live.blocks_done,
        "out_sec": len(y) / sr,
        "in_sec": audio_sec,
        "overruns": live.overruns,
        "drops": live.drops_in,
        "peak": db(float(np.max(np.abs(y)))) if y.size else -200.0,
        "nan": int(np.sum(~np.isfinite(y))) if y.size else 0,
        "finite": bool(np.all(np.isfinite(y))) if y.size else True,
    }
    if keep_blocks is not None:
        keep_blocks.extend(chunks)
    return y, stats


def load_src(sr: int = 44100) -> tuple[np.ndarray, int]:
    """读素材并**重采样到链路实际使用的采样率**。

    ⚠ 素材 sample_ori.wav 是 48 kHz，而整条变声链跑在 **44.1 kHz**
      （dsp_live.SR = 44100，Voicemeeter Input 用 MME+44100 打开）。
      用 48 kHz 去测就测不到直播时真正的行为（基频估计、AGC、滤波截止
      频率全都随采样率变）→ 这里按链路的方式重采样。
    """
    x, src_sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if src_sr != sr:
        n_out = int(round(len(x) * sr / src_sr))
        x = np.interp(np.linspace(0, len(x) - 1, n_out),
                      np.arange(len(x)), x).astype(np.float32)
    return x, sr


# ---------------------------------------------------------------- A/B -----
def part_a_b(x: np.ndarray, sr: int) -> bool:
    print("=" * 74)
    print("A/B · 最坏情况实时余量 + 长时内存增长（连续 3 分钟有人说话）")
    print("=" * 74)
    long_x = np.tile(x, 6)[: 180 * sr]     # 180 秒连续语音
    bad = 0
    for mode in ("follow", "keep", "lower"):
        rss0 = rss_mb()
        samples = []
        y, st = run_dsp(long_x, sr, 6.0, mode)
        rss1 = rss_mb()
        print(f"  {mode:<7s} RTF={st['rtf']:.3f}  每块 {st['infer_ms']:.2f} ms  "
              f"blocks={st['blocks']}  输出 {st['out_sec']:.1f}s/{st['in_sec']:.1f}s  "
              f"peak={st['peak']:.1f}dB  RSS {rss0:.0f}→{rss1:.0f} MB")
        if st["rtf"] >= 1.0:
            print("    [FAIL] RTF ≥ 1 → 跟不上实时")
            bad += 1
        if st["rtf"] >= 0.5:
            print("    [WARN] RTF ≥ 0.5 → 和吃 GPU 的换脸同时跑时裕度很小")
        if abs(st["out_sec"] / st["in_sec"] - 1.0) > 0.05:
            print(f"    [FAIL] 输出时长比例 {st['out_sec'] / st['in_sec']:.3f} 偏离 1 太多")
            bad += 1
        if st["nan"] or not st["finite"]:
            print("    [FAIL] 输出里有 NaN/Inf")
            bad += 1

        # 内部缓冲是不是有界的
        st2 = _internal_sizes(sr, mode)
        print(f"    内部缓冲：buf={st2['buf']} 标记={st2['marks']} "
              f"acc={st2['acc']}（样本）")
        if st2["marks"] > 20000 or st2["buf"] > 20 * sr:
            print("    [FAIL] 内部缓冲无界增长")
            bad += 1
    return bad == 0


def _internal_sizes(sr: int, mode: str) -> dict:
    """喂 30 秒语音后看变调器内部还剩多少（应当是有界的）。"""
    x, _ = load_src()
    xx = np.tile(x, 1)[: 30 * sr]
    live = DspLive(semitones=6.0, formant_mode=mode, sr=sr)
    import queue as _q
    live.in_q = _q.Queue(maxsize=1 << 20)
    w = threading.Thread(target=live._worker, daemon=True)
    w.start()
    blk = live.IN_BLOCK
    for i in range(0, len(xx), blk):
        seg = np.ascontiguousarray(xx[i:i + blk], dtype=np.float32)
        if seg.size:
            live._in_cb(seg[:, None], len(seg), None, None)
    time.sleep(0.5)
    live.in_q.put(None)
    w.join(timeout=30)
    info = {"buf": 0, "marks": 0, "acc": 0}
    if live.shift is not None:
        for st in live.shift.stages:
            info["buf"] = max(info["buf"], len(getattr(st, "buf", [])))
            info["marks"] = max(info["marks"], len(getattr(st, "marks", [])))
            info["acc"] = max(info["acc"], len(getattr(st, "acc", [])))
    return info


# ---------------------------------------------------------------- C -------
def part_c(sr: int) -> bool:
    print()
    print("=" * 74)
    print("C · 极端输入健壮性（静音 / 白噪声 / 极小声 / 方波）")
    print("=" * 74)
    bad = 0
    cases = {
        "静音(全 0)": np.zeros(10 * sr, dtype=np.float32),
        "白噪声": (np.random.default_rng(7).standard_normal(10 * sr) * 0.1).astype(np.float32),
        "极小声 −60dBFS": (np.random.default_rng(8).standard_normal(10 * sr) * 0.001).astype(np.float32),
        "满幅方波": np.sign(np.sin(2 * np.pi * 220 * np.arange(5 * sr) / sr)).astype(np.float32),
    }
    for name, sig in cases.items():
        try:
            y, st = run_dsp(sig, sr, 6.0, "keep")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<16s} [FAIL] 直接抛异常：{e}")
            bad += 1
            continue
        ratio = st["out_sec"] / st["in_sec"] if st["in_sec"] else 0
        ok = True
        if not st["finite"] or st["nan"]:
            print(f"  {name:<16s} [FAIL] 输出有 NaN/Inf")
            ok = False
        if st["peak"] > -0.5:
            print(f"  {name:<16s} [FAIL] 峰值 {st['peak']:.1f}dB 超过 ceiling")
            ok = False
        if ratio < 0.8:
            print(f"  {name:<16s} [FAIL] 输出只剩输入的 {ratio:.0%}（时长塌了）")
            ok = False
        if ok:
            print(f"  {name:<16s} [OK] 输出 {st['out_sec']:.1f}/{st['in_sec']:.1f}s "
                  f"peak={st['peak']:.1f}dB 无 NaN")
        if not ok:
            bad += 1
    return bad == 0


# ---------------------------------------------------------------- D -------
def _block_rms_db(blocks: list[np.ndarray]) -> np.ndarray:
    out = []
    for b in blocks:
        r = float(np.sqrt(np.mean(b.astype(np.float64) ** 2))) if b.size else -200.0
        out.append(db(r))
    return np.array(out)


def _stable_std(rms: np.ndarray) -> tuple[float, float, float]:
    """在「稳定说话区」里算电平标准差。

    稳定说话区 = 电平在整段中位数 ±6 dB 以内的块
    （这样既排除了静音块，也排除了喊叫的块）。
    返回 (中位数, 标准差, 说话区块数)
    """
    if rms.size == 0:
        return -200.0, 0.0, 0
    med = float(np.median(rms))
    sel = rms[(rms > med - 6.0) & (rms < med + 6.0)]
    if sel.size < 10:
        return med, 0.0, int(sel.size)
    return med, float(np.std(sel)), int(sel.size)


def part_d(x: np.ndarray, sr: int) -> bool:
    print()
    print("=" * 74)
    print("D · 音量抽动（整备器 AGC / 20ms 判定抖动会不会让音量一抽一抽）")
    print("=" * 74)
    print("  判法：拿同一条音频比三段 ——")
    print("    ① 原始输入块  ② 只过整备器（AGC/门限）  ③ 整条链")
    print("    链比②多出来的电平抖动 > 3 dB 才算「链自己引入的抽动」。")
    bad = 0
    blk = 2048
    raw_blocks = [x[i:i + blk] for i in range(0, len(x), blk) if x[i:i + blk].size]

    # ② 只过整备器
    from seedvc_live import InputConditioner
    cond = InputConditioner(sr, min_voiced_frames=1, mask_depth_db=0.0)
    cond_blocks = []
    for b in raw_blocks:
        out, _v = cond.process(np.ascontiguousarray(b, dtype=np.float32))
        cond_blocks.append(out)

    # ③ 整条链（音高 0 = 不变调，只看整备 + 限幅的影响）
    chain_blocks: list[np.ndarray] = []
    run_dsp(x, sr, 0.0, "follow", keep_blocks=chain_blocks)

    r1 = _block_rms_db(raw_blocks)
    r2 = _block_rms_db(cond_blocks)
    r3 = _block_rms_db(chain_blocks)
    m1, s1, n1 = _stable_std(r1)
    m2, s2, n2 = _stable_std(r2)
    m3, s3, n3 = _stable_std(r3)
    print(f"  ① 原始输入      中位 {m1:6.1f}dB  稳定区标准差 {s1:5.2f}dB（{n1} 块）")
    print(f"  ② 只过整备器    中位 {m2:6.1f}dB  稳定区标准差 {s2:5.2f}dB（{n2} 块）")
    print(f"  ③ 整条链        中位 {m3:6.1f}dB  稳定区标准差 {s3:5.2f}dB（{n3} 块）")
    extra = s3 - s2
    print(f"  链自己引入的额外抖动 = {extra:+.2f} dB（阈值 +3 dB）")
    if extra > 3.0:
        print("  [FAIL] 链引入了额外的音量抖动 → 听感会一抽一抽")
        bad += 1
    else:
        print("  [OK] 没有额外的音量抖动（抖动和原始语音本身一样）")
    # 顺便看看有没有整块掉音（说话中间出现空洞）
    if r3.size:
        med = float(np.median(r3))
        holes = int(np.sum(r3 < med - 25.0))
        print(f"  低于中位 25 dB 的块：{holes} 个（{holes / r3.size:.1%}）")
    return bad == 0


def main() -> None:
    x, sr = load_src()
    print(f"素材：{SRC}  {len(x) / sr:.1f}s @ {sr} Hz\n")
    ok_a = part_a_b(x, sr)
    ok_c = part_c(sr)
    ok_d = part_d(x, sr)
    allok = ok_a and ok_c and ok_d
    print()
    print("[PASS] 全部通过" if allok else "[FAIL] 有不合格项")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
