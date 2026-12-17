# -*- coding: utf-8 -*-
"""唇音对齐（画面延迟缓冲）的单元测试。

为什么要有这个测试：
唇音对齐是「看不见」的效果——画面多压了 200ms，肉眼要对着真人嘴型才能看出来。
但**延迟缓冲本身**是纯逻辑，可以用带时间戳的假帧精确量出来：
发出去的那一帧，到底比「现在」老了多少毫秒。

跑法：
    & "C:\\AI\\live-faceswap\\.venv\\Scripts\\python.exe" scripts\\test_video_delay.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from faceswap import VideoDelayBuffer  # noqa: E402

CASES: list[tuple[str, bool, str]] = []


def case(name: str):
    def deco(fn):
        CASES.append((name, True, fn.__name__))
        return fn

    return deco


def case_fail(name: str):
    def deco(fn):
        CASES.append((name, False, fn.__name__))
        return fn

    return deco


# ── 1. delay=0 时原样返回，不缓冲 ────────────────────────────────────────────
@case("delay=0 直接返回原帧，不缓冲")
def t_zero_delay():
    b = VideoDelayBuffer(0)
    for i in range(5):
        f = object()
        assert b.push(f) is f, "delay=0 必须原样返回"
    assert b.depth() == 0, f"delay=0 不该积压，实测 depth={b.depth()}"


# ── 2. delay>0 时，发出去的帧要「够老」 ────────────────────────────────────
@case("delay=200 发出的帧年龄落在 [200-帧间隔, 200]")
def t_age_in_range():
    delay = 200
    interval = 33  # ~30fps
    b = VideoDelayBuffer(delay)
    now = 0.0
    ages = []
    for i in range(40):
        out = b.push({"i": i}, now=now)
        age_ms = (now - out["i"] * interval / 1000.0) * 1000.0
        ages.append(age_ms)
        now += interval / 1000.0
    # 前几帧是「预热期」（缓冲还没填满），后 30 帧才稳定
    stable = ages[10:]
    lo = delay - interval
    for a in stable:
        assert lo - 1 <= a <= delay + 1, f"帧年龄 {a:.1f}ms 超出 [{lo}, {delay}]"
    assert min(stable) > 100, f"延迟没生效，最小年龄 {min(stable):.1f}ms"


# ── 3. 第一帧不丢：缓冲期里也有画面（输出的是最早那帧） ────────────────────
@case("delay=300 预热期不黑屏：立刻有帧输出")
def t_no_black():
    b = VideoDelayBuffer(300)
    out = b.push({"i": 0}, now=0.0)
    assert out is not None and out["i"] == 0, "预热期也必须有画面"


# ── 4. 改档位会清空缓冲（避免新旧延迟混在一起） ───────────────────────────
@case("set_delay 改档位清空缓冲")
def t_set_delay_clears():
    b = VideoDelayBuffer(100)
    for i in range(5):
        b.push({"i": i}, now=i * 0.033)
    assert b.depth() > 0
    b.set_delay(200)
    assert b.depth() == 0, f"改档位后缓冲应清空，实测 {b.depth()}"


# ── 5. 延迟范围钳制在 [0, 3000]（2026-12-15 按 paul 要求从 2000 放宽到 3000）────
@case("set_delay 钳制到 0~3000ms")
def t_clamp():
    b = VideoDelayBuffer(0)
    b.set_delay(-50)
    assert b.delay_ms == 0, f"负值应钳到 0，实测 {b.delay_ms}"
    b.set_delay(99999)
    assert b.delay_ms == 3000, f"超界应钳到 3000，实测 {b.delay_ms}"
    b.set_delay(150)
    assert b.delay_ms == 150
    b.set_delay(3000)
    assert b.delay_ms == 3000, f"3000 应放行，实测 {b.delay_ms}"


# ── 6. 从 0 切到 >0 也走同一路径（运行时开关的行为） ──────────────────────
@case("从 0 切到 200 再切回 0 都能正常工作")
def t_toggle():
    b = VideoDelayBuffer(0)
    f = object()
    assert b.push(f) is f
    b.set_delay(200)
    for i in range(10):
        b.push({"i": i}, now=i * 0.033)
    b.set_delay(0)
    f2 = object()
    assert b.push(f2) is f2, "切回 0 后应直通"
    assert b.depth() == 0


# ── 7. 实时调用（不传 now）也能工作 ───────────────────────────────────────
@case("不传 now 用真实时钟也能出画面")
def t_real_clock():
    b = VideoDelayBuffer(60)
    out = None
    for _ in range(3):
        out = b.push({"x": 1})
        time.sleep(0.03)
    assert out is not None


def main() -> int:
    passed = 0
    failed = 0
    for name, should_pass, fn_name in CASES:
        fn = globals().get(fn_name)
        try:
            fn()
        except AssertionError as e:
            if should_pass:
                failed += 1
                print(f"[FAIL] {name}: {e}")
            else:
                passed += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[ERROR] {name}: {type(e).__name__}: {e}")
        else:
            if should_pass:
                passed += 1
            else:
                failed += 1
                print(f"[FAIL] {name}: 应该失败但通过了")
    total = passed + failed
    print(f"\ntest_video_delay: {passed}/{total} 通过")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    sys.exit(main())
