#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selfcheck — 环境 / 模型 / 推理链路 / 身份迁移 自检

跑正式流程前先跑这个，避免"跑到一半才炸"。检查项：
  1. 依赖可导入
  2. 模型文件存在
  3. CUDAExecutionProvider 可用且**真实建 session 成功**
  4. inswapper 能在真实输入上跑通一次前向
  5. **身份迁移成立**：换脸后目标脸的 ArcFace 余弦应显著偏向源身份、远离原目标身份

退出码：0 全部通过；1 有失败项。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from faceswap import (  # noqa: E402
    FaceSwapper,
    MODEL_ARCFACE,
    MODEL_INSWAPPER,
    MODEL_YUNET,
    TEMPLATE_ARC_112_V2,
    TEMPLATE_ARC_128,
    align_face,
    to_inswapper_input,
    from_inswapper_output,
    yunet_landmarks,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

results = []


def check(name: str, ok: bool, detail: str = ""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def main() -> int:
    try:
        import onnxruntime as ort

        check("onnxruntime 导入", True, f"{ort.__version__} {ort.get_available_providers()}")
    except Exception as e:
        check("onnxruntime 导入", False, str(e))
        return 1

    for name, p in (
        ("YuNet 检测模型", MODEL_YUNET),
        ("ArcFace 识别模型", MODEL_ARCFACE),
        ("inswapper 换脸模型", MODEL_INSWAPPER),
    ):
        ok = p.exists() and p.stat().st_size > 100_000
        check(name, ok, f"{p.name} {(round(p.stat().st_size/1024/1024, 2) if p.exists() else 0)} MB")

    src_path = ROOT / "assets" / "source_portrait.jpg"
    tgt_path = ROOT / "assets" / "target_portrait.jpg"
    if not src_path.exists():
        check("源脸素材", False, f"缺少 {src_path}")
        return 1

    sw = FaceSwapper(src_path, provider="cuda")
    check(
        "CUDA EP 生效",
        "CUDAExecutionProvider" in sw.session.get_providers(),
        str(sw.session.get_providers()),
    )

    # 前向计时
    tgt = cv2.imread(str(tgt_path))
    if tgt is None:
        check("目标图素材", False, f"缺少 {tgt_path}")
        return 1
    det = sw.detector
    det.setInputSize((tgt.shape[1], tgt.shape[0]))
    _, faces = det.detect(tgt)
    best = max(faces, key=lambda f: f[2] * f[3])
    crop128, _ = align_face(tgt, yunet_landmarks(best), TEMPLATE_ARC_128, 128)
    x = to_inswapper_input(crop128)
    t0 = time.perf_counter()
    for _ in range(10):
        raw = sw.session.run(None, {"target": x, "source": sw.source_input})[0]
        from_inswapper_output(raw)
    per = (time.perf_counter() - t0) / 10 * 1000
    check("inswapper 单次前向", True, f"{per:.1f} ms/帧（{1000/per:.0f} FPS 上限）")

    # 身份迁移判据
    res = sw.identity_check(tgt)
    check("身份迁移成立", res is not None and res["cos_source"] > res["cos_target_orig"],
          f"cos(换脸后, 源身份)={res['cos_source']} vs cos(换脸后, 原目标)={res['cos_target_orig']}")

    out, n = sw.swap_frame(tgt)
    cv2.imwrite(str(OUT / "selfcheck_swap.jpg"), out)
    check("整帧换脸输出", n > 0, f"命中 {n} 张脸 → outputs/selfcheck_swap.jpg")

    failed = [n for n, ok, _ in results if not ok]
    print("\n=== 自检结果 ===")
    print(f"通过 {len(results)-len(failed)}/{len(results)}")
    if failed:
        print("失败项: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
