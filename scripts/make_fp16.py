#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_fp16 — 把 GFPGAN 转成 fp16 权重，看能不能把增强提速一倍。

为什么要做：增强路径（GFPGAN 512×512）单帧约 41 ms，是整条链路最大的开销
（无增强时整帧 35 ms，带增强 86 ms）。fp16 在 RTX 5070 Ti 上通常能接近 2× 加速。

流程：
  1. onnxconverter_common.float16 把 fp32 权重转 fp16（纯 CPU）
  2. 跑一遍**同输入对比**：fp32 与 fp16 的输出差异 + 各自的单帧耗时

⚠ 转换/基准都要占 GPU 资源。**别在用户看预览窗口的时候跑第 2 步**，
   否则会把他的预览挤到卡顿（已经踩过一次）。

用法：
  python scripts\\make_fp16.py --convert          # 只转换（CPU，安全）
  python scripts\\make_fp16.py --benchmark        # 转换 + 跑 GPU 基准（占 GPU）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
SRC = MODELS / "gfpgan_1.4.onnx"
DST = MODELS / "gfpgan_1.4_fp16.onnx"


def convert(op_block_list=None):
    import onnx
    from onnxconverter_common import float16

    print(f"转换 {SRC.name} → {DST.name}（fp32 → fp16）…", flush=True)
    # convert_float_to_float16 期望 ModelProto（不是路径字符串）
    model = onnx.load(str(SRC))
    # keep_io_types=True → 输入输出仍是 float32，模型内部插 Cast 节点做 fp16 转换。
    # 这样调用方（faceswap.py）一行都不用改，喂 float32 即可。
    fp16_model = float16.convert_float_to_float16(
        model, keep_io_types=True, op_block_list=op_block_list or []
    )
    onnx.save(fp16_model, str(DST))
    size_mb = DST.stat().st_size / 1024 / 1024
    print(f"完成：{DST}（{size_mb:.1f} MB，原 {SRC.stat().st_size / 1024 / 1024:.1f} MB）")
    if op_block_list:
        print(f"  保留 fp32 的算子：{', '.join(op_block_list)}")
    return DST


def bench():
    import onnxruntime as ort

    x = np.random.rand(1, 3, 512, 512).astype(np.float32) * 2 - 1

    def run(path, label):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s = ort.InferenceSession(
            str(path), sess_options=so,
            providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        )
        names = {i.name for i in s.get_inputs()}
        feeds = {"input": x}
        if "weight" in names:
            feeds["weight"] = np.array([1.0], dtype=np.float32)
        # 预热
        for _ in range(3):
            out = s.run(None, feeds)[0]
        n = 15
        t0 = time.perf_counter()
        for _ in range(n):
            out = s.run(None, feeds)[0]
        ms = (time.perf_counter() - t0) / n * 1000
        print(f"{label}: {ms:.1f} ms/帧   provider={s.get_providers()}")
        return out, ms

    out32, ms32 = run(SRC, "fp32")
    if not DST.exists():
        print("先跑 --convert 生成 fp16 权重")
        return 2
    out16, ms16 = run(DST, "fp16")
    diff = float(np.abs(out32.astype(np.float32) - out16.astype(np.float32)).mean())
    print(f"平均绝对差 = {diff:.5f}（fp16 量化误差，1.0 量纲下越小越好）")
    print(f"提速 = {ms32 / ms16:.2f}×（{ms32:.1f} → {ms16:.1f} ms）")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument(
        "--op-block-list",
        default="ReduceSum,Sqrt,Div,Pow,Add,Mul,Reshape,Gather,Split,Concat,Gemm,Tile,Expand",
        help="保留 fp32 的算子（逗号分隔）。InstanceNorm 分解出的求和类算子"
        "在 fp16 下会溢出，必须留 fp32",
    )
    args = ap.parse_args()
    if args.convert:
        blocks = [s.strip() for s in args.op_block_list.split(",") if s.strip()]
        convert(blocks)
    if args.benchmark:
        return bench()
    if not args.convert and not args.benchmark:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
