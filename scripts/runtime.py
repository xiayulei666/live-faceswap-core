#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
runtime — CUDA 运行时引导（必须在 import onnxruntime 之前调用）

问题背景：
  本机 CUDA 13.2 Toolkit 在系统 PATH 里，而 onnxruntime-gpu 1.22（CUDA 12.2 构建）
  需要 CUDA 12 系列 + cuDNN 9。混用会导致 ORT 报 "Invalid handle. Cannot load symbol
  cudnnCreate" 甚至进程直接崩（0xC0000409）。

做法：
  1. 把项目 venv\Scripts 与 onnxruntime capi 目录登记进 DLL 搜索路径
  2. 把这两个目录插到 PATH 最前面，确保 cudart64_12 / cublas64_12 / cudnn64_9 先被命中
  3. 全部 CUDA DLL 直接从系统 torch/lib 复制而来（torch 2.11.0+cu128 自带 CUDA 12.8 运行时）
"""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _site_roots() -> list[Path]:
    """列出**所有**可能的 site-packages 目录。

    ⚠ 2026-12-13 修掉的真 bug：原来这里写死了 `ROOT/.venv\\Lib\\site-packages`。
    交付包里**不含 .venv**（INSTALL.md 让接收方自己建），于是：
    打包后的目录跑到 runtime.py → ORT_CAPI / TRT_LIBS 目录不存在 →
    CUDA DLL 没被登记 → `Invalid handle. Cannot load symbol cudnnCreate` → 直接崩（0xC0000409）。
    也就是「全量包解压就能跑」这件事，当时其实是**假的**，是端到端验证把它抓出来的。

    现在改成从**当前解释器**推目录，谁的 venv 都能用：
      ① 当前 venv 的 site-packages（sys.prefix）
      ② 基础 Python 的 site-packages（sys.base_prefix）—— torch / CUDA DLL 常在这儿
      ③ 用户 site-packages
    另外允许用环境变量 `LFS_TORCH_LIB` 显式指定 torch/lib。
    """
    roots: list[Path] = []

    def add(p) -> None:
        try:
            pp = Path(p)
        except TypeError:
            return
        if pp.is_dir() and pp not in roots:
            roots.append(pp)

    for prefix in (sys.prefix, getattr(sys, "base_prefix", sys.prefix)):
        if os.name == "nt":
            add(Path(prefix) / "Lib" / "site-packages")
        else:
            add(Path(prefix) / "lib" / "python3" / f"{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")
    for getter in (site.getsitepackages, site.getusersitepackages):
        try:
            for r in getter():
                add(r)
        except Exception:  # noqa: BLE001
            pass
    return roots


ROOTS = _site_roots()


def _find(rel: str) -> Path | None:
    for r in ROOTS:
        p = r / rel
        if p.is_dir():
            return p
    return None


# onnxruntime 的 capi 目录（cudart64_12 / cublas64_12 等）
ORT_CAPI = _find(Path("onnxruntime") / "capi")
# TensorRT 运行库（pip 装的 tensorrt-cu12-libs 把 nvinfer_10.dll 放在这里）
TRT_LIBS = _find("tensorrt_libs")


def _torch_lib() -> Path | None:
    """torch 自带的 CUDA DLL 目录（torch 2.11+cu128 自带 CUDA 12.8 运行时）。"""
    env = os.environ.get("LFS_TORCH_LIB", "").strip()
    if env:
        p = Path(env)
        return p if p.is_dir() else None
    p = _find(Path("torch") / "lib")
    if p is not None:
        return p
    # 基础 Python 里的 torch（venv 里没装 torch 时）
    base = Path(getattr(sys, "base_prefix", sys.prefix))
    for cand in (base / "Lib" / "site-packages" / "torch" / "lib",
                 base / "lib" / "python3" / f"{sys.version_info.major}.{sys.version_info.minor}"
                 / "site-packages" / "torch" / "lib"):
        if cand.is_dir():
            return cand
    return None


TORCH_LIB = _torch_lib()


def bootstrap() -> list[str]:
    """登记 DLL 目录并修正 PATH。返回登记的目录列表。"""
    dirs = [d for d in (ORT_CAPI, TORCH_LIB, TRT_LIBS) if d is not None and d.is_dir()]
    for d in dirs:
        try:
            os.add_dll_directory(str(d))
        except Exception:
            pass
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep)
    for d in reversed(dirs):
        s = str(d)
        if s in parts:
            parts.remove(s)
        parts.insert(0, s)
    os.environ["PATH"] = os.pathsep.join(parts)
    return [str(d) for d in dirs]


if __name__ == "__main__":
    print("site-packages 根目录:", [str(r) for r in ROOTS])
    print("DLL 目录:", bootstrap())
    import onnxruntime as ort

    print("ORT", ort.__version__, ort.get_available_providers())
