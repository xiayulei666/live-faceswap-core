#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""交付打包脚本 —— 把项目打成两个 zip：

  core（核心包）  = 代码 + 文档 + 源脸 + 报告类产物 + 结论图      （**不含模型**）
  full（全量包）  = 核心包内容 + 全部模型（4.0GB）+ 全部录像产物  （**可直接跑**）

刻意**不含**的东西（都在说明里写清楚为什么）：
  .venv/   —— 10GB，且写死了本机绝对路径，换机必坏（INSTALL.md 里有重建步骤）
  logs/    —— 运行日志（710MB），对移植毫无用处
  .trash/  —— 删除面孔的回收站
  __pycache__ / *.pyc

用法（PowerShell）：
    .venv\\Scripts\\python.exe scripts\\package_release.py                 # 两个都打
    .venv\\Scripts\\python.exe scripts\\package_release.py --only core     # 只打核心包
    .venv\\Scripts\\python.exe scripts\\package_release.py --only full
    .venv\\Scripts\\python.exe scripts\\package_release.py --out-dir D:\\交付
    .venv\\Scripts\\python.exe scripts\\package_release.py --only core --public   # GitHub 公开发布版

--public（公开发布版，2026-12-17 起）在正常包的基础上**再剔除**两类东西：
  ① 含真人实拍画面（人脸 / 房间摄像头画面）的产物图（PUBLIC_EXCLUDE_OUTPUT_IMAGES 列出的 14 个文件名）
  ② 开发期一次性脚本目录 scripts\\_oneshot_* 与 *.bak* 备份文件
（本地原包 / 全量包不受影响；只有显式加 --public 才剔除）

耗时（全量包 ≈ 5.2GB）：
    core 约 10~30 秒；full 约 3~8 分钟（写 5GB 的 zip；onnx 用 STORE 不压缩，省时间）

无效参数（别用）：
    --only      只接受 core / full，写别的直接报错退出
    --out-dir   必须是本地磁盘目录；路径不存在会创建
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "release"

# 版本号：写在项目根的 VERSION 文件里（例：V1.0）。
# 打包时读它 → 文件名带版本、包内也带一份 VERSION。
# 改了版本只要改 VERSION 再重打，不用动脚本。
VERSION_FILE = ROOT / "VERSION"


def read_version() -> str:
    try:
        v = VERSION_FILE.read_text(encoding="utf-8").strip()
    except Exception:  # noqa: BLE001
        v = ""
    return v or "V0.0"

# 永远排除的目录/文件
GLOBAL_EXCLUDE_DIRS = {".venv", "logs", ".trash", "__pycache__", "release", ".git"}
GLOBAL_EXCLUDE_SUFFIX = {".pyc", ".pyo"}

# 核心包里要带的「结论图」（名字匹配即带）。理由：这些图是各项结论的证据，
# 其余上百张是调参过程的中间截图，留在全量包里即可。
CORE_IMAGE_PATTERNS = (
    "flip_demo_", "ab_cache_walk", "ab_parser_cache", "ab_enhance", "ab_region",
    "swap_models_side_by_side", "hyperswap_result", "hyperswap_compare",
    "vcam_content_check", "live_preview_compare", "webui_preview_region",
    "webui_preview_draggable", "webui_preview_resizable", "loopback_switch_compare",
    "ident_", "live_noenh2_strip", "live_fix_strip",
)

# 根目录白名单（核心包/全量包都带）
ROOT_FILES = (
    "README.md", "requirement.md", "INSTALL.md", "requirements.txt", "LICENSE",
    "install_env.bat",
    "start_webui.bat", "stop_webui.bat",
    "start_live_mjpeg.bat", "start_换脸摄像头.bat", "stop_换脸摄像头web.bat",
    "VERSION",
)

# 文档目录
DOC_FILES = ("docs/需求说明书.md", "docs/开发记录.md", "docs/交付说明-V1.2.docx",
             "docs/README-换脸核心包.md")

# --public 额外剔除的产物图（outputs/ 下的文件名）：含真人实拍画面（人脸 / 房间摄像头画面），
# 2026-12-17 上 GitHub（public 仓库）时按 paul 的选择剔除（"公开版剔除实拍图"）。
PUBLIC_EXCLUDE_OUTPUT_IMAGES = frozenset({
    "ab_cache_walk_worst.png",
    "ab_cache_walk_worst_rotate.png",
    "ab_parser_cache_worst.png",
    "ab_region_full.png",
    "ab_region_zoom.png",
    "flip_demo_none_vs_output.png",
    "ident_source_face_clear__camera_frame.png",
    "live_fix_strip.png",
    "live_noenh2_strip.png",
    "live_preview_compare.jpg",
    "loopback_switch_compare.png",
    "webui_preview_draggable.png",
    "webui_preview_region.png",
    "webui_preview_resizable.png",
})


def _public_excluded(rel: str) -> bool:
    """--public 时该不该剔除这个包内相对路径（POSIX 斜杠）。"""
    parts = rel.split("/")
    base = parts[-1]
    if len(parts) == 2 and parts[0] == "outputs" and base in PUBLIC_EXCLUDE_OUTPUT_IMAGES:
        return True
    if any(p.startswith("_oneshot_") for p in parts):
        return True
    if "_gh_publish" in parts:
        return True
    if ".bak" in base:
        return True
    return False

# 包的种类 → 中文名（介绍文档的文件名用中文，zip 用英文）
KIND_CN = {"core": "核心", "full": "全量"}
DOC_FILES += tuple(f"docs/介绍-{KIND_CN[k]}包.md" for k in ("core", "full"))


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def selftest() -> list[str]:
    """跑前自检：缺东西就别打出一个半残的包。"""
    problems = []
    for f in ("README.md", "scripts/faceswap.py", "scripts/webui.py",
              "scripts/package_release.py", "docs/需求说明书.md", "VERSION"):
        if not (ROOT / f).exists():
            problems.append(f"缺文件：{f}")
    if not (ROOT / "assets").is_dir():
        problems.append("缺 assets 目录（源脸）")
    if not (ROOT / "scripts").is_dir():
        problems.append("缺 scripts 目录")
    # 打包脚本自身可编译（语法错就别浪费几分钟写包）
    import py_compile

    try:
        py_compile.compile(str(ROOT / "scripts" / "package_release.py"), doraise=True)
    except py_compile.PyCompileError as e:
        problems.append(f"package_release.py 语法错误：{e}")
    return problems


def collect_core(public: bool = False) -> list[tuple[Path, str]]:
    """核心包文件清单：[(磁盘路径, 包内相对路径)]。public=True 为 GitHub 公开发布版（多剔除两类）。"""
    items: list[tuple[Path, str]] = []

    def add(p: Path, rel: str) -> None:
        if p.is_file():
            if public and _public_excluded(rel):
                return
            items.append((p, rel))

    for f in ROOT_FILES:
        add(ROOT / f, f)
    for f in DOC_FILES:
        add(ROOT / f, f)

    # README 用的两张控制台截图（深色 / 浅色）
    shots = ROOT / "docs" / "screenshots"
    if shots.is_dir():
        for p in sorted(shots.rglob("*")):
            if p.is_file():
                add(p, str(p.relative_to(ROOT)).replace("\\", "/"))

    # scripts/ 全部（去掉 __pycache__）
    for p in sorted((ROOT / "scripts").rglob("*")):
        if p.is_dir() or p.suffix in GLOBAL_EXCLUDE_SUFFIX:
            continue
        if any(part in GLOBAL_EXCLUDE_DIRS for part in p.relative_to(ROOT).parts[:-1]):
            continue
        add(p, str(p.relative_to(ROOT)).replace("\\", "/"))

    # assets/ 源脸
    for p in sorted((ROOT / "assets").rglob("*")):
        if p.is_file():
            add(p, str(p.relative_to(ROOT)).replace("\\", "/"))

    # outputs/：报告类小文件（json/txt）全带；图片按结论图白名单带
    out = ROOT / "outputs"
    if out.is_dir():
        for p in sorted(out.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if p.suffix.lower() in (".json", ".txt"):
                add(p, rel)
            elif p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                if any(p.name.startswith(pre) for pre in CORE_IMAGE_PATTERNS):
                    add(p, rel)
    return items


def collect_full(core_items: list[tuple[Path, str]]) -> list[tuple[Path, str]]:
    """全量包 = 核心包 + models/ + outputs 全部（含录像）"""
    items = list(core_items)
    seen = {rel for _, rel in items}

    models = ROOT / "models"
    if models.is_dir():
        for p in sorted(models.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(ROOT)).replace("\\", "/")
                if rel not in seen:
                    items.append((p, rel))
                    seen.add(rel)

    out = ROOT / "outputs"
    if out.is_dir():
        for p in sorted(out.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if rel not in seen:
                items.append((p, rel))
                seen.add(rel)
    return items


def build_zip(items: list[tuple[Path, str]], zip_path: Path, prefix: str) -> tuple[int, int]:
    """写 zip。onnx/mp4 这类已压缩的用 STORE（省 CPU，省时间），其余用 DEFLATE。"""
    total_bytes = 0
    count = 0
    tmp = zip_path.with_suffix(".zip.part")
    if tmp.exists():
        tmp.unlink()
    t0 = time.time()
    with zipfile.ZipFile(tmp, "w", allowZip64=True, compresslevel=1) as z:
        for src, rel in items:
            arc = f"{prefix}/{rel}"
            try:
                z.write(src, arc, compress_type=zipfile.ZIP_STORED
                        if src.suffix.lower() in (".onnx", ".mp4", ".zip", ".jpg", ".png")
                        else zipfile.ZIP_DEFLATED)
            except OSError as e:
                print(f"  [跳过] {rel}: {e}")
                continue
            total_bytes += src.stat().st_size
            count += 1
            if count % 200 == 0:
                print(f"  ... 已写 {count}/{len(items)} 个文件（{time.time() - t0:.0f}s）", flush=True)
    os.replace(tmp, zip_path)
    return count, total_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description="打包 live-faceswap 交付包")
    ap.add_argument("--only", choices=["core", "full"], default="",
                    help="只打某一个包（默认两个都打）")
    ap.add_argument("--out-dir", default=str(RELEASE), help="输出目录（默认 release\\）")
    ap.add_argument("--public", action="store_true",
                    help="GitHub 公开发布版：额外剔除含真人实拍的产物图、_oneshot_* 与 *.bak* 备份")
    args = ap.parse_args()

    problems = selftest()
    if problems:
        print("[打包] 自检不通过，先别打：")
        for p in problems:
            print("  - " + p)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d")
    prefix = "live-faceswap"
    version = read_version()
    print(f"[打包] 版本 = {version}")

    core_items = collect_core(public=args.public)
    if args.public:
        print(f"[打包] --public：剔除实拍图 {len(PUBLIC_EXCLUDE_OUTPUT_IMAGES)} 个文件名 + scripts/_oneshot_* + *.bak* 备份")
    targets = []
    if args.only in ("", "core"):
        targets.append(("core", core_items))
    if args.only in ("", "full"):
        targets.append(("full", collect_full(core_items)))

    for kind, items in targets:
        zip_path = out_dir / f"{prefix}-{kind}_{version}_{stamp}.zip"
        # 包内的顶层目录名跟 zip 文件名保持一致（解压出来不会出现
        # 「zip 叫 V1.1、里面却叫 live-faceswap-core」这种对不上的情况）
        inner = f"{prefix}-{kind}_{version}_{stamp}"
        print(f"[打包] {kind}：{len(items)} 个文件，原始 {human(sum(p.stat().st_size for p, _ in items))}")
        t0 = time.time()
        n, raw = build_zip(items, zip_path, inner)
        dt = time.time() - t0
        print(f"[打包] 完成 → {zip_path}")
        print(f"        {n} 个文件 / 压缩后 {human(zip_path.stat().st_size)} / 耗时 {dt:.0f}s")

    # 打包说明放一份到输出目录，方便直接发
    for kind in ("core", "full"):
        src = ROOT / "docs" / f"介绍-{KIND_CN[kind]}包.md"
        dst = out_dir / f"介绍-{KIND_CN[kind]}包.md"
        if src.exists():
            dst.write_bytes(src.read_bytes())
            print(f"[打包] 说明已复制 → {dst}")
    print("[打包] 完。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
