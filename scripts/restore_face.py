"""从回收站（.trash）里把之前删掉的脸放回 assets。

页面上那个「撤销删除」按钮只能撤销**最近一次**删除；
如果你删了好几张、或者想找回更早的那张，就用这个脚本。

用法：
    .venv\\Scripts\\python.exe scripts\\restore_face.py --list
    .venv\\Scripts\\python.exe scripts\\restore_face.py --name source_face_dsc4770_20261213-170839.jpg
    .venv\\Scripts\\python.exe scripts\\restore_face.py --all      # 全部放回（重名会自动加 _1）

说明：
  - 放回的是**文件名去掉时间戳后缀**的原名（和页面「撤销删除」同一套规则）；
  - 如果原名是上传过的脸（不匹配 source_face* / source_portrait），
    会顺手登记回 outputs\\uploaded_faces.json，否则页面上看不见它；
  - 不会覆盖 assets 里已有的同名文件（会自动加 _1 后缀）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
TRASH = ROOT / ".trash"
REGISTRY = ROOT / "outputs" / "uploaded_faces.json"
SOURCE_GLOBS = ("source_face*.jpg", "source_face*.png", "source_portrait.jpg")


def list_trash() -> list[Path]:
    if not TRASH.is_dir():
        return []
    return sorted(TRASH.glob("*"), key=lambda p: p.stat().st_mtime)


def register(name: str) -> None:
    """把上传过的脸登记回列表（否则页面 /api/sources 看不见它）。"""
    try:
        data = json.loads(REGISTRY.read_text(encoding="utf-8-sig")) if REGISTRY.exists() else []
    except (OSError, json.JSONDecodeError):
        data = []
    if not isinstance(data, list):
        data = []
    if any(Path(name).match(g) for g in SOURCE_GLOBS):
        return
    if name not in data:
        data.append(name)
        REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        REGISTRY.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def restore(path: Path) -> Path:
    stem = path.stem
    orig = stem.rsplit("_", 1)[0] + path.suffix
    dst = ASSETS / orig
    n = 1
    while dst.exists():
        orig = f"{stem.rsplit('_', 1)[0]}_{n}{path.suffix}"
        dst = ASSETS / orig
        n += 1
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dst))
    register(dst.name)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description="从 .trash 恢复删掉的人脸")
    ap.add_argument("--list", action="store_true", help="只列回收站，不动文件")
    ap.add_argument("--name", default="", help="要恢复的文件名（回收站里的原名）")
    ap.add_argument("--all", action="store_true", help="全部恢复")
    args = ap.parse_args()

    items = list_trash()
    if not items:
        print("[restore] 回收站是空的")
        return 0

    if args.list or not (args.name or args.all):
        print("[restore] 回收站内容：")
        for p in items:
            size = p.stat().st_size / 1024
            print(f"  {p.name}  ({size:.0f} KB)")
        print("\n用法：--name <上面的文件名>  恢复某一个；--all  全部恢复")
        return 0

    targets = items if args.all else [p for p in items if p.name == args.name]
    if not targets:
        print(f"[restore] 回收站里没有 {args.name}")
        return 1
    for p in targets:
        dst = restore(p)
        print(f"[restore] 已放回：{dst.relative_to(ROOT)}")
    print(f"[restore] 共恢复 {len(targets)} 个。刷新页面就能在卡①看到。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
