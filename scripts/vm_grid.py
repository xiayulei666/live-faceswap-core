"""在 Voicemeeter 面板截图上画出坐标网格（用来确认 A/B 按钮的位置）。

用法：
    python scripts\\vm_grid.py <png> [x1,y1 x2,y2 ...]
会在图上标出候选点并输出网格，方便肉眼看准再点。
"""
from __future__ import annotations

import sys

from PIL import Image, ImageDraw


def main() -> int:
    p = sys.argv[1]
    im = Image.open(p).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    for x in range(0, w, 50):
        d.line([(x, 0), (x, h)], fill=(255, 0, 0), width=1)
        d.text((x + 2, 2), str(x), fill=(255, 255, 0))
    for y in range(0, h, 50):
        d.line([(0, y), (w, y)], fill=(255, 0, 0), width=1)
        d.text((2, y + 2), str(y), fill=(0, 255, 255))
    for spec in sys.argv[2:]:
        x, y = (int(v) for v in spec.split(","))
        d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(0, 255, 0), width=3)
        d.text((x + 12, y - 8), f"{x},{y}", fill=(0, 255, 0))
    out = p.replace(".png", "_grid.png")
    im.save(out)
    print(out, im.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
