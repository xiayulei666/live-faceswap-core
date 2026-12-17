import hashlib
import sys

from pathlib import Path

base = Path(r"C:\AI\live-faceswap\outputs\diag")
names = sys.argv[1:]
for n in names:
    d = (base / n).read_bytes()
    print(n, len(d), hashlib.md5(d).hexdigest())
