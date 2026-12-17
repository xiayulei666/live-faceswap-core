#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""小工具：用 UTF-8 正确地调 WebUI 的 API（PowerShell 会把中文设备名弄乱码）。

用法：python api_post.py <path> '<json>'
"""
from __future__ import annotations

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:13008"


def post(path: str, body: dict) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


if __name__ == "__main__":
    path = sys.argv[1]
    if path.startswith("GET:"):
        res = get(path[4:])
    else:
        body = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
        res = post(path, body)
    if isinstance(res, dict):
        res.pop("sources", None)
        res.pop("outputs", None)
        res.pop("candidates", None)
    print(json.dumps(res, ensure_ascii=False, indent=1))
