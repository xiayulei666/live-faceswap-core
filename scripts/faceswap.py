#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
live-faceswap — 实时换脸管线（M1：只做脸）

单入口 + 配置化参数 + 跑前自检 + 产物级验证。

管线：摄像头/视频/图片 → YuNet 检测 → ArcFace 模板对齐 → ArcFace(w600k_r50) 抽 512 维身份向量
      → 乘 inswapper 模型内置投影矩阵 buff2fs → inswapper_128 换脸
      → 反仿射贴回 → 羽化混合 → 预览窗口 / 录像 / 指标 JSON

输入契约（按 FaceFusion 3.6 的成熟实现对齐，已用「目标自身重建」与人脸验证双重校准）：
  · 检测    : OpenCV YuNet（Apache-2.0），不用 InsightFace buffalo_l（仅限非商用研究）
  · 身份向量: ArcFace w600k_r50，112×112，模板 arcface_112_v2，RGB 且 (x-127.5)/127.5
  · 身份投影: source = (embedding @ buff2fs) / ||embedding||，buff2fs = inswapper 权重最后一个 initializer
  · 换脸输入: target 128×128，模板 arcface_128，RGB 且 [0,1]
  · 输出    : RGB [0,1] → 转 BGR 贴回

用法示例：
  # 离线图片测试（不需要摄像头）
  python scripts\\faceswap.py --source assets\\source_portrait.jpg --input image:assets\\target_portrait.jpg --out outputs\\img_test.mp4

  # 摄像头实时预览
  python scripts\\faceswap.py --source assets\\source_portrait.jpg --input camera:0 --mode preview

  # 摄像头实时 + 录 15 秒 + 出指标
  python scripts\\faceswap.py --source assets\\source_portrait.jpg --input camera:0 --mode record --seconds 15 --out outputs\\cam_test.mp4

退出码：0 成功；2 参数/文件问题；3 环境自检失败。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mjpeg_sink import MjpegSink  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

MODEL_YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
MODEL_ARCFACE = MODELS / "buffalo_l" / "w600k_r50.onnx"
MODEL_INSWAPPER = MODELS / "ff_inswapper_128.onnx"
MODEL_GFPGAN = MODELS / "gfpgan_1.4.onnx"
MODEL_FACE_PARSER = MODELS / "bisenet_resnet_34.onnx"
MODEL_HYPERSWAP = MODELS / "hyperswap_1a_256.onnx"

# hyperswap 的输入契约（照 FaceFusion processors/modules/face_swapper/core.py 抄）
HYPERSWAP_SIZE = 256
HYPERSWAP_MEAN = 0.5
HYPERSWAP_STD = 0.5

# 人脸解析（bisenet_resnet_34，yakhyo，MIT）的类别索引。
# 只取「皮肤 + 五官」——**不要 neck(14) / cloth(16) / hair(17)**：
# 脖子和衣服保持原图，白衬衫领子才不会被生成模型抹掉；头发保持原图，矩形接缝也不会出现。
FACE_PARSER_REGION_SET = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)

# GFPGAN 的对齐模板（FaceFusion face_helper.WARP_TEMPLATE_SET，ffhq_512）
TEMPLATE_FFHQ_512 = np.array(
    [
        [0.37691676, 0.46864664],
        [0.62285697, 0.46912813],
        [0.50123859, 0.61331904],
        [0.39308822, 0.72541100],
        [0.61150205, 0.72490465],
    ],
    dtype=np.float32,
)
ENHANCE_SIZE = 512
FACE_SIZE = 128

# 归一化模板（0~1），来自 FaceFusion 3.6 face_helper.WARP_TEMPLATE_SET
TEMPLATE_ARC_112_V2 = np.array(
    [
        [0.34191607, 0.46157411],
        [0.65653393, 0.45983393],
        [0.50022500, 0.64050536],
        [0.37097589, 0.82469196],
        [0.63151696, 0.82325089],
    ],
    dtype=np.float32,
)
TEMPLATE_ARC_128 = np.array(
    [
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453],
    ],
    dtype=np.float32,
)

# 检测用的缩略图长边上限（YuNet 在全分辨率上很慢，缩到 640 大约省 3~4 倍）
DETECT_MAX_SIDE = 640

# 源脸色调归一化参数（见 normalize_source_tone）
SOURCE_TONE_TARGET_L = 145.0     # 正常肤色的中间亮度
SOURCE_TONE_CONTRAST = 0.90      # 亮度对比压缩系数
SOURCE_TONE_CHROMA = 0.85        # 色度向中位数收缩（压掉浓妆/口红）
SOURCE_TONE_BRIGHT_FROM = 175.0  # 超过这个亮度算"高光区"
SOURCE_TONE_BRIGHT_KILL = 0.75   # 高光区的高频细节压掉的比例


# ---------------------------------------------------------------- 基础工具
def template_points(template: np.ndarray, size: int) -> np.ndarray:
    return template * np.float32(size)


def align_face(img: np.ndarray, landmarks: np.ndarray, template: np.ndarray, size: int):
    """把脸按模板对齐到 size×size（BGR uint8）。

    矩阵方向：estimateAffinePartial2D(landmarks → template) 得到 M(image→template)，
    cv2.warpAffine 默认会内部取逆，即 dst(x,y)=src(M⁻¹(x,y))，正好把脸采到模板空间。
    """
    tmpl = template_points(template, size)
    M, _ = cv2.estimateAffinePartial2D(
        landmarks.reshape(-1, 1, 2), tmpl.reshape(-1, 1, 2), method=cv2.RANSAC,
        ransacReprojThreshold=100,
    )
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(
            landmarks.reshape(-1, 1, 2), tmpl.reshape(-1, 1, 2), method=cv2.LMEDS
        )
    if M is None:
        return None, None
    crop = cv2.warpAffine(
        img, M, (size, size), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA
    )
    return crop, M


def yunet_landmarks(face_row: np.ndarray) -> np.ndarray:
    """YuNet 输出行 → 5 点（顺序：模板顺序，即 图像右眼 / 图像左眼 / 鼻 / 图像右嘴角 / 图像左嘴角）。"""
    return np.array(
        [
            [face_row[4], face_row[5]],
            [face_row[6], face_row[7]],
            [face_row[8], face_row[9]],
            [face_row[10], face_row[11]],
            [face_row[12], face_row[13]],
        ],
        dtype=np.float32,
    )


def to_arcface_input(crop_bgr: np.ndarray) -> np.ndarray:
    """ArcFace 输入：RGB，(x-127.5)/127.5。"""
    x = crop_bgr[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])


def to_inswapper_input(crop_bgr: np.ndarray) -> np.ndarray:
    """inswapper target 输入：RGB，[0,1]。"""
    x = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])


def from_inswapper_output(out: np.ndarray) -> np.ndarray:
    """inswapper 输出：RGB [0,1] → BGR uint8。"""
    x = np.transpose(out[0], (1, 2, 0))[:, :, ::-1] * 255.0
    return np.clip(x, 0, 255).astype(np.uint8).copy()


def face_skin_mask(size: int, template: np.ndarray) -> np.ndarray:
    """人脸皮肤区的椭圆掩码（用于取肤色统计）。

    用**中位数**而不是均值：眼里、唇、眉毛这些深色像素只占少数，
    中位数不会被它们拉偏，取到的就是"皮肤本色"。
    """
    pts = template_points(template, size)
    eye_y = float(pts[:2, 1].mean())
    mouth_y = float(pts[3:, 1].mean())
    cx = float(pts[:2, 0].mean())
    eye_dist = float(abs(pts[1, 0] - pts[0, 0]))
    cy = eye_y + (mouth_y - eye_y) * 0.5
    ry = (mouth_y - eye_y) * 0.85
    rx = eye_dist * 1.15
    mask = np.zeros((size, size), np.uint8)
    cv2.ellipse(mask, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, 255, -1)
    return mask


def match_skin_tone(src_bgr: np.ndarray, ref_bgr: np.ndarray, template: np.ndarray) -> np.ndarray:
    """把 src 的肤色对齐到 ref（目标原本的肤色）。

    为什么需要：inswapper 输出的脸**带着源脸的影棚光**（偏白偏粉），
    贴到目标脸上会出现"脸是一块、脖子是另一块"的色差 —— 这是"不协调"的另一半原因，
    和脸型骨架无关。

    做法：LAB 空间，逐通道取**中位数**做平移。
    不用均值/标准差缩放：源脸与目标脸的对比度差异不像色相差异那么刺眼，
    缩放容易把五官细节一起拉坏（过度锐化/发灰）。
    """
    if src_bgr.shape[:2] != ref_bgr.shape[:2]:
        return src_bgr
    size = src_bgr.shape[0]
    mask = face_skin_mask(size, template)
    if mask.sum() < 64:
        return src_bgr
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = mask > 0
    med_src = np.median(src_lab[m], axis=0)
    med_ref = np.median(ref_lab[m], axis=0)
    delta = med_ref - med_src
    # 亮度（L）限制一下位移量，避免极端情况下把脸调成惨白/死黑
    delta[0] = float(np.clip(delta[0], -40.0, 40.0))
    out = src_lab + delta.reshape(1, 1, 3)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def compute_tone_delta(src_bgr: np.ndarray, ref_bgr: np.ndarray, template: np.ndarray):
    """算出色调对齐需要的 LAB 位移量（不直接改图）。

    返回 [dL, da, db]。调用方可以把它套到**任意取景**的同一张脸上
    （128 裁剪和 512 裁剪是同一个人的同一套肤色，位移量通用）。
    这样增强路径就不用再额外裁一次 512 来取参考，省一次 512 warp + 一次 512 LAB 转换。
    """
    if src_bgr.shape[:2] != ref_bgr.shape[:2]:
        return None
    size = src_bgr.shape[0]
    mask = face_skin_mask(size, template) > 0
    if mask.sum() < 64:
        return None
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = mask > 0
    delta = np.median(ref_lab[m], axis=0) - np.median(src_lab[m], axis=0)
    delta[0] = float(np.clip(delta[0], -40.0, 40.0))
    return delta


def apply_tone_delta(bgr: np.ndarray, delta) -> np.ndarray:
    """把 LAB 位移量套到一张图上。"""
    if delta is None:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.clip(lab + np.asarray(delta).reshape(1, 1, 3), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def normalize_source_tone(crop_bgr: np.ndarray, template: np.ndarray, flatten: bool = True) -> np.ndarray:
    """把源脸的色调压回"正常照片"范围，再去抽身份向量。

    为什么需要（2026-12-13 实测）：
    inswapper 只吃源脸的 **512 维身份向量**，不吃源脸像素。
    但 ArcFace 身份向量里**编码了光照/磨皮/妆容/局部高光**。
    实测：一张影棚高调美颜图（皮肤 L 均值 192 vs 正常 148）当源脸时，
    换出来的脸上会出现**成片白块**（眉骨上方 / 鼻梁 / 下巴 / 额头），
    位置正好对应源脸的亮眼影和高光。

    两步：
    1) **压亮部局部异常**（频率分离）：
       L = 低频(强高斯) + 高频(细节)；只在**偏亮的像素**上衰减高频。
       → 高光块/涂抹痕迹被抹平，但五官轮廓和正常范围的细节都保留。
       （早期版本把整个 L 通道糊掉 → 身份向量变糊、产物发灰，已废弃）
    2) **全局色调归一化**：亮度中位数拉到 145、对比略压、色度向中位数收。

    只改**源脸**，不碰目标脸。
    """
    size = crop_bgr.shape[0]
    mask = face_skin_mask(size, template) > 0
    if mask.sum() < 64:
        return crop_bgr
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]

    if flatten:
        sigma = max(4.0, size * 0.07)
        base = cv2.GaussianBlur(L, (0, 0), sigmaX=sigma, sigmaY=sigma)
        detail = L - base
        # 偏亮程度 0~1：只有越亮的像素越会被压掉高频
        bright = np.clip((L - SOURCE_TONE_BRIGHT_FROM) / 45.0, 0.0, 1.0)
        L = base + detail * (1.0 - SOURCE_TONE_BRIGHT_KILL * bright)

    med_flat = float(np.median(L[mask]))
    med = np.median(lab[mask], axis=0)
    L_new = SOURCE_TONE_TARGET_L + (L - med_flat) * SOURCE_TONE_CONTRAST
    ab = med[1:].reshape(1, 1, 2) + (lab[:, :, 1:] - med[1:].reshape(1, 1, 2)) * SOURCE_TONE_CHROMA
    out = np.dstack([L_new, ab])
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def eye_region_mask(size: int, template: np.ndarray) -> np.ndarray:
    """眼睛区域掩码（两只眼）。

    用途：inswapper 在眼部区域容易生成暗色条纹/斑块（目标低头、半闭眼时尤其明显）。
    把**目标原本的眼睛**贴回去，能直接消掉这类伪影。

    掩码由模板的 5 点关键点算出：第 0、1 点是两只眼。
    """
    pts = template_points(template, size)
    ex = float(abs(pts[1, 0] - pts[0, 0]))
    eye_y = float(pts[:2, 1].mean())
    mask = np.zeros((size, size), np.uint8)
    rx = max(3, int(ex * 0.62))
    ry = max(2, int(ex * 0.34))
    for p in pts[:2]:
        cv2.ellipse(
            mask,
            (int(p[0]), int(p[1])),
            (rx, ry),
            0, 0, 360, 255, -1,
        )
    # 边缘羽化，避免贴回眼睛时出现硬边
    blur = max(3, int(ex * 0.35) | 1)
    mask = cv2.GaussianBlur(mask, (blur, blur), 0)
    return (mask.astype(np.float32) / 255.0)[:, :, None]


def compose_affine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """复合两个仿射：先 a 后 b（即 b∘a）。2×3 形式。"""
    a3 = np.vstack([a, [0.0, 0.0, 1.0]])
    b3 = np.vstack([b, [0.0, 0.0, 1.0]])
    return (b3 @ a3)[:2]


def create_box_mask(size: int, blur: float = 0.3) -> np.ndarray:
    """裁剪空间里的方块羽化遮罩（对齐 FaceFusion 的 create_box_mask）。

    做法与 FaceFusion 一致：中间全 1，四边按 blur 切掉一圈，再高斯羽化。
    在**裁剪空间**生成、贴回时随裁剪一起 warp，等价于 FaceFusion 的
    `create_box_mask(crop) → paste_back(crop, mask, affine)`。

    关键：遮罩必须在裁剪空间生成。
    之前在整帧上画方块再 warp，边缘羽化量随帧尺寸变化 → 接缝不可控。
    """
    blur_amount = int(size * 0.5 * blur)
    blur_area = max(blur_amount // 2, 1)
    mask = np.ones((size, size), np.float32)
    mask[:blur_area, :] = 0.0
    mask[-blur_area:, :] = 0.0
    mask[:, :blur_area] = 0.0
    mask[:, -blur_area:] = 0.0
    if blur_amount > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), blur_amount * 0.25)
    return mask


def paste_back(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray, M_img2tmpl: np.ndarray) -> np.ndarray:
    """把裁剪空间的结果按仿射贴回整帧（对齐 FaceFusion 的 paste_back）。

    矩阵方向：align_face 返回的 M 是「图像→模板」，
    cv2.warpAffine 内部取逆 → 贴回要传 M 的逆（与 FaceFusion 的 paste_matrix 同义）。
    只在受影响的外接矩形里做 warp，比整帧 warp 快很多。
    """
    h, w = frame.shape[:2]
    ch, cw = crop.shape[:2]
    inv = cv2.invertAffineTransform(M_img2tmpl)
    corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32)
    pts = cv2.transform(corners.reshape(-1, 1, 2), inv).reshape(-1, 2)
    x1, y1 = np.clip(np.floor(pts.min(axis=0)).astype(int), [0, 0], [w, h])
    x2, y2 = np.clip(np.ceil(pts.max(axis=0)).astype(int), [0, 0], [w, h])
    if x2 <= x1 or y2 <= y1:
        return frame
    pw, ph = x2 - x1, y2 - y1
    pm = inv.copy()
    pm[0, 2] -= x1
    pm[1, 2] -= y1
    m = cv2.warpAffine(mask, pm, (pw, ph), flags=cv2.INTER_LINEAR).clip(0.0, 1.0)[:, :, None]
    img = cv2.warpAffine(crop, pm, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = frame.copy()
    region = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = (region * (1.0 - m) + img.astype(np.float32) * m).astype(np.uint8)
    return out


# ---------------------------------------------------------------- 核心类
class FaceEnhancer:
    """GFPGAN 人脸增强（TencentARC，Apache-2.0）。

    作用：inswapper 只生成 128×128，贴回时会被放大 2~2.6 倍 → 发软。
    这里把**已经换过脸的整帧**按 GFPGAN 自己的 ffhq_512 取景裁成 512，
    过一遍修复网络，再按 ffhq_512 的贴回矩阵贴回。

    ⚠ 关键（踩过的坑）：**不能**把 128 结果重采样到 512 再喂 GFPGAN。
    arcface_128 的取景比 ffhq_512 更"放大"（眼距占幅 0.275 vs 0.246），
    128 画幅的内容盖不满 512 画幅 → 边缘出现无源像素 → 黑边，
    GFPGAN 会把黑边当内容重建 → 贴回后是**可见的旋转方块 + 黑边**。
    正解（FaceFusion face_enhancer/core.py）：从整帧重新裁 ffhq_512。
    """

    def __init__(self, weight: float = 1.0, verbose: bool = True, provider: str = "cuda",
                 use_trt: bool = False):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = []
        if provider == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            if use_trt and "TensorrtExecutionProvider" in ort.get_available_providers():
                # TensorRT EP：UNet 上通常比纯 CUDA EP 快 2~3 倍
                cache = ROOT / "logs" / "trt_cache"
                cache.mkdir(parents=True, exist_ok=True)
                providers = [
                    (
                        "TensorrtExecutionProvider",
                        {
                            "device_id": 0,
                            "trt_fp16_enable": False,
                            "trt_engine_cache_enable": True,
                            "trt_engine_cache_path": str(cache),
                        },
                    ),
                    ("CUDAExecutionProvider", {"device_id": 0}),
                    "CPUExecutionProvider",
                ]
            else:
                providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(MODEL_GFPGAN), sess_options=so, providers=providers)
        self.inputs = {i.name: i for i in self.session.get_inputs()}
        self.weight = weight
        # TensorRT 的质量保险：启动时跟 CUDA 版对拍一次，差异过大就退回 CUDA。
        # （踩过：TRT 开 fp16 时 InstanceNorm 溢出 → 输出暗红 → 整张脸黑掉一片）
        if use_trt and self.session.get_providers()[0] == "TensorrtExecutionProvider":
            self._verify_against_cuda(verbose)
        if verbose:
            print(
                f"[faceswap] 人脸增强 GFPGAN 已加载，provider={self.session.get_providers()}，"
                f"输入={ {k: v.shape for k, v in self.inputs.items()} }",
                flush=True,
            )

    def _verify_against_cuda(self, verbose: bool, tol: float = 6.0):
        """拿同一份随机输入对拍 TRT 与 CUDA，差异太大就退回 CUDA EP。"""
        import onnxruntime as ort

        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            ref = ort.InferenceSession(
                str(MODEL_GFPGAN), sess_options=so,
                providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
            )
            x = np.random.RandomState(0).rand(1, 3, 512, 512).astype(np.float32) * 2 - 1
            feeds_trt = {"input": x}
            feeds_cuda = {"input": x}
            for feeds, sess in ((feeds_trt, self.session), (feeds_cuda, ref)):
                if "weight" in {i.name for i in sess.get_inputs()}:
                    feeds["weight"] = np.array([self.weight], dtype=np.float32)
            a = self.session.run(None, feeds_trt)[0].astype(np.float32)
            b = ref.run(None, feeds_cuda)[0].astype(np.float32)
            diff = float(np.abs(a - b).mean())
            if diff > tol:
                print(
                    f"[faceswap] ⚠ TensorRT 输出与 CUDA 差异过大（平均差 {diff:.2f} > {tol}）"
                    f" → 自动退回 CUDA EP（常见原因：TRT 开了 fp16，InstanceNorm 溢出）",
                    flush=True,
                )
                so2 = ort.SessionOptions()
                so2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(
                    str(MODEL_GFPGAN), sess_options=so2,
                    providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
                )
                self.inputs = {i.name: i for i in self.session.get_inputs()}
            elif verbose:
                print(f"[faceswap] TensorRT 输出校验通过（与 CUDA 平均差 {diff:.2f}）", flush=True)
        except Exception as e:
            print(f"[faceswap] ⚠ TensorRT 校验跳过：{e}", flush=True)

    def enhance(self, crop512_bgr: np.ndarray) -> np.ndarray:
        """已经是 ffhq_512 对齐的 512 裁剪 → 增强后的 512（BGR uint8）。"""
        x = crop512_bgr[:, :, ::-1].astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])
        feeds = {}
        for name in self.inputs:
            if name == "input":
                feeds[name] = x
            elif name == "weight":
                feeds[name] = np.array([self.weight], dtype=np.float32)
        out = self.session.run(None, feeds)[0]
        y = np.clip(out[0].transpose(1, 2, 0), -1, 1)
        y = (y + 1) / 2 * 255.0
        return np.clip(y, 0, 255).astype(np.uint8)[:, :, ::-1].copy()


class FaceParser:
    """人脸解析（bisenet_resnet_34）——用来做 region mask。

    为什么需要（2026-12-13 实测）：
      GFPGAN 是「人脸修复」模型，它不理解前景/背景关系，会把 512 取景框里的
      **白衬衫领子、脖子、头发**当成要修的脏东西直接抹平成脖子。
      结果贴回后领子变成半透明残影 → 看起来「脸和衣服前后关系乱」。

    做法：解析出「哪些像素是皮肤/五官」，贴回时**只替换这些像素**，
      衣服、头发、脖子一律保留原图。代数上等于「不让生成模型碰它不该碰的像素」。
    """

    def __init__(self, provider: str = "cuda", verbose: bool = True, size: int = 512):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        if provider == "cuda" and "CUDAExecutionProvider" in avail:
            providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(MODEL_FACE_PARSER), sess_options=so, providers=providers)
        self.size = int(size)
        self.ms_avg = 0.0
        if verbose:
            print(f"[faceswap] 人脸解析已加载，provider={self.session.get_providers()}", flush=True)

    def parse(self, crop_bgr: np.ndarray) -> np.ndarray:
        """输入 BGR 裁剪 → 类别标签图（argmax 后的 HxW int 数组）。"""
        img = cv2.resize(crop_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])
        t0 = time.perf_counter()
        out = self.session.run(None, {"input": x})[0][0]
        self.ms_avg = self.ms_avg * 0.9 + (time.perf_counter() - t0) * 1000 * 0.1
        return out.argmax(0)

    def region_mask(self, crop_bgr: np.ndarray, blur: float = 5.0) -> np.ndarray:
        """返回 0~1 的 region mask（皮肤+五官），尺寸与输入裁剪一致。

        后处理与 FaceFusion create_region_mask 一致：
        二值化 → 缩放回原尺寸 → 高斯羽化 → clip(0.5,1) 归一化到 0/1。
        """
        labels = self.parse(crop_bgr)
        m = np.isin(labels, FACE_PARSER_REGION_SET).astype(np.float32)
        h, w = crop_bgr.shape[:2]
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        sigma = blur
        m = cv2.GaussianBlur(m.clip(0, 1), (0, 0), sigma)
        m = (m.clip(0.5, 1.0) - 0.5) * 2
        return np.clip(m, 0, 1)


class FaceSwapper:
    def __init__(self, source_path, provider: str = "cuda", verbose: bool = True,
                 enhance: bool = False, enhance_weight: float = 1.0,
                 enhance_blend: float = 0.7, mask_blur: float = 0.3,
                 tone_match: bool = True, source_tone_norm: bool = True,
                 source_tone_flatten: bool = True, enhance_trt: bool = False,
                 preserve_eyes: bool = False, region_mask: bool = True,
                 parser_cache: bool = True, swap_model: str = "inswapper",
                 hyperswap_region_mask: bool = False, fine_timing: bool = False):
        self.verbose = verbose
        self.fine_timing = bool(fine_timing)
        self.timing: dict = {}      # 细分耗时（--fine-timing 才记）
        self.log("加载检测模型 YuNet ...")
        self.detector = cv2.FaceDetectorYN.create(str(MODEL_YUNET), "", (320, 320), 0.6, 0.3, 5000)
        self.provider = provider
        self.source_path = Path(source_path)
        self.swap_model = swap_model
        self.hyperswap_region_mask = bool(hyperswap_region_mask)
        self.enhancer = None
        self.enhance_blend = float(enhance_blend)
        self.mask_blur = float(mask_blur)
        self.tone_match = bool(tone_match)
        self.source_tone_norm = bool(source_tone_norm)
        self.source_tone_flatten = bool(source_tone_flatten)
        self.preserve_eyes = bool(preserve_eyes)
        self.source_crop112_norm = None
        self._init_session()
        if enhance:
            self.enhancer = FaceEnhancer(
                weight=enhance_weight, verbose=verbose, provider=provider, use_trt=enhance_trt
            )
        # 人脸解析（region mask）：只在模型存在时启用，缺模型就退回 box mask
        self.parser = None
        self.use_region_mask = False
        self._region_cache: dict = {}
        self._region_cache_hits = 0
        self._region_cache_miss = 0
        self.parser_cache = parser_cache
        if region_mask and MODEL_FACE_PARSER.exists():
            try:
                self.parser = FaceParser(provider=provider, verbose=verbose)
                self.use_region_mask = True
            except Exception as e:
                self.log(f"⚠ 人脸解析加载失败，退回 box mask：{e}")
        elif region_mask:
            self.log("⚠ 找不到人脸解析模型（models/bisenet_resnet_34.onnx），退回 box mask")
        self._init_source()

    def log(self, msg: str):
        if self.verbose:
            print(f"[faceswap] {msg}", flush=True)

    def _init_session(self):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if self.provider == "cuda" and "CUDAExecutionProvider" in avail:
            providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self.swap_model == "hyperswap":
            if not MODEL_HYPERSWAP.exists():
                raise FileNotFoundError(f"找不到 hyperswap 模型: {MODEL_HYPERSWAP}")
            self.session = ort.InferenceSession(str(MODEL_HYPERSWAP), sess_options=so, providers=providers)
            used = self.session.get_providers()
            self.log(f"换脸 provider = {used}（模型 = hyperswap_1a_256，整脸重绘）")
            if self.provider == "cuda" and "CUDAExecutionProvider" not in used:
                self.log("⚠ CUDA EP 未生效，已回退 CPU（帧率会明显下降）")
            self.projection = None
            self.hyperswap_inputs = {i.name for i in self.session.get_inputs()}
            self.hyperswap_has_mask = any(
                "mask" in o.name.lower() for o in self.session.get_outputs()
            )
        else:
            self.session = ort.InferenceSession(str(MODEL_INSWAPPER), sess_options=so, providers=providers)
            used = self.session.get_providers()
            self.log(f"换脸 provider = {used}")
            if self.provider == "cuda" and "CUDAExecutionProvider" not in used:
                self.log("⚠ CUDA EP 未生效，已回退 CPU（帧率会明显下降）")
            # inswapper 权重里最后一个 initializer 就是身份向量投影矩阵（buff2fs）
            self.projection = self._load_projection(MODEL_INSWAPPER)
            self.log(f"身份投影矩阵 buff2fs: {self.projection.shape}")

        self.embed_session = ort.InferenceSession(str(MODEL_ARCFACE), sess_options=so, providers=providers)
        self.embed_in = self.embed_session.get_inputs()[0].name

    @staticmethod
    def _load_projection(model_path: Path) -> np.ndarray:
        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(model_path), load_external_data=False)
        arr = numpy_helper.to_array(model.graph.initializer[-1])
        return arr.astype(np.float32)

    # ------------------------------------------------------------ 身份向量
    def embed(self, crop_112_bgr: np.ndarray) -> np.ndarray:
        out = self.embed_session.run(None, {self.embed_in: to_arcface_input(crop_112_bgr)})[0]
        return out.reshape(1, -1).astype(np.float32)

    def project_embedding(self, emb: np.ndarray) -> np.ndarray:
        """(embedding @ buff2fs) / ||embedding||  —— FaceFusion 的做法。"""
        norm = float(np.linalg.norm(emb))
        proj = np.dot(emb.reshape(1, -1), self.projection)
        if norm > 0:
            proj = proj / norm
        return proj.astype(np.float32)

    def _detect_first(self, img, template, size):
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None or len(faces) == 0:
            return None, None
        best = max(faces, key=lambda f: f[2] * f[3])
        return align_face(img, yunet_landmarks(best), template, size)

    def _init_source(self):
        src = cv2.imread(str(self.source_path))
        if src is None:
            raise FileNotFoundError(f"读不出源脸图片: {self.source_path}")
        crop112, _ = self._detect_first(src, TEMPLATE_ARC_112_V2, 112)
        if crop112 is None:
            raise RuntimeError(
                f"源脸图片里检出人脸失败（YuNet），请换一张正脸、光线均匀的照片: {self.source_path}"
            )
        self.source_crop112 = crop112
        # 源脸先做色调归一化再抽身份向量：
        # 身份向量里混着光照/磨皮/妆容，直接抽会把"高调美颜白块"一起搬过去。
        embed_crop = crop112
        if self.source_tone_norm:
            embed_crop = normalize_source_tone(
                crop112, TEMPLATE_ARC_112_V2, flatten=self.source_tone_flatten
            )
            self.source_crop112_norm = embed_crop
        self.source_emb = self.embed(embed_crop)
        if self.swap_model == "hyperswap":
            # hyperswap 用 **L2 归一化后**的 ArcFace 嵌入（不乘 buff2fs 投影 —— 那是 inswapper 专属）
            e = self.source_emb.reshape(1, -1).astype(np.float32)
            self.source_input = (e / (np.linalg.norm(e) + 1e-8)).astype(np.float32)
            self.log(
                f"源脸就绪: {self.source_path.name}"
                f"（身份向量 {self.source_emb.shape}，归一化后范数 {np.linalg.norm(self.source_input):.3f}，"
                f"色调归一化={'开' if self.source_tone_norm else '关'}，模型=hyperswap）"
            )
            return
        self.source_input = self.project_embedding(self.source_emb)
        self.log(
            f"源脸就绪: {self.source_path.name}"
            f"（身份向量 {self.source_emb.shape}，投影后范数 {np.linalg.norm(self.source_input):.3f}，"
            f"色调归一化={'开' if self.source_tone_norm else '关'}）"
        )

    # ------------------------------------------------------------ 主流程
    def _add_t(self, key: str, ms: float) -> None:
        if not self.fine_timing:
            return
        self.timing[key] = self.timing.get(key, 0.0) + ms

    def swap_frame(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        _t = time.perf_counter()
        # 检测在缩略图上做（YuNet 全分辨率很贵），关键点再按比例放大回原图
        scale = 1.0
        small = frame
        long_side = max(h, w)
        if long_side > DETECT_MAX_SIDE:
            scale = DETECT_MAX_SIDE / long_side
            small = cv2.resize(
                frame,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        sh, sw = small.shape[:2]
        self.detector.setInputSize((sw, sh))
        _, faces = self.detector.detect(small)
        self._add_t("detect_ms", (time.perf_counter() - _t) * 1000)
        if faces is None or len(faces) == 0:
            return frame, 0

        out = frame.copy()
        count = 0
        for fidx, f in enumerate(faces):
            if f[2] < 32 or f[3] < 32:
                continue
            lm = yunet_landmarks(f) / scale

            # ── 第 1 步：换脸
            tone_delta = None
            if self.swap_model == "hyperswap":
                out, tone_delta = self._swap_hyperswap(out, frame, lm)
                if out is None:
                    continue
            else:
                # M 是「图像→模板」，贴回要传它的逆（warpAffine 内部取逆）
                crop128, M = align_face(frame, lm, TEMPLATE_ARC_128, FACE_SIZE)
                if crop128 is None:
                    continue
                _t1 = time.perf_counter()
                raw = self.session.run(
                    None, {"target": to_inswapper_input(crop128), "source": self.source_input}
                )[0]
                swapped = from_inswapper_output(raw)
                self._add_t("swap_model_ms", (time.perf_counter() - _t1) * 1000)

                # 眼睛保护：inswapper 在眼部区域容易生成暗色条纹（目标低头/半闭眼时尤其明显）。
                # 把目标原本的眼睛贴回去 → 伪影直接消失（眼睛本来就是正常的）。
                if self.preserve_eyes:
                    emask = eye_region_mask(FACE_SIZE, TEMPLATE_ARC_128)
                    swapped = (swapped.astype(np.float32) * (1.0 - emask)
                               + crop128.astype(np.float32) * emask).astype(np.uint8)

                # 肤色对齐：inswapper 输出的脸带着**源脸的光照**（影棚光偏白偏粉），
                # 直接贴上去会出现"脸和脖子不是一个颜色"的贴片感。
                # delta 从 128 这一对算一次就够 —— 512 裁剪是同一个人的同一套肤色，
                # 套用同一个位移量即可（省一次 512 warp + 一次 512 LAB 转换）。
                if self.tone_match:
                    _t2 = time.perf_counter()
                    tone_delta = compute_tone_delta(swapped, crop128, TEMPLATE_ARC_128)
                    swapped = apply_tone_delta(swapped, tone_delta)
                    self._add_t("tone_ms", (time.perf_counter() - _t2) * 1000)

                # inswapper 的输出**保留了目标的发型与背景**，只换了五官。
                # 遮罩必须盖住整个 128 裁剪框（不能只画脸部椭圆），
                # 否则目标的额头/脸颊/下巴留在外面 → 看着像"小脸嵌在大头上"。
                # 用裁剪空间的方块遮罩（FaceFusion create_box_mask 的做法）。
                mask128 = create_box_mask(FACE_SIZE, self.mask_blur)
                out = paste_back(out, swapped, mask128, M)

            # ── 第 2 步：GFPGAN 增强
            # 正解：从**已经换过脸的整帧**按 ffhq_512 取景裁 512，再增强。
            # （不能把 128 结果放大到 512 —— 取景更小，会出黑边。）
            if self.enhancer is not None:
                crop512, M512 = align_face(out, lm, TEMPLATE_FFHQ_512, ENHANCE_SIZE)
                if crop512 is not None:
                    _t3 = time.perf_counter()
                    enhanced = self.enhancer.enhance(crop512)
                    self._add_t("enhance_ms", (time.perf_counter() - _t3) * 1000)
                    _t4 = time.perf_counter()
                    # 增强结果同样带源脸的光照 → 套用同一个肤色位移量。
                    # （参考色来自 128 那对：换脸前的目标脸 + 换脸结果，同一套肤色）
                    enhanced = apply_tone_delta(enhanced, tone_delta)
                    self._add_t("enhance_tone_ms", (time.perf_counter() - _t4) * 1000)
                    mask512 = create_box_mask(ENHANCE_SIZE, self.mask_blur)
                    if self.use_region_mask and self.parser is not None:
                        _t5 = time.perf_counter()
                        # 只替换「皮肤+五官」像素：白衬衫领子、头发、脖子保留原图。
                        # （GFPGAN 会把框里的衣服抹掉，这是「脸和衣服前后关系乱」的根因）
                        rmask = self._region_mask_cached(fidx, lm, crop512)
                        self._add_t("parse_ms", (time.perf_counter() - _t5) * 1000)
                        if rmask is not None and float(rmask.mean()) > 0.05:
                            mask512 = mask512 * rmask
                        else:
                            self.log("⚠ region mask 几乎为空（解析失败），这一帧退回 box mask")
                    _t6 = time.perf_counter()
                    pasted = paste_back(out, enhanced, mask512, M512)
                    # 按 FaceFusion face_enhancer_blend 的做法与原帧混合，
                    # 避免增强结果 100% 覆盖导致"换了一张脸"的割裂感
                    out = cv2.addWeighted(
                        out, 1.0 - self.enhance_blend, pasted, self.enhance_blend, 0
                    )
                    self._add_t("enhance_paste_ms", (time.perf_counter() - _t6) * 1000)
            count += 1
        return out, count

    # 解析缓存的「姿态签名」容差（无量纲，单位 = 关键点到质心的平均距离）
    POSE_TOL = 0.15
    # 脸在画面里的尺寸变化超过这个倍数就重新解析
    # （人走近/走远会改变 512 裁剪里衣服/头发的比例，mask 就不再适用）
    SIZE_RATIO_TOL = 1.35

    @staticmethod
    def _pose_signature(lm):
        """把 5 个关键点换算成「无量纲的形状描述子」。

        为什么不用原图坐标（2026-12-13 改）：
          原来缓存键用的是**脸在原图里的中心位置和大小**，人一走动位置就变 →
          缓存全部失效 → 每帧重算人脸解析（28ms，实测）。
          实测：摄像头实拍走动时解析从 8ms 涨到 28ms，整帧 +20ms。

        改成「关键点相对质心的偏移 ÷ 平均距离」之后：
          - 与人在画面里的**位置无关**（平移不变）→ 走动也能复用
          - 与**远近无关**（尺度不变）→ 走近了不用重算
          - 只在**头转了**（姿态真变了）时才会变 → 那时才真该重算
          （绝对位置/尺寸的变化由 SIZE_RATIO_TOL 单独把关）
        """
        pts = np.asarray(lm, dtype=np.float32).reshape(-1, 2)
        c = pts.mean(axis=0)
        d = float(np.linalg.norm(pts - c, axis=1).mean()) or 1.0
        sig = [((float(p[0]) - c[0]) / d, (float(p[1]) - c[1]) / d) for p in pts]
        return sig, d * 2.0

    def _region_mask_cached(self, face_idx: int, lm, crop512: np.ndarray):
        """人脸解析结果带缓存（缓存键 = 姿态签名，见 _pose_signature）。

        为什么：bisenet_resnet_34 解析一帧要 **~28 ms**（实测 512×512，CUDA），
        占整帧近三分之一；而 512 裁剪框是**按模板对齐**的，
        同一个人的同一个姿态 → 裁出来的内容几乎一样 → mask 可以直接复用。

        失效条件（任一满足就重算）：
          - 头转了（姿态签名变化超过 POSE_TOL）
          - 脸在画面里的尺寸变化超过 SIZE_RATIO_TOL 倍（走近/走远）
          - 缓存为空 / 解析失败
        """
        if not self.parser_cache:
            return self.parser.region_mask(crop512)
        sig, size = self._pose_signature(lm)
        hit = self._region_cache.get(face_idx)
        if hit is not None:
            same_shape = all(
                abs(a[0] - b[0]) <= self.POSE_TOL and abs(a[1] - b[1]) <= self.POSE_TOL
                for a, b in zip(sig, hit["sig"])
            )
            prev_size = hit.get("size") or 1.0
            same_size = (1.0 / self.SIZE_RATIO_TOL) <= (size / prev_size) <= self.SIZE_RATIO_TOL
            if same_shape and same_size:
                self._region_cache_hits += 1
                return hit["mask"]
        mask = self.parser.region_mask(crop512)
        if mask is not None and float(mask.mean()) > 0.05:
            self._region_cache[face_idx] = {"sig": sig, "size": size, "mask": mask}
            self._region_cache_miss += 1
        return mask

    def _swap_hyperswap(self, out, frame, lm):
        """hyperswap（整脸重绘）换脸。

        与 inswapper 的差别（实测 2026-12-13）：
          - inswapper 只换身份特征，**骨架（脸型）还是目标本人的** → 「五官女性 + 骨架男性」
          - hyperswap 重绘整张脸 → **脸型（下颌、颧骨）也跟着换**
        代价：身份相似度略低（实测 0.64 vs 0.86），但换脸型这件事 inswapper 做不到。

        契约（照 FaceFusion core.py）：arcface_128 取景、256×256、
        归一化 (x-0.5)/0.5，源嵌入是 **L2 归一化后的** ArcFace 512 维（不乘 buff2fs）。
        模型还输出一个 mask，用它贴回，边缘才不会露出方块。

        返回 (新整帧, tone_delta)；失败返回 (None, None)。
        """
        crop256, M = align_face(frame, lm, TEMPLATE_ARC_128, HYPERSWAP_SIZE)
        if crop256 is None:
            return None, None
        x = crop256[:, :, ::-1].astype(np.float32) / 255.0
        x = (x - HYPERSWAP_MEAN) / HYPERSWAP_STD
        x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])

        feed = {}
        for name in self.hyperswap_inputs:
            low = name.lower()
            if "source" in low:
                feed[name] = self.source_input
            else:
                feed[name] = x
        outs = self.session.run(None, feed)
        raw = outs[0]
        y = raw[0].transpose(1, 2, 0) * HYPERSWAP_STD + HYPERSWAP_MEAN
        y = np.clip(y, 0, 1)[:, :, ::-1] * 255.0
        swapped = y.astype(np.uint8)

        # 肤色对齐：用同样 256 取景的「换脸前目标脸」当参考，算一次位移量
        tone_delta = None
        if self.tone_match:
            tone_delta = compute_tone_delta(swapped, crop256, TEMPLATE_ARC_128)
            swapped = apply_tone_delta(swapped, tone_delta)

        # 用模型自带的 mask 贴回（没有就退回方块遮罩）
        mask = create_box_mask(HYPERSWAP_SIZE, self.mask_blur)
        if self.hyperswap_has_mask:
            for oi, o in enumerate(self.session.get_outputs()):
                if "mask" in o.name.lower():
                    m = np.clip(outs[oi][0][0], 0, 1).astype(np.float32)
                    if m.max() > 0:
                        m = cv2.resize(m, (HYPERSWAP_SIZE, HYPERSWAP_SIZE), interpolation=cv2.INTER_LINEAR)
                        m = cv2.GaussianBlur(m, (0, 0), 3)
                        mask = mask * np.clip(m, 0, 1)
                    break
        # 可选：再叠一层「皮肤+五官」region mask → 头发/背景保持原图，
        # 裁剪框上沿的黑边和矩形接缝会一起消失（代价：hyperswap 重绘的头发也用不上了）。
        if self.hyperswap_region_mask and self.use_region_mask and self.parser is not None:
            rmask = self.parser.region_mask(crop256)
            if rmask is not None and float(rmask.mean()) > 0.05:
                mask = mask * rmask
        return paste_back(out, swapped, mask, M), tone_delta

    def identity_check(self, target_image: np.ndarray):
        """产物级判据：换脸后目标脸的 ArcFace 相似度是否真的落到源身份上。

        返回 None 表示"产物里检不出人脸"（例如目标图里本来就没人脸），
        调用方要自己处理，不要当成 0。
        """
        crop112, _ = self._detect_first(target_image, TEMPLATE_ARC_112_V2, 112)
        out, n = self.swap_frame(target_image)
        crop112_out, _ = self._detect_first(out, TEMPLATE_ARC_112_V2, 112)
        if crop112_out is None:
            return None
        e_out = self.embed(crop112_out).reshape(-1)
        e_out /= np.linalg.norm(e_out)
        e_src = self.source_emb.reshape(-1)
        e_src /= np.linalg.norm(e_src)
        if crop112 is not None:
            e_tgt = self.embed(crop112).reshape(-1)
            e_tgt /= np.linalg.norm(e_tgt)
        else:
            e_tgt = None
        return {
            "faces": n,
            "cos_source": round(float(np.dot(e_out, e_src)), 4),
            "cos_target_orig": round(float(np.dot(e_out, e_tgt)), 4) if e_tgt is not None else None,
        }

    def paste_footprint(self, frame: np.ndarray, landmarks: np.ndarray):
        """算出**实际贴回范围**在整帧里的位置（ffhq_512 取景的外接矩形）。

        接缝指标必须量这里 —— 量 YuNet 的检测框量不到贴回边缘。
        """
        h, w = frame.shape[:2]
        crop, M = align_face(frame, landmarks, TEMPLATE_FFHQ_512, ENHANCE_SIZE)
        if crop is None:
            return None
        inv = cv2.invertAffineTransform(M)
        corners = np.array(
            [[0, 0], [ENHANCE_SIZE, 0], [ENHANCE_SIZE, ENHANCE_SIZE], [0, ENHANCE_SIZE]],
            np.float32,
        )
        pts = cv2.transform(corners.reshape(-1, 1, 2), inv).reshape(-1, 2)
        x1, y1 = np.clip(np.floor(pts.min(axis=0)).astype(int), [0, 0], [w, h])
        x2, y2 = np.clip(np.ceil(pts.max(axis=0)).astype(int), [0, 0], [w, h])
        return (int(x1), int(y1), int(x2), int(y2))


# ---------------------------------------------------------------- 输入源
class InputSource:
    """统一输入：camera:<idx> / video:<path> / image:<path>

    摄像头后端说明（实测 "Web Camera" vid_1bca&pid_0752）：
      · 该 UVC 摄像头最大 2560×1440；MJPEG 可到 30fps，YUYV 只有 2fps
      · OpenCV 的 DShow 后端会忽略 FOURCC 请求 → 高分辨率时退回 YUY2
        （1280×720→9.6fps，1920×1080→4.8fps，2560×1440→0.9fps）
      · Media Foundation(MSMF) 后端能稳定协商到 MJPEG：2560×1440 仍有 ~24fps
      → 摄像头默认走 msmf。
    """

    def __init__(self, spec: str, width: int, height: int, backend: str = "auto"):
        self.spec = spec
        self.width = width
        self.height = height
        self.backend = backend
        kind, _, val = spec.partition(":")
        self.kind = kind
        self.val = val
        self.cap = None
        self.still = None
        self.replay = False
        self.done = False
        self.empty_reads = 0
        self.max_empty_reads = 30
        # 摄像头打开失败时最多等多久（秒）。2026-12-16 起默认 300 秒
        # （QQ 视频通话可能长时间占着摄像头，短等会让管线直接死掉）。
        self.camera_wait_sec = 300.0

    def _open_camera(self, idx: int):
        """打开摄像头；失败就**一直重试**（最多 --camera-wait 秒）。

        实测踩到：「刚把管线停掉→立刻重启」时，MSMF 后端还没把摄像头释放完，
        第一次会打不开（换 DSHOW/ANY 也失败）。重试两轮就稳了。

        2026-12-16 改：原来只重试 3 轮（~6 秒）就抛错退出。
        但 QQ 视频通话可能长时间占着摄像头 → 管线一启动就死，
        看门狗重拉 5 次后放弃 → 「换脸开关一会儿就没了」。
        所以改成**长时间等**（默认 300 秒），期间每 10 秒报一次。
        """
        last = None
        deadline = time.time() + float(self.camera_wait_sec)
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._open_camera_once(idx)
            except RuntimeError as e:
                last = e
                if time.time() >= deadline:
                    raise last
                if attempt % 5 == 1:
                    print(f"[faceswap] 打不开摄像头 {idx}（{e}），"
                          f"再等（可能正被 QQ/微信/浏览器占用），"
                          f"最多等到 {int(self.camera_wait_sec)} 秒", flush=True)
                time.sleep(2.0)

    def _open_camera_once(self, idx: int):
        order = []
        if self.backend in ("auto", "msmf"):
            order.append(cv2.CAP_MSMF)
        if self.backend in ("auto", "dshow"):
            order.append(cv2.CAP_DSHOW)
        order.append(cv2.CAP_ANY)
        for api in order:
            cap = cv2.VideoCapture(idx, api)
            if not cap.isOpened():
                cap.release()
                continue
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            got = (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            time.sleep(0.6)
            ok, frame = cap.read()
            if ok and frame is not None:
                self.cap = cap
                self.log_backend(api, got, frame.shape)
                return
            cap.release()
        raise RuntimeError(f"打不开摄像头 {idx}（backend={self.backend}）")

    def log_backend(self, api, got, shape):
        names = {cv2.CAP_MSMF: "MSMF", cv2.CAP_DSHOW: "DSHOW", cv2.CAP_ANY: "ANY"}
        print(
            f"[faceswap] 摄像头后端={names.get(api, api)} 采集分辨率={got} "
            f"实际帧={shape[1]}x{shape[0]}",
            flush=True,
        )

    def open(self):
        if self.kind == "camera":
            self._open_camera(int(self.val or 0))
        elif self.kind == "video":
            self.cap = cv2.VideoCapture(self.val)
            if not self.cap.isOpened():
                raise RuntimeError(f"打不开视频: {self.val}")
        elif self.kind == "image":
            img = cv2.imread(self.val)
            if img is None:
                raise RuntimeError(f"读不出图片: {self.val}")
            self.still = img
            self.replay = True
        else:
            raise ValueError(f"不支持的输入类型: {self.kind}")

    def read(self):
        if self.replay:
            if self.done:
                return None
            self.done = True
            return self.still
        # DShow 切换分辨率时前几帧常为空，连续失败若干次才判定为"没画面了"
        for _ in range(self.max_empty_reads):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.empty_reads = 0
                return frame
            self.empty_reads += 1
            if self.empty_reads >= self.max_empty_reads:
                return None
            time.sleep(0.01)
        return None

    def close(self):
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------- 主流程
def fit_display(frame: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """等比缩放并补边，把整幅画面放到 max_w×max_h 的画布中央（不裁切、不变形）。

    尺寸刚好一致时直接返回原帧：省掉一次 resize + 一次整帧拷贝
    （1280×720 每帧两次拷贝约 3~4 ms，在实时链路里是实打实的钱）。
    """
    h, w = frame.shape[:2]
    if w == max_w and h == max_h:
        return frame
    scale = min(max_w / w, max_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((max_h, max_w, 3), np.uint8)
    x0, y0 = (max_w - nw) // 2, (max_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def apply_flip(frame: np.ndarray, mode: str) -> np.ndarray:
    """按档位决定要不要把整幅画面左右镜像。

    档位（--flip-toggle 文件内容）：
      none    = 不翻（返回原帧，一个字节都不动）
      preview = 只翻「页面里的预览」→ 管线这一层**什么都不做**（页面用 CSS 翻）
      output  = 整路画面镜像（推给 OBS/微信 的也是镜像的）

    抽成独立函数是为了能单测：镜像对不对，用一张左右不对称的合成图就能验，
    不用去对着真人摄像头猜。
    """
    if mode == "output":
        return cv2.flip(frame, 1)
    return frame


class VideoDelayBuffer:
    """画面延迟缓冲（唇音对齐用）。

    为什么需要：变声链路（麦克风 → Seed-VC → Voicemeeter B1）实测慢 **240ms**。
    画面直接出去的话，画面里的嘴比声音快 240ms → 一眼就看出「口型对不上」。
    把画面压住同样的毫秒数再送出去，嘴和声就对齐了。

    用法：每帧 `buf.push(frame)` → 返回「够老」的那一帧
    （第一帧要等够延迟才有画面）。
    delay_ms = 0 时原样返回，不缓冲 → 和以前完全一样。

    抽成独立类是为了能单测：用带时间戳的假帧就能量出「发出去的帧到底老了多少」，
    不用对着真人摄像头猜。
    """

    def __init__(self, delay_ms: int = 0):
        self.delay_ms = max(0, int(delay_ms))
        self.q: deque = deque()

    def set_delay(self, ms: int) -> None:
        ms = max(0, min(int(ms), 3000))
        if ms != self.delay_ms:
            self.delay_ms = ms
            self.q.clear()

    def push(self, frame, now: float | None = None):
        """把新帧塞进去，返回当前应该发出去的那一帧。"""
        if self.delay_ms <= 0:
            if self.q:
                self.q.clear()
            return frame
        now = time.perf_counter() if now is None else now
        self.q.append((now, frame))
        cutoff = now - self.delay_ms / 1000.0
        while len(self.q) > 1 and self.q[0][0] <= cutoff:
            self.q.popleft()
        return self.q[0][1]

    def depth(self) -> int:
        return len(self.q)


def screen_size(default=(1600, 900)):
    """取主显示器尺寸（失败则用默认）。"""
    try:
        import ctypes

        return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    except Exception:
        return default


def parse_args():
    ap = argparse.ArgumentParser(description="实时换脸管线（M1：只做脸）")
    ap.add_argument("--source", required=True, help="源脸图片路径")
    ap.add_argument("--input", default="camera:0", help="camera:<idx> | video:<path> | image:<path>")
    ap.add_argument("--mode", default="record", choices=["preview", "record", "both"])
    ap.add_argument("--width", type=int, default=1280, help="采集宽度（摄像头原生最大 2560）")
    ap.add_argument("--height", type=int, default=720, help="采集高度（摄像头原生最大 1440）")
    ap.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "msmf", "dshow"],
        help="摄像头后端：msmf 能拿到 MJPEG 高分辨率（dshow 在高分辨率会退回 YUY2）",
    )
    ap.add_argument(
        "--camera-wait",
        type=float,
        default=300.0,
        help="摄像头打不开时最多等多久（秒）。QQ 视频通话会占着摄像头，"
             "短等会让管线直接死掉（2026-12-16 加）",
    )
    ap.add_argument(
        "--display",
        default="auto",
        help="预览窗口尺寸：auto=主屏大小，或 1600x900 这种",
    )
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--metrics", default="")
    ap.add_argument(
        "--live-stats",
        default="",
        help="运行中每隔约 0.5 秒写一次状态 JSON（给 WebUI 读：fps/帧数/人脸命中率）",
    )
    ap.add_argument("--provider", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument(
        "--enhance",
        action="store_true",
        help="启用 GFPGAN 人脸增强（画质更好，帧率下降）",
    )
    ap.add_argument("--enhance-weight", type=float, default=1.0, help="GFPGAN 混合权重")
    ap.add_argument(
        "--enhance-blend",
        type=float,
        default=0.7,
        help="增强结果与原帧的混合比例（0=不增强，1=完全用增强结果）",
    )
    ap.add_argument(
        "--mask-blur",
        type=float,
        default=0.3,
        help="贴回遮罩边缘羽化量（对齐 FaceFusion face_mask_blur）",
    )
    ap.add_argument(
        "--no-tone-match",
        action="store_true",
        help="关掉肤色对齐（默认开：把换脸结果的肤色对齐到目标原本的肤色）",
    )
    ap.add_argument(
        "--no-source-tone-norm",
        action="store_true",
        help="关掉源脸色调归一化（默认开：压掉源脸的高调美颜白块再抽身份向量）",
    )
    ap.add_argument(
        "--enhance-trt",
        action="store_true",
        help="增强用 TensorRT EP 跑（需装 TensorRT 运行库；引擎缓存在 logs/trt_cache）",
    )
    ap.add_argument(
        "--preserve-eyes",
        action="store_true",
        help="眼睛保护：把目标原本的眼睛贴回去。**默认关** —— 源脸带浓眼妆时可用"
        "（消掉眼周暗色拖影），但会牺牲女性感",
    )
    ap.add_argument(
        "--hyperswap-region-mask",
        action="store_true",
        help="hyperswap 的贴回也套 region mask（皮肤+五官）：头发/背景保持原图，"
        "裁剪框上沿的黑边会消失，代价是重绘的头发用不上",
    )
    ap.add_argument(
        "--swap-model",
        default="inswapper",
        choices=["inswapper", "hyperswap"],
        help="换脸模型：inswapper=只换五官（快、身份更像）；"
        "hyperswap=整脸重绘（**脸型也换**，实测 10 ms/帧，但身份相似度略低）",
    )
    ap.add_argument(
        "--no-parser-cache",
        action="store_true",
        help="关掉人脸解析缓存（默认开：脸没动就复用，省掉每帧 ~27 ms 的解析开销）",
    )
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument(
        "--fine-timing",
        action="store_true",
        help="记录每帧的细分耗时（检测/换脸/增强/解析/贴回），写进 metrics 与 live_stats；"
        "只做性能分析用，对画面没有任何影响",
    )
    ap.add_argument(
        "--swap-toggle",
        default="",
        help="运行时开关文件：文件**存在**=换脸开启，文件**不存在**=直通原画面（管线继续跑，"
        "只跳过换脸/检测/增强）。用于 WebUI 上不重启管线就切「原始画面 / 换脸画面」",
    )
    ap.add_argument(
        "--flip-toggle",
        default="",
        help="运行时左右翻转开关文件：文件内容 = none（不翻）/ preview（只翻页面预览，"
        "管线不动作）/ output（整路画面左右镜像，推给 OBS/微信 的也是镜像的）。"
        "每帧查一次，不用重启管线",
    )
    ap.add_argument(
        "--video-delay-toggle",
        default="",
        help="运行时唇音对齐开关文件：文件内容 = 画面延迟毫秒（0 = 不延迟）。"
        "变声链路实测慢 240ms，把画面压住同样的毫秒数，嘴和声就对上了。"
        "每帧查一次，不用重启管线",
    )
    ap.add_argument(
        "--no-region-mask",
        action="store_true",
        help="关掉 region mask（默认开）：贴回时只替换「皮肤+五官」像素，"
        "衣服/头发/脖子保留原图。需要 models/bisenet_resnet_34.onnx",
    )
    ap.add_argument(
        "--mjpeg-port",
        type=int,
        default=0,
        help="MJPEG HTTP 出口端口（0=不开）。开后在 http://127.0.0.1:<port>/stream 提供实时流，"
        "OBS 用「浏览器源」引用；/snapshot.jpg 取单帧",
    )
    ap.add_argument(
        "--mjpeg-quality",
        type=int,
        default=85,
        help="MJPEG 出口 JPEG 质量（默认 85）",
    )
    ap.add_argument(
        "--side-by-side",
        action="store_true",
        help="并排显示/录制(原|换脸)；默认预览只显示完整换脸画面",
    )
    return ap.parse_args()


def resolve_out(p: str, default_name: str) -> Path:
    if not p:
        return ROOT / "outputs" / default_name
    q = Path(p)
    return q if q.is_absolute() else (ROOT / q)


def main() -> int:
    args = parse_args()
    src = Path(args.source)
    if not src.is_absolute() and not src.exists():
        src = ROOT / src
    if not src.exists():
        print(f"[faceswap] 源脸图片不存在: {src}", file=sys.stderr)
        return 2
    for p in (MODEL_YUNET, MODEL_ARCFACE, MODEL_INSWAPPER):
        if not p.exists():
            print(f"[faceswap] 缺少模型: {p}", file=sys.stderr)
            return 2

    # 运行时换脸开关（--swap-toggle）：文件存在=换脸，文件不存在=直通原画面
    swap_toggle: Path | None = None
    if args.swap_toggle:
        swap_toggle = Path(args.swap_toggle)
        if not swap_toggle.is_absolute():
            swap_toggle = ROOT / swap_toggle
        swap_toggle.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[faceswap] 换脸运行时开关: {swap_toggle}"
            f"（存在=换脸 / 不存在=直通原画面）",
            flush=True,
        )

    # 左右翻转的运行时开关（--flip-toggle）：文件内容 = none / preview / output
    flip_toggle: Path | None = None
    flip_mode = "none"
    flip_mtime = 0.0
    if args.flip_toggle:
        flip_toggle = Path(args.flip_toggle)
        if not flip_toggle.is_absolute():
            flip_toggle = ROOT / flip_toggle
        flip_toggle.parent.mkdir(parents=True, exist_ok=True)
        if not flip_toggle.exists():
            flip_toggle.write_text("none", encoding="utf-8")
        print(
            f"[faceswap] 左右翻转开关: {flip_toggle}"
            f"（内容 = none / preview / output，每帧查一次，不用重启）",
            flush=True,
        )

    # 唇音对齐的运行时开关（--video-delay-toggle）：文件内容 = 延迟毫秒（0 = 不延迟）
    # 为什么需要：变声链路（麦克风 → Seed-VC → Voicemeeter B1）实测慢 **240ms**，
    # 不补偿的话画面里的嘴比声音快 240ms，一眼就看出「口型对不上」→ 假。
    # 补偿方式：把画面压住 N 毫秒再送出去（跟音频对齐）。
    # 运行时开关 → 每帧 stat 一次，改档位不用重启管线。
    video_delay_toggle: Path | None = None
    video_delay_ms = 0
    video_delay_mtime = 0.0
    delay_buf = VideoDelayBuffer(0)
    if args.video_delay_toggle:
        video_delay_toggle = Path(args.video_delay_toggle)
        if not video_delay_toggle.is_absolute():
            video_delay_toggle = ROOT / video_delay_toggle
        video_delay_toggle.parent.mkdir(parents=True, exist_ok=True)
        if not video_delay_toggle.exists():
            video_delay_toggle.write_text("0", encoding="utf-8")
        print(
            f"[faceswap] 唇音对齐开关: {video_delay_toggle}"
            f"（内容 = 延迟毫秒，0 = 不延迟；每帧查一次，不用重启）",
            flush=True,
        )

    try:
        swapper = FaceSwapper(
            src,
            provider=args.provider,
            enhance=args.enhance,
            enhance_weight=args.enhance_weight,
            enhance_blend=args.enhance_blend,
            mask_blur=args.mask_blur,
            tone_match=not args.no_tone_match,
            source_tone_norm=not args.no_source_tone_norm,
            enhance_trt=args.enhance_trt,
            preserve_eyes=args.preserve_eyes,
            region_mask=not args.no_region_mask,
            parser_cache=not args.no_parser_cache,
            swap_model=args.swap_model,
            hyperswap_region_mask=args.hyperswap_region_mask,
            fine_timing=args.fine_timing,
        )
    except Exception as e:
        print(f"[faceswap] 初始化失败: {e}", file=sys.stderr)
        return 3

    # video:/image: 的路径相对项目根解析，避免受当前工作目录影响
    input_spec = args.input
    if ":" in input_spec:
        kind, _, val = input_spec.partition(":")
        if kind in ("video", "image") and val and not Path(val).is_absolute():
            candidate = ROOT / val
            if candidate.exists():
                input_spec = f"{kind}:{candidate}"

    src_in = InputSource(input_spec, args.width, args.height, backend=args.backend)
    src_in.camera_wait_sec = float(args.camera_wait)
    try:
        src_in.open()
    except Exception as e:
        print(f"[faceswap] 输入源失败: {e}", file=sys.stderr)
        return 2

    out_path = resolve_out(args.out, f"faceswap_{args.input.replace(':', '_')}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = resolve_out(args.metrics, out_path.with_suffix("").name + "_metrics.json")

    writer = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    n_frames = 0
    t_start = time.perf_counter()
    lat_total = []
    t_write_total = []
    t_preview_total = []
    faces_seen = 0
    frame_ts: list[float] = []
    last_live_write = 0.0
    preview = (args.mode in ("preview", "both")) and not args.no_preview
    if args.display == "auto":
        disp_w, disp_h = screen_size()
    else:
        try:
            dw, dh = args.display.lower().split("x")
            disp_w, disp_h = int(dw), int(dh)
        except Exception:
            disp_w, disp_h = screen_size()
    if preview:
        print(f"[faceswap] 预览窗口画布 {disp_w}x{disp_h}（画面等比放大补边，不裁切）", flush=True)
    max_frames = args.max_frames
    # seconds <= 0 → 不限时跑，一直开着直到按 q（适合挂窗口慢慢看）
    deadline = (t_start + args.seconds) if (args.mode in ("record", "both") and args.seconds > 0) else None

    live_stats_path = None
    if args.live_stats:
        live_stats_path = Path(args.live_stats)
        if not live_stats_path.is_absolute():
            live_stats_path = ROOT / live_stats_path
        live_stats_path.parent.mkdir(parents=True, exist_ok=True)

    sink = None
    swap_on = True
    if args.mjpeg_port:
        import socket

        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", int(args.mjpeg_port)))
        except OSError as e:
            print(
                f"[faceswap] 端口 {args.mjpeg_port} 被占用，先关掉占用它的进程（或换端口）：{e}",
                file=sys.stderr,
            )
            probe.close()
            src_in.close()
            return 2
        probe.close()
        sink = MjpegSink(port=int(args.mjpeg_port), quality=int(args.mjpeg_quality))
        sink.start()
        print(f"[faceswap] MJPEG 出口已启动: {sink.url}（OBS 浏览器源用这个地址）", flush=True)
        print(f"[faceswap] 单帧截图: {sink.snapshot_url}", flush=True)

    try:
        # 摄像头被抢时的恢复状态（2026-12-16）
        # -------------------------------------------------------------
        # 症状（paul 实测）：「在 QQ 聊天的时候，不能开启变脸（开启不了，
        # 点了开启有了响应但是一会有没了，还是摄像头原本的样子）」
        # 机制：QQ 视频通话会打开**同一个真实摄像头**（Web Camera）→
        #       本管线的 grabFrame 失败 → read() 返回 None → **旧代码直接 break 退出**
        #       → 管线进程死掉 → 看门狗重拉 → 但摄像头仍被 QQ 占着 →
        #       连续 5 次拉不起来就放弃 → 页面上「换脸」状态消失、画面退回直通原摄像头。
        # 修法：读不到帧**不退出**，改成持续重试并把原因写进状态文件；
        #       摄像头一放开就自动恢复，换脸不用重启。
        cam_retry = 0
        cam_lost_at = None
        while True:
            t0 = time.perf_counter()
            frame = src_in.read()
            if frame is None:
                # 摄像头读不到帧：可能是被 QQ/微信/浏览器抢走了
                cam_retry += 1
                if cam_lost_at is None:
                    cam_lost_at = time.time()
                    print(f"[faceswap] 摄像头读不到帧（第 {cam_retry} 次）—— "
                          f"多半是被别的程序抢走了（QQ 视频通话会用同一个摄像头）。"
                          f"管线不退出，等它放回来就自动恢复。", flush=True)
                # 每 2 秒试一次；每 30 秒往状态文件里报一次
                time.sleep(2.0)
                try:
                    src_in.close()
                except Exception:
                    pass
                try:
                    src_in.open()
                    cam_retry = 0
                    cam_lost_at = None
                    print("[faceswap] 摄像头已恢复，继续换脸。", flush=True)
                    continue
                except Exception as e:
                    if cam_retry % 15 == 0:
                        print(f"[faceswap] 仍在等摄像头（{cam_retry} 次）：{e}", flush=True)
                    continue
            if cam_lost_at is not None:
                cam_retry = 0
                cam_lost_at = None
            # 运行时开关：每帧查一次开关文件（stat 一次，微秒级），不用重启管线就能切画面
            swap_on = True if swap_toggle is None else swap_toggle.exists()
            if swap_on:
                out_frame, n_faces = swapper.swap_frame(frame)
            else:
                # 直通：原始画面直接出去（不检测、不换脸、不增强）→ 预览/虚拟摄像头立刻变原画面
                out_frame, n_faces = frame, 0
            # ── 左右翻转（--flip-toggle）：运行时开关，文件里写档位
            #    none   = 不翻
            #    preview= 只翻页面里的预览（这一层不需要管线做什么，所以这里不翻）
            #    output = 整路画面左右镜像（推给 OBS/微信 的也是镜像的）
            #    只在 mtime 变了的时候才读文件内容（每帧 stat 一次就够）
            if flip_toggle is not None:
                try:
                    st = flip_toggle.stat()
                    if st.st_mtime != flip_mtime:
                        flip_mtime = st.st_mtime
                        flip_mode = (
                            flip_toggle.read_text(encoding="utf-8", errors="ignore").strip()
                            or "none"
                        )
                except OSError:
                    flip_mode = "none"
                if flip_mode == "output":
                    out_frame = apply_flip(out_frame, flip_mode)
            # ── 唇音对齐（--video-delay-toggle）：画面压住 N 毫秒再送出去
            #    每帧 stat 一次开关文件；内容变了才读。
            if video_delay_toggle is not None:
                try:
                    st = video_delay_toggle.stat()
                    if st.st_mtime != video_delay_mtime:
                        video_delay_mtime = st.st_mtime
                        try:
                            video_delay_ms = int(float(
                                (video_delay_toggle.read_text(encoding="utf-8",
                                                               errors="ignore").strip() or "0")))
                        except ValueError:
                            video_delay_ms = 0
                        video_delay_ms = max(0, min(video_delay_ms, 3000))
                        delay_buf.set_delay(video_delay_ms)
                        print(f"[faceswap] 唇音对齐: 画面延迟 {video_delay_ms} ms", flush=True)
                except OSError:
                    video_delay_ms = 0
                    delay_buf.set_delay(0)
            # 延迟缓冲：只有「够老」的帧才放出去（第一帧要等够延迟才有画面）
            out_frame = delay_buf.push(out_frame)
            lat_total.append((time.perf_counter() - t0) * 1000)
            if swap_on:
                faces_seen += n_faces
            n_frames += 1

            if live_stats_path is not None:
                now = time.perf_counter()
                frame_ts.append(now)
                if len(frame_ts) > 40:
                    del frame_ts[0]
                if now - last_live_write >= 0.5:
                    last_live_write = now
                    span = (frame_ts[-1] - frame_ts[0]) if len(frame_ts) > 1 else 0.0
                    live_fps = (len(frame_ts) - 1) / span if span > 0 else 0.0
                    recent = lat_total[-30:]
                    live_stats_path.write_text(
                        json.dumps(
                            {
                                "running": True,
                                "frames": n_frames,
                                "fps": round(live_fps, 2),
                                "avg_frame_ms": round(float(np.mean(recent)), 2) if recent else None,
                                # 直通时没做检测，命中率没意义 → 用 None，别显示 0% 误导
                                "face_hit_rate": (
                                    round(faces_seen / n_frames, 4) if (n_frames and swap_on) else None
                                ),
                                "faces_detected_total": faces_seen,
                                "elapsed_sec": round(now - t_start, 1),
                                "source": str(src),
                                "mjpeg_port": int(args.mjpeg_port) if args.mjpeg_port else 0,
                                "swap_enabled": bool(swap_on),
                                "passthrough": not swap_on,
                                # 摄像头被别的程序抢走时为 True（2026-12-16）
                                # 页面据此提示「等 QQ 放开摄像头」，而不是干瞪眼
                                "camera_lost": cam_lost_at is not None,
                                "camera_lost_sec": (
                                    round(time.time() - cam_lost_at, 1)
                                    if cam_lost_at else 0.0),
                                # 当前生效的翻转档位（页面/测试据此确认管线真的读到了开关）
                                "flip_mode": flip_mode,
                                # 当前生效的画面延迟（唇音对齐用）
                                "video_delay_ms": int(video_delay_ms),
                                "width": int(out_frame.shape[1]),
                                "height": int(out_frame.shape[0]),
                                "timing": (
                                    {
                                        k: round(v / max(n_frames, 1), 2)
                                        for k, v in sorted(swapper.timing.items())
                                    }
                                    if args.fine_timing else None
                                ),
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

            if args.side_by_side:
                w = out_frame.shape[1] // 2
                show = np.hstack([frame[:, :w], out_frame[:, :w]])
            else:
                show = out_frame

            if args.mode in ("record", "both"):
                if writer is None:
                    h, w = show.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (w, h))
                    if not writer.isOpened():
                        print("[faceswap] VideoWriter 打不开输出", file=sys.stderr)
                        return 3
                tw0 = time.perf_counter()
                writer.write(show)
                t_write_total.append((time.perf_counter() - tw0) * 1000)

            if sink is not None:
                sink.push(out_frame)

            if preview:
                # 预览：整幅画面等比放大并补边铺满窗口（不裁切、不变形）
                tp0 = time.perf_counter()
                disp = fit_display(show, disp_w, disp_h)
                cv2.imshow("live-faceswap | q=quit", disp)
                key = cv2.waitKey(1) & 0xFF
                t_preview_total.append((time.perf_counter() - tp0) * 1000)
                if key in (ord("q"), 27):
                    break

            if max_frames and n_frames >= max_frames:
                break
            if deadline and time.perf_counter() >= deadline:
                break
    finally:
        src_in.close()
        if writer is not None:
            writer.release()
        if sink is not None:
            sink.stop()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    fps = n_frames / elapsed if elapsed > 0 else 0.0
    metrics = {
        "input": args.input,
        "source": str(src),
        "provider": swapper.session.get_providers(),
        "frames": n_frames,        "elapsed_sec": round(elapsed, 2),
        "fps": round(fps, 2),
        "avg_frame_ms": round(float(np.mean(lat_total)), 2) if lat_total else None,
        "p95_frame_ms": round(float(np.percentile(lat_total, 95)), 2) if lat_total else None,
        "avg_write_ms": round(float(np.mean(t_write_total)), 2) if t_write_total else None,
        "avg_preview_ms": round(float(np.mean(t_preview_total)), 2) if t_preview_total else None,
        "unaccounted_ms": round(
            (elapsed * 1000 - sum(lat_total) - sum(t_write_total) - sum(t_preview_total))
            / max(n_frames, 1),
            2,
        ),
        # 直通时没做检测 → 命中率没意义，用 None（和实时状态 JSON 保持一致）
        "face_hit_rate": round(faces_seen / n_frames, 4) if (n_frames and swap_on) else None,
        "faces_detected_total": faces_seen,
        "swap_enabled": bool(swap_on),
        "passthrough": not swap_on,
        "region_parser": {
            "enabled": bool(getattr(swapper, "use_region_mask", False)),
            "cache_enabled": bool(getattr(swapper, "parser_cache", False)),
            "cache_hits": getattr(swapper, "_region_cache_hits", 0),
            "cache_miss": getattr(swapper, "_region_cache_miss", 0),
            "parse_ms_avg": round(swapper.parser.ms_avg, 2)
            if getattr(swapper, "parser", None) is not None
            else None,
        },
        "output": str(out_path) if args.mode in ("record", "both") else None,
        "mjpeg": sink.stats() if sink is not None else None,
        "fine_timing": (
            {
                k: round(v / max(n_frames, 1), 2)
                for k, v in sorted(swapper.timing.items())
            }
            if args.fine_timing else None
        ),
        "note": "视觉质量需人工判读（待你看），此文件只记录性能与命中情况",
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if live_stats_path is not None:
        try:
            live_stats_path.write_text(
                json.dumps({**metrics, "running": False}, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            pass
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if n_frames == 0:
        print("[faceswap] 一帧都没处理：输入源可能没内容", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
