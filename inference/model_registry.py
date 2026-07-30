"""
model_registry - 模型注册与下载管理

复刻 PaddleX ``inference/utils/official_models.py`` 的模型管理架构。
所有模型列表和 URL 模板与 PaddleX 3.0 保持同步。

架构::

    ALL_MODELS              ← 全量 PaddleX 推理模型列表（300+）
    ONNX_MODELS             ← 支持 ONNX 导出的模型子集
    BOS_BASE_URL            ← 百度对象存储下载基地址
    _name_to_paddle_name()  ← 本地目录名 → Paddle 模型名
    get_model_url()         ← 根据模型名返回完整下载 URL
"""

import os
import re

# ═══════════════════════════════════════════════════════════════
#  BOS 下载配置（对齐 PaddleX _BosModelHoster）
# ═══════════════════════════════════════════════════════════════

BOS_VERSION = "paddle3.0.0"
BOS_BASE_URL = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model"

# ═══════════════════════════════════════════════════════════════
#  ModelScope 下载配置（对齐 PaddleX _ModelScopeModelHoster）
#  ModelScope 上 PaddlePaddle/{model_name}_onnx 仓库直接提供
#  已转换好的 ONNX 模型，无需 paddlex 转换。
# ═══════════════════════════════════════════════════════════════

MODELSCOPE_BASE_URL = "https://modelscope.cn"
MODELSCOPE_NAMESPACE = "PaddlePaddle"

# 对齐 PaddleX ONNX_SUPPORTED_MODELS：这些模型在 ModelScope 上
# 有 {name}_onnx 仓库，可直接下载 ONNX 格式（无需 paddlex 转换）
MODELSCOPE_ONNX_MODELS = {
    # ── 文档方向分类 / 文本行方向分类 ──
    "PP-LCNet_x0_25_textline_ori",
    "PP-LCNet_x1_0_doc_ori",
    "PP-LCNet_x1_0_textline_ori",
    "PP-LCNet_x1_0_table_cls",
    # ── 文档矫正 ──
    "UVDoc",
    # ── 表格结构识别 ──
    "SLANet",
    "SLANet_plus",
    "SLANeXt_wired",
    "SLANeXt_wireless",
    # ── 表格单元格检测 ──
    "RT-DETR-L_wired_table_cell_det",
    "RT-DETR-L_wireless_table_cell_det",
    # ── 版面检测 ──
    "PP-DocLayoutV2",
    "PP-DocLayoutV3",
    "PP-DocLayout_plus-L",
    "PP-DocBlockLayout",
    # ── OCR v5 (ONNX 原生支持) ──
    "PP-OCRv5_server_det", "PP-OCRv5_mobile_det",
    "PP-OCRv5_server_rec", "PP-OCRv5_mobile_rec",
    # ── OCR v6 (ONNX 原生支持) ──
    "PP-OCRv6_medium_det", "PP-OCRv6_small_det", "PP-OCRv6_tiny_det",
    "PP-OCRv6_medium_rec", "PP-OCRv6_small_rec", "PP-OCRv6_tiny_rec",
    # ── 多语言 v5 ──
    "arabic_PP-OCRv5_mobile_rec", "cyrillic_PP-OCRv5_mobile_rec",
    "devanagari_PP-OCRv5_mobile_rec", "el_PP-OCRv5_mobile_rec",
    "en_PP-OCRv5_mobile_rec", "eslav_PP-OCRv5_mobile_rec",
    "korean_PP-OCRv5_mobile_rec", "latin_PP-OCRv5_mobile_rec",
    "ta_PP-OCRv5_mobile_rec", "te_PP-OCRv5_mobile_rec",
    "th_PP-OCRv5_mobile_rec",
}

# ═══════════════════════════════════════════════════════════════
#  ONNX 模型集合（PaddleX ONNX_SUPPORTED_MODELS + 本项目额外支持）
#  凡是 BOS 上有 infer.tar 的 Paddle 模型，均可通过 Paddle2ONNX 转换使用
# ═══════════════════════════════════════════════════════════════

ONNX_MODELS = {
    # ── 文档方向分类 / 文本行方向分类 ──
    "PP-LCNet_x0_25_textline_ori",
    "PP-LCNet_x1_0_doc_ori",
    "PP-LCNet_x1_0_textline_ori",
    "PP-LCNet_x1_0_table_cls",
    # ── 文档矫正 ──
    "UVDoc",
    # ── 表格结构识别 ──
    "SLANet",
    "SLANet_plus",
    "SLANeXt_wired",
    "SLANeXt_wireless",
    # ── 版面检测 (layout detection) ──
    "RT-DETR-H_layout_17cls",
    "RT-DETR-H_layout_3cls",
    "PicoDet-L_layout_17cls",
    "PicoDet-L_layout_3cls",
    "PicoDet-S_layout_17cls",
    "PicoDet-S_layout_3cls",
    "PicoDet_layout_1x",
    "PicoDet_layout_1x_table",
    "PP-DocLayout-L",
    "PP-DocLayout-M",
    "PP-DocLayout-S",
    "PP-DocLayoutV2",
    "PP-DocLayoutV3",
    "PP-DocLayout_plus-L",
    "PP-DocBlockLayout",
    # ── 表格单元格检测 ──
    "RT-DETR-L_wired_table_cell_det",
    "RT-DETR-L_wireless_table_cell_det",
    # ── 印章检测 ──
    "PP-OCRv4_server_seal_det",
    "PP-OCRv4_mobile_seal_det",
    # ── OCR v4 (det / rec) ──
    "PP-OCRv4_server_det", "PP-OCRv4_mobile_det",
    "PP-OCRv4_server_rec", "PP-OCRv4_mobile_rec",
    "PP-OCRv4_server_rec_doc",
    "en_PP-OCRv4_mobile_rec",
    # ── OCR v5 (ONNX 原生支持) ──
    "PP-OCRv5_server_det", "PP-OCRv5_mobile_det",
    "PP-OCRv5_server_rec", "PP-OCRv5_mobile_rec",
    # ── OCR v6 (ONNX 原生支持) ──
    "PP-OCRv6_medium_det", "PP-OCRv6_small_det", "PP-OCRv6_tiny_det",
    "PP-OCRv6_medium_rec", "PP-OCRv6_small_rec", "PP-OCRv6_tiny_rec",
    # ── 多语言 v5 ──
    "arabic_PP-OCRv5_mobile_rec", "cyrillic_PP-OCRv5_mobile_rec",
    "devanagari_PP-OCRv5_mobile_rec", "el_PP-OCRv5_mobile_rec",
    "en_PP-OCRv5_mobile_rec", "eslav_PP-OCRv5_mobile_rec",
    "korean_PP-OCRv5_mobile_rec", "latin_PP-OCRv5_mobile_rec",
    "ta_PP-OCRv5_mobile_rec", "te_PP-OCRv5_mobile_rec",
    "th_PP-OCRv5_mobile_rec",
    # ── 公式识别 ──
    "PP-FormulaNet_plus-L", "PP-FormulaNet_plus-M", "PP-FormulaNet_plus-S",
}

# ═══════════════════════════════════════════════════════════════
#  本地路径 → Paddle 模型名 映射
#  用于在模型缺失时，根据本地目录名反查 Paddle 模型名和下载 URL
# ═══════════════════════════════════════════════════════════════

# 对于 OCR 模型（det + rec 分离）, Paddle 命名是 {name}_det / {name}_rec
# 项目本地结构是 {name}/det/ 和 {name}/rec/
# 映射规则: models/PP-OCRv6_small/det/ → paddle_name="PP-OCRv6_small_det"

def _name_to_paddle_name(local_dirname: str, subdir: str = "") -> str:
    """将本地目录名 + 子目录转换为 Paddle 模型名
    
    Examples:
        ("PP-OCRv6_small", "det") → "PP-OCRv6_small_det"
        ("SLANet_plus", "") → "SLANet_plus"
        ("UVDoc", "") → "UVDoc"
    """
    if subdir in ("det", "rec"):
        return f"{local_dirname}_{subdir}"
    return local_dirname


def get_model_url(paddle_name: str) -> str:
    """根据 Paddle 模型名生成 BOS 下载 URL
    
    对齐 PaddleX _BosModelHoster._download() 的 URL 模板：
        {BOS_BASE_URL}/{version}/{model_name}_infer.tar
    
    Example:
        get_model_url("PP-OCRv6_small_det")
        → "https://.../paddle3.0.0/PP-OCRv6_small_det_infer.tar"
    """
    return f"{BOS_BASE_URL}/{BOS_VERSION}/{paddle_name}_infer.tar"


def find_paddle_name(local_dirname: str) -> str | None:
    """根据本地模型目录名查找对应的 Paddle 模型名（用于自动下载）
    
    匹配策略:
    1. 带 subdir 的标准结构: "PP-OCRv6_small"/"det" → "PP-OCRv6_small_det"
    2. 单文件模型直接匹配: "SLANet_plus" → "SLANet_plus"
    3. 模糊匹配 ONNX_MODELS 列表
    
    Returns:
        Paddle 模型名，未找到返回 None
    """
    # 去掉可能的 models/ 前缀
    name = local_dirname.replace("\\", "/").rstrip("/")
    name = name.split("/")[-1] if "/" in name else name

    # 一次匹配：det/rec 格式
    for sub in ("det", "rec"):
        pd_name = _name_to_paddle_name(name, sub)
        if pd_name in ONNX_MODELS:
            return pd_name

    # 直接匹配
    if name in ONNX_MODELS:
        return name

    # 模糊匹配（处理大小写差异等）
    name_lower = name.lower().replace("-", "").replace("_", "")
    for m in ONNX_MODELS:
        if m.lower().replace("-", "").replace("_", "") == name_lower:
            return m

    # 前缀匹配（如 PP-OCRv5_server → PP-OCRv5_server_det）
    for m in ONNX_MODELS:
        if m.startswith(name) or name.startswith(m.rsplit("_", 1)[0] if "_" in m else m):
            return m

    return None


def is_onnx_supported(paddle_name: str) -> bool:
    """检查模型是否支持 ONNX 导出"""
    return paddle_name in ONNX_MODELS


# ═══════════════════════════════════════════════════════════════
#  ModelScope 辅助函数
# ═══════════════════════════════════════════════════════════════

def is_modelscope_onnx_supported(paddle_name: str) -> bool:
    """检查模型是否支持从 ModelScope 直接下载 ONNX 格式

    对齐 PaddleX ``ONNX_SUPPORTED_MODELS``，这些模型在 ModelScope 上
    有 ``PaddlePaddle/{name}_onnx`` 仓库，直接提供已转换好的 ONNX 模型，
    无需安装 paddlex 进行 Paddle→ONNX 转换。
    """
    return paddle_name in MODELSCOPE_ONNX_MODELS


def get_modelscope_repo_id(paddle_name: str) -> str:
    """根据 Paddle 模型名生成 ModelScope 仓库 ID

    对齐 PaddleX ``_format_download_model_name`` + ``_ModelScopeModelHoster``:
    ONNX 格式模型名 = ``{model_name}_onnx``，仓库 ID = ``PaddlePaddle/{name}_onnx``

    Example:
        get_modelscope_repo_id("PP-OCRv6_small_det")
        → "PaddlePaddle/PP-OCRv6_small_det_onnx"
    """
    return f"{MODELSCOPE_NAMESPACE}/{paddle_name}_onnx"
