"""
paths - 模型路径解析与字符字典加载

提供项目模型目录的定位、det/rec 子目录中 ONNX 文件路径的自动解析，
以及 inference.yml 字符字典的加载。
"""

import logging
import os
from typing import List, Optional

from .model_auto_download import auto_download_model

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
#  项目根目录
# ═══════════════════════════════════════════════════════════════

def _get_project_root() -> str:
    """获取项目根目录（models 所在目录）"""
    current = os.path.dirname(os.path.abspath(__file__))
    for _ in range(5):
        parent = os.path.dirname(current)
        if os.path.isdir(os.path.join(parent, "models")):
            return parent
        current = parent
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ═══════════════════════════════════════════════════════════════
#  模型路径解析
# ═══════════════════════════════════════════════════════════════

def get_model_paths(model_dir: str) -> dict:
    """根据模型主目录自动解析 det / rec 子目录中的模型文件。

    目录结构::

        {model_dir}/
            det/
                inference.onnx   ← 检测模型
                inference.yml    ← 检测配置（可选）
            rec/
                inference.onnx   ← 识别模型
                inference.yml    ← 识别配置（含字符字典）

    Args:
        model_dir: 模型主目录路径，内部必须包含 ``det/`` 和 ``rec/`` 子目录。

    Returns:
        ``{"det_onnx": ..., "det_yaml": ..., "rec_onnx": ..., "rec_yaml": ...}``

    Raises:
        FileNotFoundError: 必要模型文件不存在
    """
    det_dir = os.path.join(model_dir, "det")
    rec_dir = os.path.join(model_dir, "rec")

    if not os.path.isdir(det_dir):
        try:
            auto_download_model(os.path.basename(model_dir) + "_det",
                                os.path.join(det_dir, "inference.onnx"))
        except Exception:
            pass
        if not os.path.isdir(det_dir):
            raise FileNotFoundError(f"检测子目录不存在: {det_dir}")
    if not os.path.isdir(rec_dir):
        try:
            auto_download_model(os.path.basename(model_dir) + "_rec",
                                os.path.join(rec_dir, "inference.onnx"))
        except Exception:
            pass
        if not os.path.isdir(rec_dir):
            raise FileNotFoundError(f"识别子目录不存在: {rec_dir}")

    det_onnx = os.path.join(det_dir, "inference.onnx")
    rec_onnx = os.path.join(rec_dir, "inference.onnx")
    rec_yaml = os.path.join(rec_dir, "inference.yml")
    det_yaml = os.path.join(det_dir, "inference.yml")

    if not os.path.isfile(det_onnx):
        try:
            auto_download_model(os.path.basename(model_dir) + "_det", det_onnx)
        except Exception:
            pass
        if not os.path.isfile(det_onnx):
            raise FileNotFoundError(f"检测模型不存在: {det_onnx}")
    if not os.path.isfile(rec_onnx):
        try:
            auto_download_model(os.path.basename(model_dir) + "_rec", rec_onnx)
        except Exception:
            pass
        if not os.path.isfile(rec_onnx):
            raise FileNotFoundError(f"识别模型不存在: {rec_onnx}")
    if not os.path.isfile(rec_yaml):
        raise FileNotFoundError(f"字符字典文件不存在: {rec_yaml}")

    logger.info("模型路径已解析: %s", os.path.basename(model_dir))
    logger.info("  检测: %s", det_onnx)
    logger.info("  识别: %s", rec_onnx)
    logger.info("  字典: %s", rec_yaml)

    return {
        "det_onnx": det_onnx,
        "det_yaml": det_yaml,
        "rec_onnx": rec_onnx,
        "rec_yaml": rec_yaml,
    }


def _get_default_model_dir() -> str:
    """获取默认模型目录"""
    ocr_root = os.path.join(_get_project_root(), "models")
    # 按优先级尝试可用的模型
    for name in ("PP-OCRv6_small", "PP-OCRv6_medium", "PP-OCRv6_tiny",
                 "PP-OCRv5_mobile", "PP-OCRv4_mobile"):
        candidate = os.path.join(ocr_root, name)
        det_onnx = os.path.join(candidate, "det", "inference.onnx")
        rec_onnx = os.path.join(candidate, "rec", "inference.onnx")
        if os.path.isfile(det_onnx) and os.path.isfile(rec_onnx):
            return candidate
    raise FileNotFoundError(f"未找到可用的 OCR 模型，请检查 {ocr_root} 目录结构")


# 模块级默认值（惰性求值）
_DEFAULT_MODEL_DIR: Optional[str] = None


def _default_paths() -> dict:
    """获取默认模型路径（惰性初始化，仅首次调用时探测）"""
    global _DEFAULT_MODEL_DIR
    if _DEFAULT_MODEL_DIR is None:
        _DEFAULT_MODEL_DIR = _get_default_model_dir()
    return get_model_paths(_DEFAULT_MODEL_DIR)


# ═══════════════════════════════════════════════════════════════
#  字符字典加载
# ═══════════════════════════════════════════════════════════════

def load_character_dict(yaml_path: str) -> List[str]:
    """从 PP-OCR inference.yml 中解析 character_dict 列表

    Args:
        yaml_path: inference.yml 文件路径

    Returns:
        字符列表，例如 [' ', '!', '"', ...]

    Raises:
        RuntimeError: 无法加载字符字典
    """
    chars: List[str] = []
    in_section = False

    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.rstrip("\n\r")
                s = stripped.lstrip()
                if s == "character_dict:":
                    in_section = True
                    continue
                if not in_section:
                    continue
                if s.startswith("- "):
                    val = s[2:].strip()
                    if (val.startswith("'") and val.endswith("'")) or \
                       (val.startswith('"') and val.endswith('"')):
                        val = val[1:-1]
                    chars.append(val)
                elif s and ":" in s and not s.startswith("-"):
                    break

        if chars:
            logger.info("字符字典已加载: %d 个字符", len(chars))
            return chars
    except FileNotFoundError:
        logger.error("字典文件不存在: %s", yaml_path)
    except Exception as e:
        logger.error("加载字典失败: %s", e)

    raise RuntimeError(f"无法加载字符字典: {yaml_path}")
