"""跨平台中文字体加载模块

在 Windows / Linux / macOS 上自动查找系统中可用的中文字体，
返回 Pillow ImageFont 对象供 OCR 可视化使用。
"""

import os
import logging
from pathlib import Path
from PIL import ImageFont

logger = logging.getLogger(__name__)

# ── Windows 常见中文字体路径（按优先级排列） ──
_WIN_FONT_DIRS = [
    r"C:\Windows\Fonts",
]

_WIN_FONT_NAMES = [
    "simhei.ttf",       # 黑体
    "msyh.ttc",         # 微软雅黑
    "msyhbd.ttc",       # 微软雅黑粗体
    "simsun.ttc",       # 宋体
    "simkai.ttf",       # 楷体
    "STKAITI.TTF",      # 华文楷体
    "STSONG.TTF",       # 华文宋体
    "STHEITI.TTF",      # 华文黑体
    "STFANGSO.TTF",     # 华文仿宋
]

# ── Linux 常见中文字体路径 ──
_LINUX_FONT_DIRS = [
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.fonts"),
]

_LINUX_FONT_NAMES = [
    "wqy-microhei.ttc",             # 文泉驿微米黑
    "wqy-zenhei.ttc",               # 文泉驿正黑
    "NotoSansCJK-Regular.ttc",      # Noto Sans CJK
    "DroidSansFallbackFull.ttf",    # Droid Sans Fallback
    "wqy-microhei/WenQuanYi Micro Hei.ttf",
    "truetype/wqy/wqy-microhei.ttc",
    "truetype/wqy/wqy-zenhei.ttc",
    "truetype/droid/DroidSansFallbackFull.ttf",
    "truetype/noto/NotoSansCJK-Regular.ttc",
    "opentype/noto/NotoSansCJK-Regular.ttc",
]

# ── macOS 常见中文字体路径 ──
_MAC_FONT_DIRS = [
    "/System/Library/Fonts",
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
]

_MAC_FONT_NAMES = [
    "PingFang.ttc",                # 苹方
    "Hiragino Sans GB.ttc",        # 冬青黑体
    "STHeiti Light.ttc",           # 华文黑体
    "STHeiti Medium.ttc",
    "STKaiti.ttf",                 # 华文楷体
    "STSong.ttf",                  # 华文宋体
    "Apple LiGothic Medium.ttf",
]

# 缓存已找到的字体路径
_cached_font_path: str | None = None


def _find_chinese_font() -> str | None:
    """自动搜索系统中的中文字体，返回第一个找到的字体路径。"""
    import platform

    system = platform.system()

    if system == "Windows":
        font_dirs = _WIN_FONT_DIRS
        font_names = _WIN_FONT_NAMES
    elif system == "Darwin":
        font_dirs = _MAC_FONT_DIRS
        font_names = _MAC_FONT_NAMES
    else:  # Linux
        font_dirs = _LINUX_FONT_DIRS
        font_names = _LINUX_FONT_NAMES

    for font_dir in font_dirs:
        if not os.path.isdir(font_dir):
            continue
        # 先精确匹配文件名
        for name in font_names:
            full = os.path.join(font_dir, name)
            if os.path.isfile(full):
                logger.debug(f"找到中文字体: {full}")
                return full
        # 再递归搜索（仅 Linux 需要，因为字体可能嵌套在子目录中）
        if system == "Linux":
            for root, _dirs, files in os.walk(font_dir):
                for f in files:
                    if f.lower() in {n.lower() for n in font_names}:
                        full = os.path.join(root, f)
                        logger.debug(f"找到中文字体: {full}")
                        return full

    return None


def get_chinese_font(size: int = 20) -> ImageFont.FreeTypeFont:
    """获取中文字体（自动查找系统字体）。

    Args:
        size: 字体大小（像素），默认 20

    Returns:
        Pillow ImageFont.FreeTypeFont 对象

    Raises:
        FileNotFoundError: 系统中找不到任何中文字体
    """
    global _cached_font_path

    if _cached_font_path is None:
        _cached_font_path = _find_chinese_font()

    if _cached_font_path is None:
        raise FileNotFoundError(
            "未找到系统中文字体。请安装中文字体，例如：\n"
            "  Windows: 无需额外操作（系统自带）\n"
            "  Linux:   sudo apt install fonts-wqy-microhei\n"
            "  macOS:   系统自带 PingFang / Hiragino Sans GB\n"
            "或手动指定字体路径：在代码中调用 get_chinese_font 前设置 "
            "platform_utils.fonts._cached_font_path 为你本地字体文件的绝对路径"
        )

    return ImageFont.truetype(_cached_font_path, size=size)
