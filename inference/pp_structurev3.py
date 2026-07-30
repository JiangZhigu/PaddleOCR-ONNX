"""
pp_structurev3 - PP-StructureV3 文档解析产线 (纯 ONNX Runtime 实现)

完整复刻 PaddleX ``_LayoutParsingPipelineV2.predict()`` 的编排流程，
全程使用 onnxruntime，不依赖 PaddlePaddle / PaddleX。

产线流程（对齐 paddlex/inference/pipelines/layout_parsing/pipeline_v2.py）::

    predict(input)
      ├── [1] DocPreprocessor（方向分类 + 文档矫正）            ✅ ONNX
      ├── [2] LayoutDetection（版面检测）                       ✅ ONNX
      ├── [3] 整页 OCR（文本检测 + 文本行方向 + 识别）          ✅ ONNX
      ├── [4] 按版面块路由:
      │   ├── text/title/header/footer → 直接取 OCR 结果
      │   ├── table  → TableStructureRecognition (SLANet)      ✅ ONNX
      │   ├── seal   → SealRecognition                         ✅ ONNX
      │   ├── image  → 保存为图片，markdown 用 <img> 引用
      │   └── formula → (保留接口，暂不支持)
      └── [5] 组装 parsing_res_list → LayoutParsingResult

输出格式严格对齐 paddlex LayoutParsingResultV2 的 JSON schema：
    parsing_res_list / doc_preprocessor_res / layout_det_res / overall_ocr_res / ...
并实现 save_to_json / save_to_markdown / save_to_word / print。
"""

import base64
import json
import logging
import os
import re
from xml.sax.saxutils import escape as _xml_escape
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from ._inputs import InputItem, iter_input_items
from .classifier import TextClassifier, TextLineClassifier
from .layout_detection import LayoutDetection
from .ocr_engine import PaddleOCR, _standalone_model_path
from .paths import _get_project_root, _default_paths
from .providers import resolve_providers
from .results import BaseResult, DocPreprocessorResult
from .seal_recognition import SealRecognition
from .table_pipeline import TablePipeline
from .table_recognition import TableStructureRecognition
from .unwarp import DocUnwarper, DocumentPreprocessor

logger = logging.getLogger(__name__)
PROJECT_ROOT = _get_project_root()

# ═══════════════════════════════════════════════════════════════
#  标签映射（对齐 paddlex setting.py BLOCK_LABEL_MAP）
# ═══════════════════════════════════════════════════════════════

DOC_TITLE_LABELS = {"doc_title"}
PARAGRAPH_TITLE_LABELS = {"paragraph_title", "abstract_title", "reference_title", "content_title"}
VISION_LABELS = {"image", "table", "chart", "flowchart", "figure"}
HEADER_LABELS = {"header", "header_image"}
FOOTER_LABELS = {"footer", "footer_image", "footnote"}
IMAGE_LABELS = {"image", "figure", "seal"}
TEXT_LABELS = {"text"}

# 默认 markdown 忽略标签（对齐 paddlex 默认值）
DEFAULT_MARKDOWN_IGNORE_LABELS = [
    "number", "footnote", "header", "header_image",
    "footer", "footer_image", "aside_text",
]

DEFAULT_LAYOUT_THRESHOLD = {
    0: 0.3, 1: 0.5, 2: 0.4, 3: 0.5, 4: 0.5,
    5: 0.5, 6: 0.5, 7: 0.3, 8: 0.5, 9: 0.5,
    10: 0.5, 11: 0.5, 12: 0.5, 13: 0.5, 14: 0.5,
    15: 0.45, 16: 0.5, 17: 0.5, 18: 0.5, 19: 0.5,
}
DEFAULT_LAYOUT_MERGE_MODE = {
    0: "large", 1: "large", 2: "union", 3: "union", 4: "union",
    5: "union", 6: "union", 7: "large", 8: "union", 9: "union",
    10: "union", 11: "union", 12: "union", 13: "union", 14: "union",
    15: "union", 16: "large", 17: "union", 18: "union", 19: "union",
}

_RESULT_IMAGE_KEYS = {
    "input_img", "output_img", "rot_img", "doctr_img",
    "doc_preprocessor_image", "vis_fonts",
}


def _without_runtime_images(value):
    """Remove runtime image arrays while preserving the public result schema."""
    if isinstance(value, BaseResult):
        return value.json["res"]
    if isinstance(value, dict):
        return {
            key: _without_runtime_images(item)
            for key, item in value.items()
            if key not in _RESULT_IMAGE_KEYS
        }
    if isinstance(value, list):
        return [_without_runtime_images(item) for item in value]
    if isinstance(value, tuple):
        return [_without_runtime_images(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


# ═══════════════════════════════════════════════════════════════
#  数据结构
# ═══════════════════════════════════════════════════════════════

class LayoutBlock:
    """版面解析块（精简版，对齐 paddlex LayoutBlock 核心字段）"""

    def __init__(self, label: str, bbox: list, content: str = ""):
        self.label = label
        self.bbox = [int(v) for v in bbox]
        self.content = content
        self.index: Optional[int] = None        # block_id
        self.order_index: Optional[int] = None  # block_order（阅读顺序）

    def to_dict(self) -> dict:
        return {
            "block_label": self.label,
            "block_content": self.content,
            "block_bbox": self.bbox,
            "block_id": self.index,
            "block_order": self.order_index,
        }


# ═══════════════════════════════════════════════════════════════
#  结果对象
# ═══════════════════════════════════════════════════════════════

class StructureResult(BaseResult):
    """PP-StructureV3 单图解析结果，对齐 paddlex LayoutParsingResultV2 的接口。

    支持 ``print()`` / ``save_to_json()`` / ``save_to_markdown()`` / ``save_to_word()``。
    """

    def __init__(self, data: dict):
        super().__init__(data)
        self._data = self

    @property
    def json(self) -> dict:
        return {"res": self._to_full_json_dict()}

    @property
    def str(self) -> dict:
        return {"res": self._to_print_dict()}

    # ── 内部字段访问 ──
    @property
    def parsing_res_list(self) -> List[LayoutBlock]:
        return self._data["parsing_res_list"]

    @property
    def input_path(self):
        return self._data.get("input_path")

    # ── print() ──
    def print(self, json_format: bool = False, indent: int = 4, **kwargs):
        """打印结构化结果（对齐 paddlex JsonMixin.print）"""
        data = self._to_print_dict()
        if json_format:
            print(json.dumps(data, ensure_ascii=False, indent=indent, default=_json_default))
        else:
            print(json.dumps(data, ensure_ascii=False, indent=indent, default=_json_default))

    def _to_print_dict(self) -> dict:
        """精简打印字典（对齐 paddlex _to_str 输出）"""
        data = {
            "input_path": self._data.get("input_path"),
            "page_index": self._data.get("page_index"),
            "page_count": self._data.get("page_count"),
            "model_settings": self._data.get("model_settings"),
            "parsing_res_list": [b.to_dict() for b in self._data["parsing_res_list"]],
        }
        return data

    # ── save_to_json() ──
    def save_to_json(self, save_path: str, **kwargs) -> str:
        """保存完整 JSON 结果，同时导出图片块至 imgs/ 子目录"""
        explicit_file = str(save_path).lower().endswith(".json")
        output_dir = os.path.dirname(save_path) if explicit_file else save_path
        output_dir = output_dir or "."
        os.makedirs(output_dir, exist_ok=True)
        imgs_dir = os.path.join(output_dir, "imgs")
        os.makedirs(imgs_dir, exist_ok=True)

        img_array = self._data.get("doc_preprocessor_image")
        data = self._to_full_json_dict()
        # 为图片块保存裁剪文件并更新 block_content
        for item in data.get("parsing_res_list", []):
            if item["block_label"] in ("image", "figure") and img_array is not None:
                x1, y1, x2, y2 = item["block_bbox"]
                crop = img_array[y1:y2, x1:x2]
                if crop.size > 0:
                    fname = f"img_{x1}_{y1}_{x2}_{y2}.jpg"
                    cv2.imwrite(os.path.join(imgs_dir, fname), crop)
                    item["block_content"] = f"imgs/{fname}"
                    item["image_path"] = f"imgs/{fname}"

        basename = os.path.basename(self._data.get("input_path") or "result")
        name, _ = os.path.splitext(basename)
        out_file = (
            save_path
            if explicit_file
            else os.path.join(output_dir, f"{name}_res.json")
        )
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4, default=_json_default)
        return out_file

    def _to_full_json_dict(self) -> dict:
        """完整 JSON 字典（对齐样例 ScreenShot_*_res.json 的字段）"""
        ms = self._data.get("model_settings", {})
        data = {
            "input_path": self._data.get("input_path"),
            "page_index": self._data.get("page_index"),
            "page_count": self._data.get("page_count"),
            "width": self._data.get("width"),
            "height": self._data.get("height"),
            "model_settings": ms,
            "parsing_res_list": [b.to_dict() for b in self._data["parsing_res_list"]],
        }
        if ms.get("use_doc_preprocessor"):
            data["doc_preprocessor_res"] = _without_runtime_images(
                self._data.get("doc_preprocessor_res", {})
            )
        data["layout_det_res"] = _without_runtime_images(
            self._data.get("layout_det_res", {})
        )
        if ms.get("use_region_detection"):
            data["region_det_res"] = _without_runtime_images(
                self._data.get("region_det_res")
            )
        data["overall_ocr_res"] = _without_runtime_images(
            self._data.get("overall_ocr_res", {})
        )
        if ms.get("use_table_recognition") and self._data.get("table_res_list"):
            data["table_res_list"] = self._data["table_res_list"]
        if ms.get("use_seal_recognition") and self._data.get("seal_res_list"):
            data["seal_res_list"] = self._data["seal_res_list"]
        if ms.get("use_formula_recognition"):
            data["formula_res_list"] = self._data.get("formula_res_list", [])
        return data

    # ── save_to_markdown() ──
    def save_to_markdown(self, save_path: str, **kwargs) -> str:
        """保存 Markdown 结果（对齐 paddlex _to_markdown + MarkdownConverter）"""
        os.makedirs(save_path, exist_ok=True)
        imgs_dir = os.path.join(save_path, "imgs")
        os.makedirs(imgs_dir, exist_ok=True)

        blocks: List[LayoutBlock] = self._data["parsing_res_list"]
        img_width = self._data.get("width", 1) or 1

        # 保存图片块
        img_paths: Dict[int, str] = {}
        for i, block in enumerate(blocks):
            if block.label in IMAGE_LABELS:
                x1, y1, x2, y2 = block.bbox
                if x2 <= x1 or y2 <= y1:
                    continue
                img_array = self._data.get("doc_preprocessor_image")
                if img_array is None:
                    continue
                crop = img_array[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                fname = f"img_in_image_box_{x1}_{y1}_{x2}_{y2}.jpg"
                cv2.imwrite(os.path.join(imgs_dir, fname), crop)
                img_paths[i] = f"imgs/{fname}"

        md_text = self._build_markdown_text(blocks, img_width, img_paths)

        basename = os.path.basename(self._data.get("input_path") or "result")
        name, _ = os.path.splitext(basename)
        out_file = os.path.join(save_path, f"{name}.md")
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(md_text)
        return out_file

    def to_markdown(self, img_paths: Dict[int, str] = None) -> dict:
        """返回 markdown 文本和段落延续标志（对齐 paddlex _to_markdown 返回结构）。

        Args:
            img_paths: 图片索引到路径的映射，不传则图片块降级为占位文本

        Returns:
            ``{"markdown_texts": str,
               "page_continuation_flags": [first_is_new_para: bool, last_ends_para: bool],
               "input_path": str, "page_index": None}``
        """
        blocks: List[LayoutBlock] = self._data["parsing_res_list"]
        img_width = self._data.get("width", 1) or 1
        if img_paths is None:
            img_paths = {}
        md_text = self._build_markdown_text(blocks, img_width, img_paths)

        # 段落延续标志
        flags = self._compute_continuation_flags(blocks)
        return {
            "markdown_texts": md_text,
            "page_continuation_flags": flags,
            "input_path": self._data.get("input_path"),
            "page_index": None,
        }

    def _build_markdown_text(
        self, blocks: list, img_width: int, img_paths: dict
    ) -> str:
        """组装 markdown 文本（供 save_to_markdown 和 to_markdown 共用）"""
        ms = self._data.get("model_settings", {})
        ignore_labels = set(ms.get("markdown_ignore_labels") or DEFAULT_MARKDOWN_IGNORE_LABELS)

        md_lines: List[str] = []
        for i, block in enumerate(blocks):
            label = block.label
            if label in ignore_labels:
                continue
            if label in VISION_LABELS - {"table"}:
                if i in img_paths:
                    bbox = block.bbox
                    w = bbox[2] - bbox[0]
                    pct = max(1, round(w * 100 / img_width))
                    md_lines.append(
                        f'<div style="text-align: center;"><img src="{img_paths[i]}" '
                        f'alt="Image" width="{pct}%" /></div>'
                    )
                continue
            if label == "table":
                content = block.content
                if content:
                    # 转为可读的 Markdown 表格，不再内嵌原始 HTML
                    md_table = PPStructureV3._html_table_to_markdown(content)
                    md_lines.append("\n" + md_table + "\n")
                continue
            if label == "formula":
                content = block.content
                if content:
                    md_lines.append(f"$${content}$$")
                continue
            content = block.content
            if not content:
                continue
            if label in DOC_TITLE_LABELS:
                md_lines.append(f"\n# {content.strip()}\n")
            elif label in PARAGRAPH_TITLE_LABELS:
                md_lines.append(f"\n## {content.strip()}\n")
            else:
                md_lines.append(content.rstrip() + "\n")

        md_text = "\n".join(md_lines)
        md_text = re.sub(r"\n{3,}", "\n\n", md_text).strip() + "\n"
        return md_text

    @staticmethod
    def _compute_continuation_flags(blocks: list) -> list:
        """计算段落的开头/结尾标志（对齐 paddlex get_seg_flag 逻辑）

        Returns:
            ``[first_is_new_para: bool, last_ends_para: bool]``
            - ``first_is_new_para``: True 表示此页第一个文本块是新段落（上一页正常结尾）
            - ``last_ends_para``: True 表示此页最后一个文本块是完整段落结尾
        """
        SENTENCE_END = set("。！？；…—")
        SENTENCE_END_EN = set(".!?;")

        # 跳过空白/忽略标签块，找到第一个和最后一个有效文本块
        visible = [
            b for b in blocks
            if b.content or b.label in VISION_LABELS
        ]
        # 收集文本块
        text_blocks = [b for b in blocks if b.content and b.label not in VISION_LABELS]

        # first_is_new_para: 第一个可见块是标题/图片/表格 → 肯定是新段落
        first_is_new = True
        if visible:
            first = visible[0]
            if first.label not in DOC_TITLE_LABELS and first.label not in PARAGRAPH_TITLE_LABELS and first.label not in VISION_LABELS:
                # 第一个块是普通文本，检查它是否像段落延续
                content = first.content.strip()
                if content and len(content) > 0:
                    ch = content[0]
                    # 若开头是小写英文字母或中文非标点 → 可能是延续
                    if ch.isascii() and ch.islower():
                        first_is_new = False
                    elif '\u4e00' <= ch <= '\u9fff':
                        first_is_new = True  # 中文文本默认为新段落

        # last_ends_para: 最后一个文本块是否以完整句子结尾
        last_ends = True
        if text_blocks:
            last_content = text_blocks[-1].content.rstrip()
            if last_content:
                last_ch = last_content[-1]
                if last_ch in SENTENCE_END or last_ch in SENTENCE_END_EN:
                    last_ends = True
                elif '\u4e00' <= last_ch <= '\u9fff':
                    # 中文不以句号结尾 → 可能未完结
                    last_ends = False
                elif last_ch.isascii() and last_ch.isalpha():
                    last_ends = False
                # else: 数字/符号等，默认当作已完结

        return [first_is_new, last_ends]

    # ── save_layout_image() ──
    def save_layout_image(self, save_path: str, **kwargs) -> str:
        """保存版面检测可视化图片。

        在原图上绘制各块的边界框和类别标签。

        Args:
            save_path: 保存目录路径

        Returns:
            保存的图片文件路径
        """
        from PIL import Image, ImageDraw

        os.makedirs(save_path, exist_ok=True)

        img_array = self._data.get("doc_preprocessor_image")
        if img_array is None:
            raise ValueError("没有可用的预处理图像")

        # 颜色映射（与 webui 保持一致）
        COLOR_MAP = {
            "text": (66, 133, 244), "paragraph_title": (66, 133, 244),
            "doc_title": (234, 67, 53), "abstract": (234, 67, 53),
            "table": (52, 168, 83), "table_title": (52, 168, 83),
            "image": (153, 51, 255), "figure": (153, 51, 255),
            "formula": (255, 152, 0), "algorithm": (255, 152, 0),
            "header": (150, 150, 150), "footer": (150, 150, 150),
            "footnote": (150, 150, 150), "number": (150, 150, 150),
            "seal": (251, 188, 4), "reference": (150, 150, 150),
        }

        # 尝试加载中文字体
        font = None
        try:
            from platform_utils.fonts import get_chinese_font
            font = get_chinese_font(14)
        except Exception:
            pass

        rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil)

        blocks: List[LayoutBlock] = self._data["parsing_res_list"]
        for i, block in enumerate(blocks):
            x1, y1, x2, y2 = block.bbox
            label = block.label
            order = block.order_index

            color = COLOR_MAP.get(label, (150, 150, 150))
            # 绘制矩形框
            draw.rectangle((x1, y1, x2, y2), outline=color, width=3)

            # 标签 + 阅读顺序
            tag = f"{label}"
            if order is not None:
                tag = f"{order}. {label}"

            if font:
                bbox_text = draw.textbbox((0, 0), tag, font=font)
                tw, th = bbox_text[2] - bbox_text[0], bbox_text[3] - bbox_text[1]
            else:
                tw, th = len(tag) * 8, 16

            tx = x1 + 3
            ty = max(0, y1 - th - 4)
            # 半透明背景（RGBA）
            draw.rectangle((tx - 2, ty - 2, tx + tw + 4, ty + th + 4),
                           fill=color + (180,))
            if font:
                draw.text((tx, ty), tag, fill=(255, 255, 255), font=font)
            else:
                draw.text((tx, ty), tag, fill=(255, 255, 255))

        result_img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        basename = os.path.basename(self._data.get("input_path") or "result")
        name, _ = os.path.splitext(basename)
        out_file = os.path.join(save_path, f"{name}_layout.jpg")
        cv2.imwrite(out_file, result_img)
        return out_file

    # ── save_to_html() ──
    def save_to_html(self, save_path: str, **kwargs) -> str:
        """保存 HTML 页面，根据原始坐标精准渲染每个版面元素。

        生成一个独立 HTML 文件，包含：
        - 低透明度原图作为背景参考
        - 文本块按坐标绝对定位，字号按高度推算
        - 图片块按坐标嵌入 base64 裁剪图
        - 表格块按坐标显示 HTML 表格
        """
        img_array = self._data.get("doc_preprocessor_image")
        page_w = self._data.get("width", 1) or 1
        page_h = self._data.get("height", 1) or 1
        blocks: List[LayoutBlock] = self._data["parsing_res_list"]

        # 原图 base64（低透明度背景）
        bg_b64 = ""
        if img_array is not None:
            _, buf = cv2.imencode(
                ".jpg", img_array, [cv2.IMWRITE_JPEG_QUALITY, 60]
            )
            bg_b64 = base64.b64encode(buf).decode()

        # 颜色映射
        COLOR_MAP = {
            "text": "#e8f0fe", "paragraph_title": "#fce8e6", "doc_title": "#fce8e6",
            "table": "#e6f4ea", "image": "#f3e8fd", "figure": "#f3e8fd",
            "formula": "#fef7e0", "header": "#f1f3f4", "footer": "#f1f3f4",
            "seal": "#fef7e0", "number": "#f1f3f4", "footnote": "#f1f3f4",
        }
        BORDER_MAP = {
            "text": "#4285f4", "paragraph_title": "#ea4335", "doc_title": "#ea4335",
            "table": "#34a853", "image": "#9334e6", "figure": "#9334e6",
            "formula": "#f9ab00", "header": "#9aa0a6", "footer": "#9aa0a6",
            "seal": "#f9ab00", "number": "#9aa0a6", "footnote": "#9aa0a6",
        }

        parts = []
        parts.append("""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#333;display:flex;justify-content:center;padding:20px}
.page{position:relative;background:#fff;box-shadow:0 4px 24px rgba(0,0,0,.3)}
.block{position:absolute;overflow:hidden;border-radius:2px;box-sizing:border-box}
.block-bg{opacity:0.15;transition:opacity .2s}
.block:hover .block-bg{opacity:0.85}
.block .label{position:absolute;top:0;left:0;font-size:8px;font-family:monospace;
  color:#fff;padding:0 4px;line-height:14px;border-radius:0 0 3px 0;z-index:10}
.block .content{position:relative;z-index:5}
.block-text{white-space:pre-wrap;word-break:break-word;font-family:"Microsoft YaHei","SimSun",sans-serif}
.block-image{display:flex;align-items:center;justify-content:center}
.block-image img{max-width:100%;max-height:100%;object-fit:contain}
.block-table{font-size:9px;font-family:monospace;white-space:pre-wrap;word-break:break-all}
</style></head><body>""")

        parts.append(f'<div class="page" style="width:{page_w}px;height:{page_h}px;')
        if bg_b64:
            parts.append(f'background-image:url(data:image/jpeg;base64,{bg_b64});'
                         f'background-size:{page_w}px {page_h}px')
        parts.append('">\n')

        for i, block in enumerate(blocks):
            x1, y1, x2, y2 = block.bbox
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            label = block.label
            bg = COLOR_MAP.get(label, "#f1f3f4")
            border = BORDER_MAP.get(label, "#9aa0a6")
            order = block.order_index

            # 字号根据 bbox 高度推算
            fs = max(9, min(24, int(h * 0.55)))

            parts.append(
                f'<div class="block" style="left:{x1}px;top:{y1}px;width:{w}px;height:{h}px;'
                f'border:1px solid {border}">'
                f'<div class="block-bg" style="position:absolute;inset:0;background:{bg}"></div>'
            )

            if label in ("image", "figure"):
                img_b64 = ""
                if img_array is not None:
                    crop = img_array[y1:y2, x1:x2]
                    if crop.size > 0:
                        _, buf = cv2.imencode(
                            ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85]
                        )
                        img_b64 = base64.b64encode(buf).decode()
                parts.append(f'<span class="label" style="background:{border}">{order if order else i+1}. {label}</span>')
                if img_b64:
                    parts.append(f'<div class="content block-image" style="width:{w}px;height:{h}px">'
                                 f'<img src="data:image/jpeg;base64,{img_b64}" /></div>')
                parts.append('</div>\n')

            elif label == "table":
                content = block.content
                parts.append(f'<span class="label" style="background:{border}">{order if order else i+1}. {label}</span>')
                if content:
                    parts.append(f'<div class="content block-table" style="font-size:{max(8, fs-2)}px;'
                                 f'padding:2px 4px">{_xml_escape(content[:300])}</div>')
                parts.append('</div>\n')

            else:
                content = block.content
                if label in DOC_TITLE_LABELS:
                    fs = max(16, min(32, int(h * 0.7)))
                    fw = "700"
                elif label in PARAGRAPH_TITLE_LABELS:
                    fs = max(13, min(24, int(h * 0.6)))
                    fw = "600"
                elif label in HEADER_LABELS | FOOTER_LABELS:
                    fs = max(8, min(12, int(h * 0.5)))
                    fw = "400"
                else:
                    fw = "400"
                ta = "center" if label in DOC_TITLE_LABELS else "left"
                parts.append(f'<span class="label" style="background:{border}">{order if order else i+1}. {label}</span>')
                if content:
                    parts.append(f'<div class="content block-text" style="font-size:{fs}px;font-weight:{fw};'
                                 f'text-align:{ta};line-height:1.4;padding:2px 4px">{_xml_escape(content)}</div>')
                parts.append('</div>\n')

        parts.append('</div></body></html>')

        basename = os.path.basename(self._data.get("input_path") or "result")
        name, _ = os.path.splitext(basename)
        out_file = os.path.join(save_path, f"{name}.html")
        with open(out_file, "w", encoding="utf-8") as f:
            f.write("".join(parts))
        return out_file

    # ── save_to_word() ──
    def save_to_word(self, save_path: str, **kwargs) -> str:
        """保存 Word 文档，排版对齐检测到的原始坐标。

        核心逻辑：
        1. 按 y 坐标排序块（从上到下），同一行按 x 排序（从左到右）
        2. 根据 bbox 位置设置左缩进（相对位置）
        3. 根据 bbox 高度推算字号
        4. 根据 y 间距设置段前间距
        5. 图片保持原始宽高比
        """
        try:
            from docx import Document
            from docx.shared import Inches, Pt, Cm, Emu
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            raise RuntimeError("save_to_word 需要 python-docx：pip install python-docx")

        os.makedirs(save_path, exist_ok=True)
        imgs_dir = os.path.join(save_path, "imgs")
        os.makedirs(imgs_dir, exist_ok=True)

        doc = Document()
        ms = self._data.get("model_settings", {})
        ignore_labels = set(ms.get("markdown_ignore_labels") or DEFAULT_MARKDOWN_IGNORE_LABELS)
        img_array = self._data.get("doc_preprocessor_image")
        page_w = self._data.get("width", 1) or 1
        page_h = self._data.get("height", 1) or 1

        # ── 设置页面方向 ──
        section = doc.sections[0]
        if page_h > page_w:
            section.orientation = 1  # 纵向
        else:
            section.orientation = 0  # 横向

        blocks: List[LayoutBlock] = [
            b for b in self._data["parsing_res_list"]
            if b.label not in ignore_labels
        ]

        # ── 按坐标排序：从上到下，同行从左到右 ──
        # 判断块是否"同行"：y 方向 IoU 超过阈值
        A4_W = Cm(16.0)  # A4 可用宽度约 16cm
        page_margin_left = Cm(2.0)
        page_margin_right = Cm(2.0)

        def _is_same_line(ba, bb):
            """两个块是否在同一行（y 方向有重叠）"""
            y1 = max(ba.bbox[1], bb.bbox[1])
            y2 = min(ba.bbox[3], bb.bbox[3])
            if y2 <= y1:
                return False
            h1 = ba.bbox[3] - ba.bbox[1]
            h2 = bb.bbox[3] - bb.bbox[1]
            overlap = y2 - y1
            return overlap > min(h1, h2) * 0.3

        # 分组：同行块聚到一起
        lines = []  # [[block, ...], ...]
        remaining = list(blocks)
        # 先按 y 粗略排序
        remaining.sort(key=lambda b: (b.bbox[1], b.bbox[0]))

        while remaining:
            current = remaining.pop(0)
            line = [current]
            # 找同行块
            i = 0
            while i < len(remaining):
                if _is_same_line(current, remaining[i]):
                    line.append(remaining.pop(i))
                else:
                    i += 1
            # 同行内按 x 排序
            line.sort(key=lambda b: b.bbox[0])
            lines.append(line)

        # 按每行的 min_y 排序
        lines.sort(key=lambda ln: min(b.bbox[1] for b in ln))

        # ── 字号推算 ──
        def _est_font_size(block):
            """根据 bbox 高度推算字号"""
            h = max(block.bbox[3] - block.bbox[1], 1)
            ratio = h / max(page_h, 1)
            # 标题通常占页高 3-8%，正文 1-2%
            if block.label in DOC_TITLE_LABELS:
                return Pt(max(18, min(28, int(ratio * 50))))
            elif block.label in PARAGRAPH_TITLE_LABELS:
                return Pt(max(14, min(20, int(ratio * 35))))
            elif block.label in HEADER_LABELS | FOOTER_LABELS:
                return Pt(max(8, min(11, int(ratio * 18))))
            else:
                return Pt(max(9, min(14, int(ratio * 20))))

        prev_y_max = 0  # 上一个块的 y 最大坐标（用于计算段前间距）

        for line_blocks in lines:
            for block in line_blocks:
                label = block.label
                content = block.content
                x1, y1, x2, y2 = block.bbox

                # ── 计算段前间距（基于 y 间隙） ──
                space_before_pt = 0
                if prev_y_max > 0:
                    y_gap = y1 - prev_y_max
                    if y_gap > 5:
                        space_before_pt = min(24, max(2, int(y_gap / page_h * 30)))

                # ── 计算左缩进（基于 x 坐标相对位置） ──
                # 只在 x1 不是左边缘时添加缩进
                left_margin = page_margin_left
                if x1 > page_w * 0.08:  # 距离左边缘超过 8%
                    indent_ratio = x1 / page_w
                    left_margin = Cm(2.0 + indent_ratio * 12.0)

                # ── 图片块 ──
                if label in IMAGE_LABELS - {"table"}:
                    if img_array is not None:
                        crop = img_array[y1:y2, x1:x2]
                        if crop.size > 0:
                            fname = f"word_{x1}_{y1}_{x2}_{y2}.jpg"
                            tmp = os.path.join(imgs_dir, fname)
                            cv2.imwrite(tmp, crop)
                            try:
                                p = doc.add_paragraph()
                                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                p.paragraph_format.space_before = Pt(space_before_pt)
                                run = p.add_run()
                                bw = max(x2 - x1, 1)
                                bh = max(y2 - y1, 1)
                                # 图片宽度不超过 14cm，保持比例
                                img_w_cm = min(14.0, bw / page_w * 16.0)
                                img_h_cm = img_w_cm * bh / bw
                                run.add_picture(tmp, width=Cm(img_w_cm), height=Cm(img_h_cm))
                            except Exception:
                                pass
                            # 更新 block.content 为实际图片路径（对齐 save_to_json 行为）
                            block.content = os.path.join("imgs", fname)
                    prev_y_max = max(prev_y_max, y2)
                    continue

                # ── 表格块 ──
                if label == "table" and content:
                    try:
                        _html_table_to_docx(doc, content, font_size=9)
                    except Exception:
                        # 解析失败时回退为纯文本
                        p = doc.add_paragraph()
                        p.paragraph_format.left_indent = left_margin
                        p.paragraph_format.space_before = Pt(space_before_pt)
                        run = p.add_run("[表格]")
                        run.font.size = Pt(9)
                    prev_y_max = max(prev_y_max, y2)
                    continue

                # ── 公式块 ──
                if label == "formula" and content:
                    p = doc.add_paragraph(f"$${content}$$")
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_before = Pt(space_before_pt)
                    prev_y_max = max(prev_y_max, y2)
                    continue

                # ── 文本块 ──
                if not content:
                    prev_y_max = max(prev_y_max, y2)
                    continue

                fs = _est_font_size(block)

                if label in DOC_TITLE_LABELS:
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_before = Pt(max(12, space_before_pt))
                    run = p.add_run(content.strip())
                    run.bold = True
                    run.font.size = fs
                elif label in PARAGRAPH_TITLE_LABELS:
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = left_margin
                    p.paragraph_format.space_before = Pt(max(8, space_before_pt))
                    run = p.add_run(content.strip())
                    run.bold = True
                    run.font.size = fs
                else:
                    # 正文：按段落分行（用 content 中的 \n 分隔）
                    paragraphs = content.strip().split("\n")
                    for pi, para_text in enumerate(paragraphs):
                        para_text = para_text.strip()
                        if not para_text:
                            continue
                        p = doc.add_paragraph()
                        p.paragraph_format.left_indent = left_margin
                        if pi == 0:
                            p.paragraph_format.space_before = Pt(space_before_pt)
                        else:
                            p.paragraph_format.space_before = Pt(2)
                        run = p.add_run(para_text)
                        run.font.size = fs
                        # 首行缩进（中文段落习惯）
                        if label not in HEADER_LABELS | FOOTER_LABELS:
                            p.paragraph_format.first_line_indent = Pt(fs.pt * 2)

                prev_y_max = max(prev_y_max, y2)

            # 每行结束后，同行各块共用 max y
            if line_blocks:
                prev_y_max = max(prev_y_max, max(b.bbox[3] for b in line_blocks))

        # ── 保存 ──
        basename = os.path.basename(self._data.get("input_path") or "result")
        name, _ = os.path.splitext(basename)
        out_file = os.path.join(save_path, f"{name}.docx")
        doc.save(out_file)
        return out_file


def _json_default(obj):
    """JSON 序列化兜底：numpy 类型 → Python 内建类型"""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, LayoutBlock):
        return obj.to_dict()
    return str(obj)


# ═══════════════════════════════════════════════════════════════
#  HTML 表格 → python-docx 原生表格
# ═══════════════════════════════════════════════════════════════

def _html_table_to_docx(doc: "Document", html_str: str,
                         font_size: int = 9, left_margin=None):
    """解析 HTML 表格字符串并创建为 python-docx 原生 ``Table``。

    返回值:
        ``docx.table.Table | None`` — 创建成功返回表格对象，失败返回 None。
    """
    from html.parser import HTMLParser
    from docx.shared import Pt
    from docx.oxml.ns import qn

    # ── 解析 HTML 表格 ──
    class _TableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows = []          # [[cell_text, ...], ...]
            self.current_row = []
            self.current_cell = []
            self.in_cell = False

        def handle_starttag(self, tag, attrs):
            if tag in ("td", "th"):
                self.in_cell = True
                self.current_cell = []

        def handle_endtag(self, tag):
            if tag in ("td", "th"):
                self.in_cell = False
                self.current_row.append("".join(self.current_cell))
            elif tag == "tr":
                if self.current_row:
                    self.rows.append(self.current_row)
                self.current_row = []

        def handle_data(self, data):
            if self.in_cell:
                self.current_cell.append(data.strip())

    parser = _TableParser()
    try:
        parser.feed(html_str)
    except Exception:
        return None

    rows = parser.rows
    if not rows:
        return None

    # 计算最大列数
    max_cols = max(len(r) for r in rows) if rows else 0
    if max_cols == 0:
        return None

    # ── 创建 docx 表格 ──
    table = doc.add_table(rows=len(rows), cols=max_cols)
    # 「Table Grid」样式提供内外边框
    try:
        table.style = "Table Grid"
    except KeyError:
        pass

    for i, row_data in enumerate(rows):
        for j, cell_text in enumerate(row_data):
            if j < max_cols:
                cell = table.cell(i, j)
                cell.text = cell_text
                # 设置单元格字体大小
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_before = Pt(1)
                    paragraph.paragraph_format.space_after = Pt(1)
                    for run in paragraph.runs:
                        run.font.size = Pt(font_size)

    # ── 添加段后空段 ──
    doc.add_paragraph()

    return table


# ═══════════════════════════════════════════════════════════════
#  主产线
# ═══════════════════════════════════════════════════════════════

class PPStructureV3:
    """PP-StructureV3 文档解析产线（纯 ONNX Runtime 实现）。

    完整对齐 ``paddleocr.PPStructureV3`` 的 API，全程使用 onnxruntime，
    不依赖 PaddlePaddle / PaddleX。

    Args:
        layout_detection_model_dir: 版面检测模型目录
        doc_orientation_classify_model_dir: 文档方向分类模型目录
        doc_unwarping_model_dir: 文档矫正模型目录
        text_detection_model_dir: 文本检测模型目录
        text_recognition_model_dir: 文本识别模型目录
        table_structure_recognition_model_dir: 表格结构识别模型目录
        seal_text_detection_model_dir: 印章检测模型目录
        use_doc_orientation_classify: 启用文档方向分类
        use_doc_unwarping: 启用文档矫正
        use_textline_orientation: 启用文本行方向分类
        use_seal_recognition: 启用印章识别
        use_table_recognition: 启用表格识别
        use_formula_recognition: 启用公式识别（暂不支持，保留接口）
        use_chart_recognition: 启用图表识别（暂不支持）
        use_region_detection: 启用区域检测
        format_block_content: 是否格式化块内容
        markdown_ignore_labels: markdown 忽略的标签列表
        layout_threshold: 版面检测置信度阈值
        text_det_thresh / text_det_box_thresh / text_det_unclip_ratio: 文本检测参数
        text_rec_score_thresh: 文本识别置信度阈值
        use_gpu: 使用 GPU
        verbose: 打印加载信息

    Example::

        pipeline = PPStructureV3(engine="onnxruntime", use_formula_recognition=False)
        output = pipeline.predict("./xxx.png")
        for res in output:
            res.print()
            res.save_to_json(save_path="output")
            res.save_to_markdown(save_path="output")
            res.save_to_word(save_path="output")
    """

    def __init__(
        self,
        # ── 模型目录 ──
        layout_detection_model_name: Optional[str] = None,
        layout_detection_model_dir: Optional[str] = None,
        chart_recognition_model_name: Optional[str] = None,
        chart_recognition_model_dir: Optional[str] = None,
        chart_recognition_batch_size: Optional[int] = None,
        region_detection_model_name: Optional[str] = None,
        region_detection_model_dir: Optional[str] = None,
        doc_orientation_classify_model_name: Optional[str] = None,
        doc_orientation_classify_model_dir: Optional[str] = None,
        doc_unwarping_model_name: Optional[str] = None,
        doc_unwarping_model_dir: Optional[str] = None,
        text_detection_model_name: Optional[str] = None,
        text_detection_model_dir: Optional[str] = None,
        textline_orientation_model_name: Optional[str] = None,
        textline_orientation_model_dir: Optional[str] = None,
        textline_orientation_batch_size: Optional[int] = None,
        text_recognition_model_name: Optional[str] = None,
        text_recognition_model_dir: Optional[str] = None,
        text_recognition_batch_size: Optional[int] = None,
        table_classification_model_name: Optional[str] = None,
        table_classification_model_dir: Optional[str] = None,
        wired_table_structure_recognition_model_name: Optional[str] = None,
        wired_table_structure_recognition_model_dir: Optional[str] = None,
        wireless_table_structure_recognition_model_name: Optional[str] = None,
        wireless_table_structure_recognition_model_dir: Optional[str] = None,
        wired_table_cells_detection_model_name: Optional[str] = None,
        wired_table_cells_detection_model_dir: Optional[str] = None,
        wireless_table_cells_detection_model_name: Optional[str] = None,
        wireless_table_cells_detection_model_dir: Optional[str] = None,
        table_orientation_classify_model_name: Optional[str] = None,
        table_orientation_classify_model_dir: Optional[str] = None,
        # Legacy single-table-model aliases retained for existing callers.
        table_structure_recognition_model_name: Optional[str] = None,
        table_structure_recognition_model_dir: Optional[str] = None,
        seal_text_detection_model_name: Optional[str] = None,
        seal_text_detection_model_dir: Optional[str] = None,
        seal_text_recognition_model_name: Optional[str] = None,
        seal_text_recognition_model_dir: Optional[str] = None,
        seal_text_recognition_batch_size: Optional[int] = None,
        formula_recognition_model_name: Optional[str] = None,
        formula_recognition_model_dir: Optional[str] = None,
        formula_recognition_batch_size: Optional[int] = None,
        # ── 开关 ──
        use_doc_orientation_classify: Optional[bool] = None,
        use_doc_unwarping: Optional[bool] = None,
        use_textline_orientation: Optional[bool] = None,
        use_seal_recognition: Optional[bool] = None,
        use_table_recognition: Optional[bool] = None,
        use_formula_recognition: Optional[bool] = None,
        use_chart_recognition: Optional[bool] = None,
        use_region_detection: Optional[bool] = None,
        format_block_content: Optional[bool] = None,
        markdown_ignore_labels: Optional[List[str]] = None,
        # ── 版面检测参数 ──
        layout_threshold: Optional[Union[float, Dict[int, float]]] = None,
        layout_nms: Optional[bool] = None,
        layout_unclip_ratio: Optional[Union[float, List[float], Dict[int, Any]]] = None,
        layout_merge_bboxes_mode: Optional[Union[str, Dict[int, str]]] = None,
        # ── 文本检测参数 ──
        text_det_limit_side_len: Optional[int] = None,
        text_det_limit_type: Optional[str] = None,
        text_det_thresh: Optional[float] = None,
        text_det_box_thresh: Optional[float] = None,
        text_det_unclip_ratio: Optional[float] = None,
        text_rec_score_thresh: Optional[float] = None,
        # ── 印章检测参数 ──
        seal_det_limit_side_len: Optional[int] = None,
        seal_det_limit_type: Optional[str] = None,
        seal_det_thresh: Optional[float] = None,
        seal_det_box_thresh: Optional[float] = None,
        seal_det_unclip_ratio: Optional[float] = None,
        seal_rec_score_thresh: Optional[float] = None,
        # ── 通用 ──
        engine: str = "onnxruntime",  # 接口兼容参数（本项目恒为 onnxruntime）
        lang: Optional[str] = None,
        ocr_version: Optional[str] = None,
        use_gpu: bool = True,
        verbose: bool = True,
        **kwargs,
    ):
        device = kwargs.pop("device", None)
        providers = resolve_providers(device, use_gpu)
        self._verbose = verbose

        # PP-StructureV3 keeps both preprocessing models available but disables
        # the outer document-preprocessor pipeline by default.
        self._use_doc_preprocessor = (
            use_doc_orientation_classify is True or use_doc_unwarping is True
        )
        self._use_doc_orientation = (
            True
            if use_doc_orientation_classify is None
            else bool(use_doc_orientation_classify)
        )
        self._use_doc_unwarping = (
            True if use_doc_unwarping is None else bool(use_doc_unwarping)
        )
        self._use_textline_orientation = use_textline_orientation if use_textline_orientation is not None else True
        self._use_seal_recognition = use_seal_recognition if use_seal_recognition is not None else False
        self._use_table_recognition = use_table_recognition if use_table_recognition is not None else True
        self._use_formula_recognition = use_formula_recognition if use_formula_recognition is not None else True
        self._use_chart_recognition = use_chart_recognition if use_chart_recognition is not None else False
        self._use_region_detection = use_region_detection if use_region_detection is not None else True
        self._format_block_content = format_block_content if format_block_content is not None else False
        self._markdown_ignore_labels = markdown_ignore_labels if markdown_ignore_labels is not None else list(
            DEFAULT_MARKDOWN_IGNORE_LABELS
        )

        # ── 保存文本检测/识别参数 ──
        self._text_det_thresh = text_det_thresh
        self._text_det_box_thresh = text_det_box_thresh
        self._text_det_unclip_ratio = text_det_unclip_ratio
        self._text_det_limit_side_len = (
            736 if text_det_limit_side_len is None else int(text_det_limit_side_len)
        )
        self._text_det_limit_type = text_det_limit_type or "min"
        self._text_rec_score_thresh = text_rec_score_thresh if text_rec_score_thresh is not None else 0.0
        self._layout_threshold = (
            dict(DEFAULT_LAYOUT_THRESHOLD)
            if layout_threshold is None
            else layout_threshold
        )
        self._layout_nms = True if layout_nms is None else bool(layout_nms)
        self._layout_unclip_ratio = (
            [1.0, 1.0] if layout_unclip_ratio is None else layout_unclip_ratio
        )
        self._layout_merge_bboxes_mode = (
            dict(DEFAULT_LAYOUT_MERGE_MODE)
            if layout_merge_bboxes_mode is None
            else layout_merge_bboxes_mode
        )
        self._seal_det_limit_side_len = (
            736 if seal_det_limit_side_len is None else int(seal_det_limit_side_len)
        )
        self._seal_det_limit_type = seal_det_limit_type or "min"
        self._seal_det_thresh = 0.2 if seal_det_thresh is None else seal_det_thresh
        self._seal_det_box_thresh = (
            0.6 if seal_det_box_thresh is None else seal_det_box_thresh
        )
        self._seal_det_unclip_ratio = (
            0.5 if seal_det_unclip_ratio is None else seal_det_unclip_ratio
        )
        self._seal_rec_score_thresh = (
            0.0 if seal_rec_score_thresh is None else seal_rec_score_thresh
        )

        # ── 初始化子模块 ──
        self._init_doc_preprocessor(
            doc_orientation_classify_model_name,
            doc_orientation_classify_model_dir,
            doc_unwarping_model_name,
            doc_unwarping_model_dir,
            verbose,
            providers,
        )
        self._init_layout_detection(
            layout_detection_model_name,
            layout_detection_model_dir,
            verbose,
            providers,
        )
        self._init_region_detection(
            region_detection_model_name,
            region_detection_model_dir,
            verbose,
            providers,
        )
        self._init_ocr(
            text_detection_model_name,
            text_detection_model_dir,
            text_recognition_model_name,
            text_recognition_model_dir,
            textline_orientation_model_name,
            textline_orientation_model_dir,
            text_recognition_batch_size,
            lang,
            ocr_version,
            use_gpu,
            verbose,
        )
        table_model_dir = (
            wired_table_structure_recognition_model_dir
            or table_structure_recognition_model_dir
        )
        table_model_name = (
            wired_table_structure_recognition_model_name
            or table_structure_recognition_model_name
        )
        if not table_model_dir and table_model_name:
            table_model_dir = os.path.join(
                PROJECT_ROOT, "models", table_model_name
            )
        self._init_table_recognition(table_model_dir, verbose, providers)
        if self._use_seal_recognition:
            self._init_seal_recognition(
                seal_text_detection_model_dir,
                seal_text_detection_model_name,
                seal_text_recognition_model_dir,
                seal_text_recognition_model_name,
                verbose,
                providers,
            )

        if self._use_formula_recognition and verbose:
            logger.warning(
                "[PPStructureV3] 已对齐公式识别开关默认值；当前模型集未包含 "
                "PP-FormulaNet，formula_res_list 将保持为空。"
            )

        if verbose:
            modules = ["LayoutDetection", "OCR(Det+Rec)"]
            if self._doc_orientation_classifier: modules.append("DocOrient")
            if self._doc_unwarper: modules.append("DocUnwarp")
            if self._use_textline_orientation: modules.append("TextLineOrient")
            if self._table_recognizer: modules.append("TableRec")
            if self._use_seal_recognition and getattr(self, "_seal_recognizer", None):
                modules.append("SealRec")
            logger.info("[PPStructureV3] 就绪: %s (provider=%s)", " → ".join(modules), providers[0])

    # ═══════════════════════════════════════════════════════════════
    #  初始化子方法
    # ═══════════════════════════════════════════════════════════════

    def _init_doc_preprocessor(
        self,
        ori_name,
        ori_dir,
        unwarp_name,
        unwarp_dir,
        verbose,
        providers,
    ):
        self._doc_orientation_classifier: Optional[TextClassifier] = None
        self._doc_unwarper: Optional[DocUnwarper] = None
        if self._use_doc_orientation:
            try:
                self._doc_orientation_classifier = TextClassifier(
                    model_path=_standalone_model_path(
                        ori_dir, ori_name, "PP-LCNet_x1_0_doc_ori"
                    ),
                    verbose=verbose, providers=providers,
                )
            except Exception as e:
                logger.warning("[PPStructureV3] 文档方向分类器加载失败: %s", e)
        if self._use_doc_unwarping:
            try:
                self._doc_unwarper = DocUnwarper(
                    model_path=_standalone_model_path(
                        unwarp_dir, unwarp_name, "UVDoc"
                    ),
                    verbose=verbose, providers=providers,
                )
            except Exception as e:
                logger.warning("[PPStructureV3] 文档矫正器加载失败: %s", e)

    def _init_layout_detection(self, model_name, model_dir, verbose, providers):
        # 默认优先使用 PP-DocLayout_plus-L（对齐 paddlex 默认版面检测模型），
        # 找不到则依次尝试 PP-DocLayoutV3 / PP-DocLayout-L / PicoDet-L_layout_17cls
        if not model_dir and not model_name:
            for name in ("PP-DocLayout_plus-L", "PP-DocLayoutV3", "PP-DocLayout-L", "PicoDet-L_layout_17cls"):
                candidate = os.path.join(PROJECT_ROOT, "models", name)
                if os.path.isfile(os.path.join(candidate, "inference.onnx")):
                    model_dir = candidate
                    break
        self._layout_detector = LayoutDetection(
            model_dir=model_dir or "",
            model_name=model_name or "",
            threshold=self._layout_threshold,
            layout_nms=self._layout_nms,
            layout_unclip_ratio=self._layout_unclip_ratio,
            layout_merge_bboxes_mode=self._layout_merge_bboxes_mode,
            verbose=verbose, providers=providers,
        )

    def _init_region_detection(self, model_name, model_dir, verbose, providers):
        self._region_detector: Optional[LayoutDetection] = None
        if not self._use_region_detection:
            return
        if not model_dir and not model_name:
            model_dir = os.path.join(PROJECT_ROOT, "models", "PP-DocBlockLayout")
        try:
            self._region_detector = LayoutDetection(
                model_name=model_name or "",
                model_dir=model_dir,
                threshold=0.5,
                layout_nms=True,
                layout_merge_bboxes_mode="small",
                verbose=verbose,
                providers=providers,
            )
        except Exception as exc:
            logger.warning("[PPStructureV3] 区域检测器加载失败: %s", exc)

    def _init_ocr(
        self,
        det_name,
        det_dir,
        rec_name,
        rec_dir,
        line_name,
        line_dir,
        rec_batch_size,
        lang,
        ocr_version,
        use_gpu,
        verbose,
    ):
        det_thresh = self._text_det_thresh if self._text_det_thresh is not None else 0.3
        det_box_thresh = self._text_det_box_thresh if self._text_det_box_thresh is not None else 0.6
        det_unclip = self._text_det_unclip_ratio if self._text_det_unclip_ratio is not None else 1.5
        if (
            det_name is None
            and rec_name is None
            and lang is None
            and ocr_version is None
            and (not det_dir or not rec_dir)
        ):
            default_paths = _default_paths()
            det_dir = det_dir or os.path.dirname(default_paths["det_onnx"])
            rec_dir = rec_dir or os.path.dirname(default_paths["rec_onnx"])
        self._ocr_pipeline = PaddleOCR(
            text_detection_model_name=det_name,
            text_detection_model_dir=det_dir,
            text_recognition_model_name=rec_name,
            text_recognition_model_dir=rec_dir,
            textline_orientation_model_name=line_name,
            textline_orientation_model_dir=line_dir,
            text_recognition_batch_size=rec_batch_size or 8,
            lang=lang,
            ocr_version=ocr_version,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=self._use_textline_orientation,
            text_det_limit_side_len=self._text_det_limit_side_len,
            text_det_limit_type=self._text_det_limit_type,
            text_det_thresh=det_thresh,
            text_det_box_thresh=det_box_thresh,
            text_det_unclip_ratio=det_unclip,
            text_rec_score_thresh=self._text_rec_score_thresh,
            use_gpu=use_gpu,
            verbose=verbose,
        )
        self._text_detector = self._ocr_pipeline.detector
        self._text_recognizer = self._ocr_pipeline.recognizer
        self._textline_classifier = self._ocr_pipeline._textline_classifier

    def _init_table_recognition(self, model_dir, verbose, providers):
        self._table_recognizer: Optional[TablePipeline] = None
        if self._use_table_recognition:
            try:
                # 使用 TablePipeline（结构识别 + 单元格检测 + reprocessing 修正）
                self._table_recognizer = TablePipeline(
                    model_dir=model_dir or "",
                    verbose=verbose,
                    providers=providers,
                )
            except Exception as e:
                logger.warning("[PPStructureV3] 表格识别器加载失败: %s", e)

    def _init_seal_recognition(
        self,
        det_model_dir,
        det_model_name,
        rec_model_dir,
        rec_model_name,
        verbose,
        providers,
    ):
        self._seal_recognizer: Optional[SealRecognition] = None
        try:
            # 复用 OCR 识别模型目录给印章识别
            if (
                not rec_model_dir
                and not rec_model_name
                and hasattr(self._text_recognizer, "_model_path")
            ):
                rec_model_dir = os.path.dirname(getattr(self._text_recognizer, "_model_path", ""))
            self._seal_recognizer = SealRecognition(
                det_model_path=os.path.join(det_model_dir, "inference.onnx") if det_model_dir else "",
                seal_text_detection_model_name=det_model_name,
                rec_model_dir=rec_model_dir,
                text_recognition_model_name=rec_model_name,
                seal_det_limit_side_len=self._seal_det_limit_side_len,
                seal_det_limit_type=self._seal_det_limit_type,
                seal_det_thresh=self._seal_det_thresh,
                seal_det_box_thresh=self._seal_det_box_thresh,
                seal_det_unclip_ratio=self._seal_det_unclip_ratio,
                seal_rec_score_thresh=self._seal_rec_score_thresh,
                verbose=verbose, providers=providers,
            )
        except Exception as e:
            logger.warning("[PPStructureV3] 印章识别器加载失败: %s", e)

    # ═══════════════════════════════════════════════════════════════
    #  predict 主流程
    # ═══════════════════════════════════════════════════════════════

    def predict(
        self,
        input: Union[str, np.ndarray, List[Union[str, np.ndarray]]],
        *,
        use_doc_orientation_classify: Optional[bool] = None,
        use_doc_unwarping: Optional[bool] = None,
        use_textline_orientation: Optional[bool] = None,
        use_seal_recognition: Optional[bool] = None,
        use_table_recognition: Optional[bool] = None,
        use_formula_recognition: Optional[bool] = None,
        use_chart_recognition: Optional[bool] = None,
        use_region_detection: Optional[bool] = None,
        format_block_content: Optional[bool] = None,
        layout_threshold=None,
        layout_nms=None,
        layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None,
        text_det_limit_side_len=None,
        text_det_limit_type=None,
        text_det_thresh=None,
        text_det_box_thresh=None,
        text_det_unclip_ratio=None,
        text_rec_score_thresh=None,
        seal_det_limit_side_len=None,
        seal_det_limit_type=None,
        seal_det_thresh=None,
        seal_det_box_thresh=None,
        seal_det_unclip_ratio=None,
        seal_rec_score_thresh=None,
        use_wired_table_cells_trans_to_html=False,
        use_wireless_table_cells_trans_to_html=False,
        use_table_orientation_classify=True,
        use_ocr_results_with_table_cells=True,
        use_e2e_wired_table_rec_model=False,
        use_e2e_wireless_table_rec_model=True,
        markdown_ignore_labels=None,
        **kwargs,
    ) -> List[StructureResult]:
        """对输入图片执行文档解析。

        Args:
            input: 图片路径 / numpy 数组 / 列表
            use_*: 运行时覆盖开关（None 表示用构造时设置）

        Returns:
            List[StructureResult]，每个元素对应一张图片
        """
        return list(
            self.predict_iter(
                input,
                use_doc_orientation_classify=use_doc_orientation_classify,
                use_doc_unwarping=use_doc_unwarping,
                use_textline_orientation=use_textline_orientation,
                use_seal_recognition=use_seal_recognition,
                use_table_recognition=use_table_recognition,
                use_formula_recognition=use_formula_recognition,
                use_chart_recognition=use_chart_recognition,
                use_region_detection=use_region_detection,
                format_block_content=format_block_content,
                layout_threshold=layout_threshold,
                layout_nms=layout_nms,
                layout_unclip_ratio=layout_unclip_ratio,
                layout_merge_bboxes_mode=layout_merge_bboxes_mode,
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_limit_type=text_det_limit_type,
                text_det_thresh=text_det_thresh,
                text_det_box_thresh=text_det_box_thresh,
                text_det_unclip_ratio=text_det_unclip_ratio,
                text_rec_score_thresh=text_rec_score_thresh,
                seal_det_limit_side_len=seal_det_limit_side_len,
                seal_det_limit_type=seal_det_limit_type,
                seal_det_thresh=seal_det_thresh,
                seal_det_box_thresh=seal_det_box_thresh,
                seal_det_unclip_ratio=seal_det_unclip_ratio,
                seal_rec_score_thresh=seal_rec_score_thresh,
                use_wired_table_cells_trans_to_html=use_wired_table_cells_trans_to_html,
                use_wireless_table_cells_trans_to_html=use_wireless_table_cells_trans_to_html,
                use_table_orientation_classify=use_table_orientation_classify,
                use_ocr_results_with_table_cells=use_ocr_results_with_table_cells,
                use_e2e_wired_table_rec_model=use_e2e_wired_table_rec_model,
                use_e2e_wireless_table_rec_model=use_e2e_wireless_table_rec_model,
                markdown_ignore_labels=markdown_ignore_labels,
                **kwargs,
            )
        )

    def predict_iter(
        self,
        input,
        *,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        use_textline_orientation=None,
        use_seal_recognition=None,
        use_table_recognition=None,
        use_formula_recognition=None,
        use_chart_recognition=None,
        use_region_detection=None,
        format_block_content=None,
        layout_threshold=None,
        layout_nms=None,
        layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None,
        text_det_limit_side_len=None,
        text_det_limit_type=None,
        text_det_thresh=None,
        text_det_box_thresh=None,
        text_det_unclip_ratio=None,
        text_rec_score_thresh=None,
        seal_det_limit_side_len=None,
        seal_det_limit_type=None,
        seal_det_thresh=None,
        seal_det_box_thresh=None,
        seal_det_unclip_ratio=None,
        seal_rec_score_thresh=None,
        use_wired_table_cells_trans_to_html=False,
        use_wireless_table_cells_trans_to_html=False,
        use_table_orientation_classify=True,
        use_ocr_results_with_table_cells=True,
        use_e2e_wired_table_rec_model=False,
        use_e2e_wireless_table_rec_model=True,
        markdown_ignore_labels=None,
        **kwargs,
    ):
        """迭代式 predict（对齐 paddlex predict_iter 生成器接口）"""
        options = {
            "use_doc_orientation_classify": use_doc_orientation_classify,
            "use_doc_unwarping": use_doc_unwarping,
            "use_textline_orientation": use_textline_orientation,
            "use_seal_recognition": use_seal_recognition,
            "use_table_recognition": use_table_recognition,
            "use_formula_recognition": use_formula_recognition,
            "use_chart_recognition": use_chart_recognition,
            "use_region_detection": use_region_detection,
            "format_block_content": format_block_content,
            "layout_threshold": layout_threshold,
            "layout_nms": layout_nms,
            "layout_unclip_ratio": layout_unclip_ratio,
            "layout_merge_bboxes_mode": layout_merge_bboxes_mode,
            "text_det_limit_side_len": text_det_limit_side_len,
            "text_det_limit_type": text_det_limit_type,
            "text_det_thresh": text_det_thresh,
            "text_det_box_thresh": text_det_box_thresh,
            "text_det_unclip_ratio": text_det_unclip_ratio,
            "text_rec_score_thresh": text_rec_score_thresh,
            "seal_det_limit_side_len": seal_det_limit_side_len,
            "seal_det_limit_type": seal_det_limit_type,
            "seal_det_thresh": seal_det_thresh,
            "seal_det_box_thresh": seal_det_box_thresh,
            "seal_det_unclip_ratio": seal_det_unclip_ratio,
            "seal_rec_score_thresh": seal_rec_score_thresh,
            "use_wired_table_cells_trans_to_html": use_wired_table_cells_trans_to_html,
            "use_wireless_table_cells_trans_to_html": use_wireless_table_cells_trans_to_html,
            "use_table_orientation_classify": use_table_orientation_classify,
            "use_ocr_results_with_table_cells": use_ocr_results_with_table_cells,
            "use_e2e_wired_table_rec_model": use_e2e_wired_table_rec_model,
            "use_e2e_wireless_table_rec_model": use_e2e_wireless_table_rec_model,
            "markdown_ignore_labels": markdown_ignore_labels,
            **kwargs,
        }
        for item in iter_input_items(input):
            yield self._predict_single(item, **options)

    __call__ = predict_iter

    @staticmethod
    def concatenate_markdown_pages(markdown_list: list) -> str:
        """跨页合并 Markdown（对齐 paddlex concatenate_markdown_pages）。

        接收多页的 ``to_markdown()`` 返回字典列表，
        根据段落延续标志智能拼接：段落未结束时跨页直接拼接中文 /
        加空格拼接英文，段落结束时分页则用空行分隔。

        Args:
            markdown_list: ``[{"markdown_texts": str, "page_continuation_flags": [bool,bool]}, ...]``
                           由 ``StructureResult.to_markdown()`` 返回

        Returns:
            合并后的完整 markdown 字符串

        Example::

            results = pipeline.predict("document.pdf")  # 多页
            md_pages = [r.to_markdown() for r in results]
            full_md = PPStructureV3.concatenate_markdown_pages(md_pages)
        """
        markdown_texts = ""
        previous_paragraph_ended = True  # 上一页末尾是否完结

        for res in markdown_list:
            flags = res.get("page_continuation_flags", [True, True])
            first_is_new_para = flags[0]
            last_ends_para = flags[1]
            page_md = res.get("markdown_texts", "")

            # 是否需要在当前页前加分隔符
            if not first_is_new_para and not previous_paragraph_ended:
                # 上一页未完结 + 当前页不是新段落 → 直接拼接（跨页延续）
                last_ch = markdown_texts[-1] if markdown_texts else ""
                first_ch = page_md[0] if page_md else ""

                last_is_cjk = re.match(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]", last_ch) if last_ch else False
                first_is_cjk = re.match(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]", first_ch) if first_ch else False

                if not (last_is_cjk or first_is_cjk):
                    markdown_texts += " " + page_md  # 非 CJK → 加空格（如英文词间）
                else:
                    markdown_texts += page_md  # CJK → 直接拼接
            else:
                markdown_texts += "\n\n" + page_md

            previous_paragraph_ended = last_ends_para

        return markdown_texts.strip() + "\n"

    def _predict_single(self, inp: InputItem, **kwargs) -> StructureResult:
        """单图解析（对齐 paddlex _LayoutParsingPipelineV2.predict 单图流程）"""
        input_path = inp.input_path
        img = inp.image.copy()

        orientation_arg = kwargs.get("use_doc_orientation_classify")
        unwarping_arg = kwargs.get("use_doc_unwarping")
        if orientation_arg is None and unwarping_arg is None:
            use_doc_preprocessor = self._use_doc_preprocessor
        else:
            use_doc_preprocessor = (
                orientation_arg is True or unwarping_arg is True
            )
        use_doc_orientation = (
            self._use_doc_orientation
            if orientation_arg is None
            else bool(orientation_arg)
        )
        use_doc_unwarping = (
            self._use_doc_unwarping
            if unwarping_arg is None
            else bool(unwarping_arg)
        )
        use_textline_orientation = (
            self._use_textline_orientation
            if kwargs.get("use_textline_orientation") is None
            else bool(kwargs["use_textline_orientation"])
        )
        use_table_recognition = (
            self._use_table_recognition
            if kwargs.get("use_table_recognition") is None
            else bool(kwargs["use_table_recognition"])
        )
        use_seal_recognition = (
            self._use_seal_recognition
            if kwargs.get("use_seal_recognition") is None
            else bool(kwargs["use_seal_recognition"])
        )
        use_formula_recognition = (
            self._use_formula_recognition
            if kwargs.get("use_formula_recognition") is None
            else bool(kwargs["use_formula_recognition"])
        )
        use_chart_recognition = (
            self._use_chart_recognition
            if kwargs.get("use_chart_recognition") is None
            else bool(kwargs["use_chart_recognition"])
        )
        use_region_detection = (
            self._use_region_detection
            if kwargs.get("use_region_detection") is None
            else bool(kwargs["use_region_detection"])
        )
        format_block_content = (
            self._format_block_content
            if kwargs.get("format_block_content") is None
            else bool(kwargs["format_block_content"])
        )
        markdown_ignore_labels = (
            self._markdown_ignore_labels
            if kwargs.get("markdown_ignore_labels") is None
            else list(kwargs["markdown_ignore_labels"])
        )

        # 2. 文档预处理（方向分类 + 矫正）
        input_img = img
        if use_doc_preprocessor:
            if use_doc_orientation:
                if self._doc_orientation_classifier is None:
                    raise ValueError("文档方向分类模型未初始化")
                angle_label, _ = self._doc_orientation_classifier.classify(img)
                angle = int(angle_label)
                img = DocumentPreprocessor._rotate_by_angle(img, angle)
                rot_img = img
            else:
                angle = -1
                rot_img = img
            if use_doc_unwarping:
                if self._doc_unwarper is None:
                    raise ValueError("文档去畸变模型未初始化")
                img = self._doc_unwarper.predict(img)
            doc_preprocessor_res = DocPreprocessorResult(
                {
                    "input_path": input_path,
                    "page_index": inp.page_index,
                    "input_img": input_img,
                    "model_settings": {
                        "use_doc_orientation_classify": use_doc_orientation,
                        "use_doc_unwarping": use_doc_unwarping,
                    },
                    "angle": angle,
                    "rot_img": rot_img,
                    "output_img": img,
                }
            )
        else:
            doc_preprocessor_res = {"output_img": img}

        h, w = img.shape[:2]

        # 3. 版面检测
        layout_boxes = self._layout_detector.detect(
            img,
            threshold=(
                self._layout_threshold
                if kwargs.get("layout_threshold") is None
                else kwargs["layout_threshold"]
            ),
            layout_nms=(
                self._layout_nms
                if kwargs.get("layout_nms") is None
                else kwargs["layout_nms"]
            ),
            layout_unclip_ratio=(
                self._layout_unclip_ratio
                if kwargs.get("layout_unclip_ratio") is None
                else kwargs["layout_unclip_ratio"]
            ),
            layout_merge_bboxes_mode=(
                self._layout_merge_bboxes_mode
                if kwargs.get("layout_merge_bboxes_mode") is None
                else kwargs["layout_merge_bboxes_mode"]
            ),
        )
        # layout_boxes: [{"bbox": [x1,y1,x2,y2], "label": str, "score": float}, ...]
        # 转成 paddlex layout_det_res["boxes"] 格式
        layout_det_res = {
            "input_path": None, "page_index": None,
            "boxes": [
                {
                    "cls_id": b.get("cls_id", 0),
                    "label": b["label"],
                    "score": b["score"],
                    "coordinate": list(b["bbox"]),
                    **({"order": b["order"]} if "order" in b else {}),
                }
                for b in layout_boxes
            ],
        }

        # 4. 整页 OCR
        overall_ocr_res = self._run_ocr(
            img,
            use_textline_orientation=use_textline_orientation,
            text_det_limit_side_len=kwargs.get("text_det_limit_side_len"),
            text_det_limit_type=kwargs.get("text_det_limit_type"),
            text_det_thresh=kwargs.get("text_det_thresh"),
            text_det_box_thresh=kwargs.get("text_det_box_thresh"),
            text_det_unclip_ratio=kwargs.get("text_det_unclip_ratio"),
            text_rec_score_thresh=kwargs.get("text_rec_score_thresh"),
        )

        region_det_res = None
        if use_region_detection:
            if self._region_detector is None:
                raise ValueError("区域检测模型未初始化")
            region_boxes = self._region_detector.detect(
                img,
                layout_nms=True,
                layout_merge_bboxes_mode="small",
            )
            region_det_res = {
                "input_path": None,
                "page_index": None,
                "boxes": region_boxes,
            }

        # 5. 按版面块路由处理
        table_res_list = []
        seal_res_list = []
        if use_table_recognition and self._table_recognizer is not None:
            table_res_list = self._process_tables(img, layout_boxes, overall_ocr_res)

        if use_seal_recognition and getattr(self, "_seal_recognizer", None) is not None:
            seal_res_list = self._process_seals(
                img,
                layout_boxes,
                seal_det_limit_side_len=kwargs.get("seal_det_limit_side_len"),
                seal_det_limit_type=kwargs.get("seal_det_limit_type"),
                seal_det_thresh=kwargs.get("seal_det_thresh"),
                seal_det_box_thresh=kwargs.get("seal_det_box_thresh"),
                seal_det_unclip_ratio=kwargs.get("seal_det_unclip_ratio"),
                seal_rec_score_thresh=kwargs.get("seal_rec_score_thresh"),
            )
        elif use_seal_recognition:
            raise ValueError("印章识别产线未初始化")

        # 6. 组装 parsing_res_list
        parsing_res_list = self._build_parsing_res_list(
            img, layout_boxes, overall_ocr_res, table_res_list, seal_res_list
        )

        # 7. 构造结果对象
        single_img_res = {
            "input_path": input_path,
            "page_index": inp.page_index,
            "page_count": inp.page_count,
            "width": w,
            "height": h,
            "doc_preprocessor_res": doc_preprocessor_res,
            "layout_det_res": layout_det_res,
            "region_det_res": region_det_res,
            "overall_ocr_res": overall_ocr_res,
            "table_res_list": table_res_list,
            "seal_res_list": seal_res_list,
            "formula_res_list": [],
            "parsing_res_list": parsing_res_list,
            "imgs_in_doc": [],
            "doc_preprocessor_image": img,
            "model_settings": {
                "use_doc_preprocessor": use_doc_preprocessor,
                "use_seal_recognition": use_seal_recognition,
                "use_table_recognition": use_table_recognition,
                "use_formula_recognition": use_formula_recognition,
                "use_chart_recognition": use_chart_recognition,
                "use_region_detection": use_region_detection,
                "format_block_content": format_block_content,
                "markdown_ignore_labels": list(markdown_ignore_labels),
            },
        }
        return StructureResult(single_img_res)

    # ═══════════════════════════════════════════════════════════════
    #  OCR 子流程
    # ═══════════════════════════════════════════════════════════════

    def _run_ocr(self, img: np.ndarray, **kwargs) -> dict:
        """Run the shared OCR workflow used by :class:`PaddleOCR`."""
        result = self._ocr_pipeline._predict_item(
            InputItem(img),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=kwargs.get("use_textline_orientation"),
            text_det_limit_side_len=kwargs.get("text_det_limit_side_len"),
            text_det_limit_type=kwargs.get("text_det_limit_type"),
            text_det_thresh=kwargs.get("text_det_thresh"),
            text_det_box_thresh=kwargs.get("text_det_box_thresh"),
            text_det_unclip_ratio=kwargs.get("text_det_unclip_ratio"),
            text_rec_score_thresh=kwargs.get("text_rec_score_thresh"),
            return_word_box=False,
        )
        return dict(result)

    def _empty_ocr_res(self, img: np.ndarray) -> dict:
        h, w = img.shape[:2]
        return {
            "input_path": None, "page_index": None,
            "model_settings": {"use_doc_preprocessor": False, "use_textline_orientation": self._use_textline_orientation},
            "dt_polys": [], "text_det_params": {}, "text_type": "general",
            "textline_orientation_angles": [], "text_rec_score_thresh": self._text_rec_score_thresh,
            "return_word_box": False, "rec_texts": [], "rec_scores": [], "rec_polys": [], "rec_boxes": [],
        }

    # ═══════════════════════════════════════════════════════════════
    #  表格 / 印章 处理
    # ═══════════════════════════════════════════════════════════════

    def _process_tables(self, img: np.ndarray, layout_boxes: list, overall_ocr_res: dict) -> list:
        """处理表格块（对齐 paddlex TableRecognition 子产线）

        核心流程：
        1. SLANet_plus 识别表格结构 → HTML + cell_bboxes (crop 坐标)
        2. 将 cell_bboxes 映射到全图坐标
        3. 用整页 OCR 结果匹配文字到单元格 → 填充 HTML
        """
        rec_boxes = overall_ocr_res.get("rec_boxes", [])
        rec_texts = overall_ocr_res.get("rec_texts", [])

        table_res_list = []
        for idx, box in enumerate(layout_boxes):
            if box["label"].lower() != "table":
                continue
            x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            try:
                result = self._table_recognizer.recognize(crop)
                html = result.get("html", "")
                cell_bboxes = result.get("cell_bboxes", [])

                # 将 cell bboxes 从 crop 坐标转换为全图坐标
                cell_bboxes_full = []
                for cb in cell_bboxes:
                    # 兼容两种格式：
                    #   8 值: [x1,y1,x2,y2,x3,y3,x4,y4]（TableStructureRecognition）
                    #   4 值: [x1,y1,x2,y2]（TablePipeline/CellDetection）
                    if len(cb) >= 8:
                        xs = [cb[0] + x1, cb[2] + x1, cb[4] + x1, cb[6] + x1]
                        ys = [cb[1] + y1, cb[3] + y1, cb[5] + y1, cb[7] + y1]
                    elif len(cb) == 4:
                        xs = [cb[0] + x1, cb[2] + x1]
                        ys = [cb[1] + y1, cb[3] + y1]
                    else:
                        continue
                    cell_bboxes_full.append([min(xs), min(ys), max(xs), max(ys)])

                # 匹配 OCR 文字到单元格
                if cell_bboxes_full and rec_boxes:
                    html = self._match_table_cells(
                        html, cell_bboxes_full, rec_boxes, rec_texts,
                        [x1, y1, x2, y2],
                    )

                table_res_list.append({
                    "table_region_id": idx,
                    "table_bbox": [x1, y1, x2, y2],
                    "pred_html": html,
                    "pred_text": self._html_table_to_text(html),
                    "structure_score": result.get("structure_score", 0.0),
                })
            except Exception as e:
                logger.warning("[PPStructureV3] 表格识别失败: %s", e)
        return table_res_list

    @staticmethod
    def _match_table_cells(
        html: str,
        cell_bboxes: list,
        rec_boxes: list,
        rec_texts: list,
        table_bbox: list,
    ) -> str:
        """匹配 OCR 文字到表格单元格，返回填充后的 HTML。

        对齐 PaddleOCR ``ppstructure/table/matcher.py`` 的 ``TableMatch`` 逻辑：
        1. 筛选落在表格区域内的 OCR 文本框
        2. 对每个 OCR 框，按 (1-IoU, distance) 找最优匹配单元格
        3. 同一单元格内的多行文字按阅读顺序拼接
        4. 将文字填入 HTML 的 ``<td>`` 标签
        """
        if not rec_boxes or not cell_bboxes:
            return html

        # 1. 筛选表格区域内的 OCR 文本框（IOU > 30% 或中心点在内）
        tx1, ty1, tx2, ty2 = table_bbox
        in_table_indices = []
        for i, rb in enumerate(rec_boxes):
            rx1, ry1, rx2, ry2 = rb
            # 交叠区域
            ox1 = max(tx1, rx1)
            oy1 = max(ty1, ry1)
            ox2 = min(tx2, rx2)
            oy2 = min(ty2, ry2)
            if ox2 > ox1 and oy2 > oy1:
                intersect = (ox2 - ox1) * (oy2 - oy1)
                area = max((rx2 - rx1) * (ry2 - ry1), 1)
                if intersect / area > 0.25:
                    in_table_indices.append(i)
                continue
            # 中心点是否在表格内
            cx = (rx1 + rx2) / 2.0
            cy = (ry1 + ry2) / 2.0
            if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
                in_table_indices.append(i)

        if not in_table_indices:
            return html

        # 2. 为每个 OCR 框匹配最佳单元格
        cell_matches: dict = {}  # cell_idx → [ocr_indices]

        for ocr_i in in_table_indices:
            rb = rec_boxes[ocr_i]
            best_cell = -1
            best_score = (1e9, 1e9)  # (1-IoU, distance)

            for cell_j, cb in enumerate(cell_bboxes):
                # IoU
                iou = PPStructureV3._compute_iou(rb, cb)
                # 距离
                dist = PPStructureV3._bbox_dist(rb, cb)
                score = (round(1.0 - iou, 4), round(dist, 1))
                if score < best_score:
                    best_score = score
                    best_cell = cell_j

            if best_cell >= 0:
                cell_matches.setdefault(best_cell, []).append(ocr_i)

        # 3. 每个单元格内按阅读顺序排序（从上到下、从左到右）
        for cell_idx in cell_matches:
            indices = cell_matches[cell_idx]
            indices.sort(key=lambda i: (rec_boxes[i][1], rec_boxes[i][0]))
            cell_matches[cell_idx] = indices

        # 4. 填充 HTML
        return PPStructureV3._fill_html_with_text(html, cell_matches, rec_texts)

    @staticmethod
    def _fill_html_with_text(html: str, cell_matches: dict, rec_texts: list) -> str:
        """将匹配的文字填入 HTML 的 <td> 标签。

        遍历 SLANet 输出的 HTML，每遇到一对 ``<td>...</td>``
        就把 cell_matches 中对应的 OCR 文字拼接填入。
        """
        import re
        import html as html_mod

        # 预先构建每个单元格的填充文本
        cell_texts = {}
        for cell_idx, ocr_indices in cell_matches.items():
            parts = []
            for ocr_i in ocr_indices:
                text = rec_texts[ocr_i] if ocr_i < len(rec_texts) else ""
                if text:
                    parts.append(html_mod.escape(text))
            cell_texts[cell_idx] = " ".join(parts) if parts else ""

        # 逐 td 替换
        td_pattern = re.compile(r"(<td[^>]*>)(.*?)(</td>)", re.DOTALL)

        td_index = [0]  # 用列表实现闭包

        def _fill(m: re.Match) -> str:
            idx = td_index[0]
            td_index[0] += 1
            if idx in cell_texts and cell_texts[idx]:
                return m.group(1) + cell_texts[idx] + m.group(3)
            return m.group(0)

        return td_pattern.sub(_fill, html)

    @staticmethod
    def _compute_iou(box_a: list, box_b: list) -> float:
        """计算两个轴对齐矩形框的 IoU"""
        ax1, ay1, ax2, ay2 = box_a[:4]
        bx1, by1, bx2, by2 = box_b[:4]

        ox1 = max(ax1, bx1)
        oy1 = max(ay1, by1)
        ox2 = min(ax2, bx2)
        oy2 = min(ay2, by2)

        if ox2 <= ox1 or oy2 <= oy1:
            return 0.0

        inter = (ox2 - ox1) * (oy2 - oy1)
        area_a = max((ax2 - ax1) * (ay2 - ay1), 1)
        area_b = max((bx2 - bx1) * (by2 - by1), 1)
        return inter / float(area_a + area_b - inter)

    @staticmethod
    def _bbox_dist(box_a: list, box_b: list) -> float:
        """计算两个框的 L1 距离 (对齐 PaddleOCR matcher.distance)"""
        ax1, ay1, ax2, ay2 = box_a[:4]
        bx1, by1, bx2, by2 = box_b[:4]
        dis = abs(bx1 - ax1) + abs(by1 - ay1) + abs(bx2 - ax2) + abs(by2 - ay2)
        dis_2 = abs(bx1 - ax1) + abs(by1 - ay1)
        dis_3 = abs(bx2 - ax2) + abs(by2 - ay2)
        return dis + min(dis_2, dis_3)

    @staticmethod
    def _html_table_to_text(html: str) -> str:
        """将 HTML 表格转为可读的纯文本表格（Unicode 框线）。

        示例输入::

            <table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>

        示例输出::

            ┌───┬───┐
            │ A │ B │
            ├───┼───┤
            │ C │ D │
            └───┴───┘
        """
        import re
        from html import unescape

        # 提取所有行
        rows_html = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
        if not rows_html:
            return "（无法解析表格）"

        # 逐行提取单元格
        table_rows: list = []
        has_header = False
        for rh in rows_html:
            # 提取 <th> 和 <td>
            cells = re.findall(
                r"<(?:th|td)[^>]*?>(.*?)</(?:th|td)>",
                rh, re.DOTALL | re.IGNORECASE,
            )
            clean = [unescape(c.strip()) for c in cells]
            if not clean:
                clean = ["(空)"]
            # 检测是否是表头行
            if re.search(r"<th", rh, re.IGNORECASE):
                has_header = True
            table_rows.append(clean)

        if not table_rows:
            return "（空表格）"

        # 统一列数（取最大列数，不足的补空）
        max_cols = max(len(r) for r in table_rows)
        for r in table_rows:
            while len(r) < max_cols:
                r.append("")

        # 计算每列宽度（中文字符算 2 宽度）
        def _cw(s: str) -> int:
            w = 0
            for ch in s:
                w += 2 if '\u4e00' <= ch <= '\u9fff' or '\u3000' <= ch <= '\u303f' or '\uff00' <= ch <= '\uffef' else 1
            return max(w, 2)

        col_widths = []  # type: list
        for c in range(max_cols):
            col_widths.append(max(_cw(row[c]) for row in table_rows))

        # 构建 Unicode 框线表格
        lines: list = []
        # 顶线
        top = "┌" + "┬".join("─" * w for w in col_widths) + "┐"
        lines.append(top)

        for ri, row in enumerate(table_rows):
            # 数据行
            parts = []  # type: list
            for c, cell in enumerate(row):
                w = col_widths[c]
                # 填充对齐（左对齐）
                cw_val = _cw(cell)
                pad = w - cw_val
                parts.append(cell + " " * pad)
            lines.append("│" + "│".join(parts) + "│")

            # 分隔线（表头后双线，其余单线）
            if ri == 0 and has_header:
                sep = "╞" + "╪".join("═" * w for w in col_widths) + "╡"
            elif ri < len(table_rows) - 1:
                sep = "├" + "┼".join("─" * w for w in col_widths) + "┤"
            else:
                sep = None
            if sep:
                lines.append(sep)

        # 底线
        bottom = "└" + "┴".join("─" * w for w in col_widths) + "┘"
        lines.append(bottom)

        return "\n".join(lines)

    @staticmethod
    def _html_table_to_markdown(html: str) -> str:
        """将 HTML 表格转为 Markdown 表格格式。

        示例输出::

            | A     | B     |
            |-------|-------|
            | C     | D     |
        """
        import re
        from html import unescape

        rows_html = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
        if not rows_html:
            return "（无法解析表格）"

        table_rows = []  # type: list
        for rh in rows_html:
            cells = re.findall(
                r"<(?:th|td)[^>]*?>(.*?)</(?:th|td)>",
                rh, re.DOTALL | re.IGNORECASE,
            )
            table_rows.append([unescape(c.strip()) for c in cells] if cells else ["(空)"])

        if not table_rows:
            return "（空表格）"

        max_cols = max(len(r) for r in table_rows)
        for r in table_rows:
            while len(r) < max_cols:
                r.append("")

        md_lines = []  # type: list
        for ri, row in enumerate(table_rows):
            md_lines.append("| " + " | ".join(row) + " |")
            if ri == 0:
                md_lines.append("|" + "|".join("---" for _ in range(max_cols)) + "|")

        return "\n".join(md_lines)

    def _process_seals(self, img: np.ndarray, layout_boxes: list, **kwargs) -> list:
        """处理印章块（对齐 paddlex SealRecognition 子产线）"""
        seal_res_list = []
        for idx, box in enumerate(layout_boxes):
            if box["label"].lower() != "seal":
                continue
            x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            try:
                runtime_kwargs = {
                    key: value for key, value in kwargs.items()
                    if value is not None
                }
                seal_results = self._seal_recognizer.recognize(
                    crop, **runtime_kwargs
                )
                seal_res_list.append({
                    "seal_region_id": idx,
                    "seal_bbox": [x1, y1, x2, y2],
                    "rec_texts": [r["text"] for r in seal_results],
                    "rec_scores": [r["confidence"] for r in seal_results],
                    "rec_polys": [r["box"] for r in seal_results],
                })
            except Exception as e:
                logger.warning("[PPStructureV3] 印章识别失败: %s", e)
        return seal_res_list

    # ═══════════════════════════════════════════════════════════════
    #  组装 parsing_res_list
    # ═══════════════════════════════════════════════════════════════

    def _build_parsing_res_list(
        self,
        img: np.ndarray,
        layout_boxes: list,
        overall_ocr_res: dict,
        table_res_list: list,
        seal_res_list: list,
    ) -> List[LayoutBlock]:
        """组装解析块列表（对齐 paddlex get_layout_parsing_res + standardized_data）

        核心逻辑：
        - 每个 layout box → 一个 LayoutBlock
        - text/title 类块：用整体 OCR 结果中落在该 box 内的文本行拼接
        - table 类块：用表格识别 HTML 作为 content
        - seal 类块：用印章识别文本作为 content
        - image 类块：content 留空（markdown 阶段引用图片）
        """
        # 构建 bbox → table_html 映射
        table_map = {t["table_region_id"]: t["pred_html"] for t in table_res_list}
        seal_map = {s["seal_region_id"]: s for s in seal_res_list}

        # OCR 文本行（带 bbox）
        rec_boxes = overall_ocr_res.get("rec_boxes", [])
        rec_texts = overall_ocr_res.get("rec_texts", [])
        rec_scores = overall_ocr_res.get("rec_scores", [])

        blocks: List[LayoutBlock] = []
        order_idx = 0  # 阅读顺序计数器（仅文本类块赋值）

        for idx, box in enumerate(layout_boxes):
            label = box["label"].lower()
            bbox = [int(v) for v in box["bbox"]]
            content = ""

            if label == "table" and idx in table_map:
                content = table_map[idx]
            elif label == "seal" and idx in seal_map:
                # 印章文本拼接
                texts = seal_map[idx].get("rec_texts", [])
                content = " ".join(t for t in texts if t)
            elif label in IMAGE_LABELS:
                # 图片块：显示尺寸信息
                bw = bbox[2] - bbox[0]
                bh = bbox[3] - bbox[1]
                content = f"[{label}: {bw}x{bh}px]"
            elif label in ("formula",):
                content = ""  # 公式识别暂不支持
            else:
                # 文本类块：匹配落在 bbox 内的 OCR 文本行
                content = self._match_ocr_text(bbox, rec_boxes, rec_texts, rec_scores)

            block = LayoutBlock(label=label, bbox=bbox, content=content)
            block.index = idx

            # 阅读顺序：仅文本/标题类块赋 order_index（对齐样例中 image/table 的 block_order=null）
            if label not in VISION_LABELS and label not in ("seal", "formula"):
                if content:
                    order_idx += 1
                    block.order_index = order_idx

            blocks.append(block)

        # 按坐标排序：从上到下，同行从左到右
        # "同行"判断：两块的 y 方向重叠超过矮块高度的 1/3
        def _sort_key(b):
            return (b.bbox[1], b.bbox[0])

        blocks.sort(key=_sort_key)
        return blocks

    def _match_ocr_text(
        self,
        block_bbox: list,
        rec_boxes: list,
        rec_texts: list,
        rec_scores: list,
    ) -> str:
        """匹配落在 block_bbox 内的 OCR 文本行并拼接（对齐 paddlex get_sub_regions_ocr_res + group_boxes_into_lines）

        行分割逻辑：按 y 坐标分组，y 差值小于平均行高的一半视为同一行。
        """
        bx1, by1, bx2, by2 = block_bbox
        matched = []
        for i, rbox in enumerate(rec_boxes):
            rx1, ry1, rx2, ry2 = rbox
            # 文本框中心点在 block 内
            cx = (rx1 + rx2) / 2
            cy = (ry1 + ry2) / 2
            if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                text = rec_texts[i] if i < len(rec_texts) else ""
                score = rec_scores[i] if i < len(rec_scores) else 0.0
                if text and score >= self._text_rec_score_thresh:
                    matched.append((ry1, rx1, ry2, text))

        if not matched:
            return ""

        # 估算平均行高
        heights = [m[2] - m[0] for m in matched]
        avg_h = sum(heights) / len(heights) if heights else 20
        line_gap_threshold = avg_h * 0.5  # y 差值小于半个行高 → 同一行

        # 按 y 再按 x 排序
        matched.sort(key=lambda t: (t[0], t[1]))

        # 分组成行
        lines = []
        current_line = [matched[0]]
        for i in range(1, len(matched)):
            y_top = matched[i][0]
            if abs(y_top - current_line[-1][0]) <= line_gap_threshold:
                current_line.append(matched[i])
            else:
                lines.append(current_line)
                current_line = [matched[i]]
        lines.append(current_line)

        # 每行内按 x 排序，用空格拼接（中文不加空格更自然，但为对齐 paddlex 用空格）
        line_texts = []
        for line in lines:
            line.sort(key=lambda t: t[1])
            # 中文文本直接拼接，英文文本加空格
            joined = ""
            for _, _, _, text in line:
                if joined and (joined[-1].isascii() or text[0].isascii()):
                    joined += " " + text
                else:
                    joined += text
            line_texts.append(joined)

        return "\n".join(line_texts)
