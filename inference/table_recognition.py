"""
table_recognition - 表格结构识别 ONNX Runtime 推理（支持 SLANet_plus / SLANeXt_wired）

对齐 PaddleX 官方预处理/后处理逻辑。:
- SLANeXt_wired: 用于有线表格，输出结构 token + bbox，无 Loop 算子 bug
- SLANet_plus: 用于无线表格（当前版本有线表格的 rowspan/colspan 预测有问题）
"""

import logging
import os

import cv2
import numpy as np
import onnxruntime as ort

from ._inputs import iter_input_items, normalize_image
from .model_auto_download import auto_download_model
from .paths import _get_project_root
from .providers import resolve_providers
from .preprocessing import normalize_hwc
from .results import ModelResult

logger = logging.getLogger(__name__)

# ── 默认模型路径 ──
PROJECT_ROOT = _get_project_root()

# ── 基本字典（非 merged，48 tokens） ──
_CHAR_BASE = [
    "<thead>", "</thead>", "<tbody>", "</tbody>",
    "<tr>", "</tr>", "<td>", "<td",
    ">", "</td>",
    ' colspan="2"', ' colspan="3"', ' colspan="4"', ' colspan="5"',
    ' colspan="6"', ' colspan="7"', ' colspan="8"', ' colspan="9"', ' colspan="10"',
    ' colspan="11"', ' colspan="12"', ' colspan="13"', ' colspan="14"', ' colspan="15"',
    ' colspan="16"', ' colspan="17"', ' colspan="18"', ' colspan="19"', ' colspan="20"',
    ' rowspan="2"', ' rowspan="3"', ' rowspan="4"', ' rowspan="5"',
    ' rowspan="6"', ' rowspan="7"', ' rowspan="8"', ' rowspan="9"', ' rowspan="10"',
    ' rowspan="11"', ' rowspan="12"', ' rowspan="13"', ' rowspan="14"', ' rowspan="15"',
    ' rowspan="16"', ' rowspan="17"', ' rowspan="18"', ' rowspan="19"', ' rowspan="20"',
]

# ── Merged 字典（SLANeXt_wired 训练用，<td> 被移除，<td></td> 追加到末尾） ──
_CHAR_MERGED = [
    "<thead>", "</thead>", "<tbody>", "</tbody>",
    "<tr>", "</tr>",
    "<td",         # 原索引 7 → 合并后索引 6
    ">",           # 原索引 8 → 合并后索引 7
    "</td>",       # 原索引 9 → 合并后索引 8
    ' colspan="2"', ' colspan="3"', ' colspan="4"', ' colspan="5"',
    ' colspan="6"', ' colspan="7"', ' colspan="8"', ' colspan="9"', ' colspan="10"',
    ' colspan="11"', ' colspan="12"', ' colspan="13"', ' colspan="14"', ' colspan="15"',
    ' colspan="16"', ' colspan="17"', ' colspan="18"', ' colspan="19"', ' colspan="20"',
    ' rowspan="2"', ' rowspan="3"', ' rowspan="4"', ' rowspan="5"',
    ' rowspan="6"', ' rowspan="7"', ' rowspan="8"', ' rowspan="9"', ' rowspan="10"',
    ' rowspan="11"', ' rowspan="12"', ' rowspan="13"', ' rowspan="14"', ' rowspan="15"',
    ' rowspan="16"', ' rowspan="17"', ' rowspan="18"', ' rowspan="19"', ' rowspan="20"',
    "<td></td>",   # 追加（索引 47）
]

# ── 模型配置 ──
_MODEL_CONFIG = {
    "SLANet_plus": {
        "model_dir": "models/SLANet_plus",
        "resize_max_len": 488,
        "pad_size": (488, 488),
        "character_dict": _CHAR_BASE,
        "merged": False,
    },
    "SLANeXt_wired": {
        "model_dir": "models/SLANeXt_wired",
        "resize_max_len": 512,
        "pad_size": (512, 512),
        "character_dict": _CHAR_MERGED,
        "merged": True,
    },
}

# ── 预处理参数 ──
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── 特殊 token ──
BEG_STR = "sos"
END_STR = "eos"

# ── td 类 token（产生 bbox） ──
TD_TOKENS = {"<td>", "<td", "<td></td>"}


class TableStructureRecognition:
    """表格结构识别器。

    Args:
        model_type: 模型类型 ``"SLANeXt_wired"``（有线表格，推荐）或
                    ``"SLANet_plus"``（无线表格）。
        model_path: ONNX 模型路径（覆盖 model_type 自动路径）
        model_dir: 模型目录（覆盖 model_type 自动路径）
        verbose: 是否打印加载信息
        providers: ONNX Runtime execution providers
    """

    def __init__(
        self,
        model_type: str = "SLANeXt_wired",
        model_name: str = "",
        model_path: str = "",
        model_dir: str = "",
        verbose: bool = True,
        providers: list = None,
        device=None,
        use_gpu=True,
        **common_args,
    ):
        if model_name:
            model_type = model_name
        if model_dir:
            directory_name = os.path.basename(os.path.normpath(model_dir))
            if directory_name in _MODEL_CONFIG and not model_name:
                model_type = directory_name
        if model_type not in _MODEL_CONFIG:
            raise ValueError(
                f"不支持的 model_type: {model_type}，可选: {list(_MODEL_CONFIG.keys())}"
            )
        self.model_type = model_type
        cfg = _MODEL_CONFIG[model_type]
        self.resize_max_len = cfg["resize_max_len"]
        self.pad_h, self.pad_w = cfg["pad_size"]
        self.merged = cfg["merged"]

        if not model_path:
            if model_dir:
                model_path = os.path.join(model_dir, "inference.onnx")
            else:
                model_path = os.path.join(
                    PROJECT_ROOT, cfg["model_dir"], "inference.onnx"
                )
        if not os.path.isfile(model_path):
            auto_download_model(model_type, model_path)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"表格结构模型不存在: {model_path}")

        ort.set_default_logger_severity(3)
        if providers is None:
            providers = resolve_providers(device, use_gpu)

        # SLANet_plus ONNX 含 Loop 算子且有 paddle2onnx 导出 bug，
        # 需要禁用全部优化才能正常推理。SLANeXt_wired 无此问题。
        if model_type == "SLANet_plus":
            try:
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self.session = ort.InferenceSession(
                    model_path, sess_options=so, providers=providers,
                    disabled_optimizers=["*"],
                )
            except Exception:
                fixed = model_path + ".fixed.onnx"
                if os.path.isfile(fixed):
                    try:
                        os.remove(fixed)
                    except Exception:
                        pass
                self.session = ort.InferenceSession(model_path, providers=providers)
        else:
            self.session = ort.InferenceSession(model_path, providers=providers)

        self.input_name = self.session.get_inputs()[0].name

        # 构建字符映射
        character_dict = cfg["character_dict"]
        self.characters = [BEG_STR] + list(character_dict) + [END_STR]
        self.char_to_idx = {c: i for i, c in enumerate(self.characters)}
        self.idx_to_char = {i: c for i, c in enumerate(self.characters)}
        self.end_idx = self.char_to_idx[END_STR]
        self.ignored_idxs = {self.char_to_idx[BEG_STR], self.char_to_idx[END_STR]}

        if verbose:
            logger.info(
                "[TableStructure] 模型: %s, 输入: %s, 字典大小: %d, merged=%s",
                model_type,
                self.session.get_inputs()[0],
                len(self.characters),
                self.merged,
            )

    def recognize(self, img: np.ndarray) -> dict:
        """识别表格图片的 HTML 结构和单元格坐标。

        Args:
            img: BGR 表格图片 (H, W, 3) numpy 数组

        Returns:
            dict: ``{"html", "structure_score", "cell_bboxes", "tokens"}``
              ``tokens`` 是解码出的 token 列表（不含 html/body/table 包裹）
        """
        img = normalize_image(img)
        ori_h, ori_w = img.shape[:2]
        input_tensor = self._preprocess(img)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        return self._postprocess(outputs, ori_w, ori_h)

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """预处理：等比缩放 → 归一化 → 填充 → CHW → batch"""
        ori_h, ori_w = img.shape[:2]

        # 1. 等比缩放（按最大边长）
        scale = self.resize_max_len / max(ori_h, ori_w)
        new_h = round(ori_h * scale)
        new_w = round(ori_w * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 2. 归一化
        resized_f = normalize_hwc(
            resized,
            scale=1.0 / 255.0,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        # 3. 填充
        padded = np.zeros((self.pad_h, self.pad_w, 3), dtype=np.float32)
        padded[:new_h, :new_w] = resized_f

        # 4. HWC → CHW → batch
        tensor = np.transpose(padded, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0).astype(np.float32)
        return tensor

    def _postprocess(self, outputs: list, ori_w: int, ori_h: int) -> dict:
        """后处理：贪心解码 → token 列表 + HTML 组装 + bbox 解码"""
        bbox_pred = np.array(outputs[0])           # [1, seq_len, 8]
        structure_probs = np.array(outputs[1])     # [1, seq_len, 50]

        bbox_pred = np.squeeze(bbox_pred, axis=0)               # [seq_len, 8]
        structure_probs = np.squeeze(structure_probs, axis=0)   # [seq_len, 50]

        token_ids = structure_probs.argmax(axis=1)
        token_scores = structure_probs.max(axis=1)

        # 贪心解码
        tokens = []
        scores = []
        cell_bboxes = []
        bbox_indices = []  # 记录 td token 对应的 seq 位置

        for idx in range(len(token_ids)):
            token_id = int(token_ids[idx])
            if idx > 0 and token_id == self.end_idx:
                break
            if token_id in self.ignored_idxs:
                continue
            token_str = self.idx_to_char[token_id]
            tokens.append(token_str)
            scores.append(float(token_scores[idx]))
            if token_str in TD_TOKENS:
                cell_bboxes.append(
                    self._decode_bbox(bbox_pred[idx], ori_w, ori_h)
                )
                bbox_indices.append(idx)

        # 组装 HTML（非 merged 模式下 <td> 直接可用，merged 模式需要组装）
        if self.merged:
            html_tokens = self._assemble_merged_html(tokens)
        else:
            html_tokens = tokens

        html = (
            "".join(["<html>", "<body>", "<table>"])
            + "".join(html_tokens)
            + "".join(["</table>", "</body>", "</html>"])
        )
        avg_score = float(np.mean(scores)) if scores else 0.0

        return {
            "html": html,
            "structure_score": avg_score,
            "cell_bboxes": cell_bboxes,
            "tokens": tokens,
            "html_tokens": html_tokens,
            "bbox_indices": bbox_indices,
        }

    def _decode_bbox(self, bbox_norm: np.ndarray, ori_w: int, ori_h: int) -> list:
        """将归一化 8 值 bbox 解码为原始图像像素坐标。

        bbox 格式: [x1, y1, x2, y2, x3, y3, x4, y4]，值域 [0, 1]。
        对齐 PaddleX ``TableLabelDecode._bbox_decode`` 的 ``_get_bbox_scales`` 逻辑。
        """
        max_dim = max(ori_w, ori_h)
        bbox = bbox_norm.copy()

        # SLANeXt_wired / SLANet_plus (非 SLANet):
        #   h_scale = pad_w / ratio = pad_w / (pad_w/max_dim) = max_dim
        #   w_scale = pad_h / ratio = pad_h / (pad_h/max_dim) = max_dim
        #   即 bbox * max_dim 得到原始像素坐标
        bbox = bbox * max_dim
        return np.asarray(bbox).astype(int).tolist()

    @staticmethod
    def _assemble_merged_html(tokens: list) -> list:
        """组装 merged 模式下的 HTML token。

        merged 模式下，``<td>`` 被拆分为 ``<td`` + ``>`` 或
        ``<td`` + ``colspan=...`` + ``>`` 等。
        需要将它们拼接为完整的 HTML tag。
        """
        result = []
        td_open = False
        td_attrs = []

        for token in tokens:
            if token == "<td":
                td_open = True
                td_attrs = []
            elif td_open and (
                token.startswith(' colspan') or token.startswith(' rowspan')
            ):
                td_attrs.append(token)
            elif td_open and token == ">":
                td_tag = "<td" + "".join(td_attrs) + ">"
                result.append(td_tag)
                td_open = False
                td_attrs = []
            else:
                if td_open:
                    # 非预期的 token 序列，尝试从 <td 重新开始
                    td_open = False
                    td_attrs = []
                result.append(token)

        return result

    @staticmethod
    def get_character_dict(model_type: str = "SLANeXt_wired") -> list:
        """获取指定模型的字符字典"""
        cfg = _MODEL_CONFIG.get(model_type, _MODEL_CONFIG["SLANeXt_wired"])
        return list(cfg["character_dict"])

    def predict_iter(self, input, **kwargs):
        if kwargs:
            raise TypeError(f"Unexpected prediction arguments: {sorted(kwargs)}")
        for item in iter_input_items(input):
            result = self.recognize(item.image)
            yield ModelResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": item.image,
                    "bbox": result["cell_bboxes"],
                    "structure": [
                        "<html>",
                        "<body>",
                        "<table>",
                        *result["html_tokens"],
                        "</table>",
                        "</body>",
                        "</html>",
                    ],
                    "structure_score": result["structure_score"],
                }
            )

    def predict(self, input, **kwargs):
        return list(self.predict_iter(input, **kwargs))

    __call__ = predict_iter
