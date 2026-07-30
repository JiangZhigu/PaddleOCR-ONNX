"""
layout_detection - 版面检测 ONNX Runtime 推理

兼容 PicoDet / RT-DETR / PP-DocLayout 等模型的预处理和后处理。

预处理参数从模型目录的 inference.yml 读取：
- PicoDet: keep_ratio=False, mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
- RT-DETR/PP-DocLayout: keep_ratio=False, mean=[0,0,0], std=[1,1,1]（仅 /255）

标签自动从模型目录的 inference.yml 读取，fallback 到硬编码默认值。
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

PROJECT_ROOT = _get_project_root()
_DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "models", "PP-DocLayout_plus-L", "inference.onnx")

# 默认尺寸和均值/标准差（PicoDet 的 ImageNet 归一化，会被 yml 覆盖）
TARGET_SIZE = (640, 640)
_MEAN_IMAGENET = [0.485, 0.456, 0.406]
_STD_IMAGENET = [0.229, 0.224, 0.225]
_MEAN_NONE = [0.0, 0.0, 0.0]
_STD_NONE = [1.0, 1.0, 1.0]

# ── 硬编码标签（fallback，优先读 inference.yml） ──
_LABELS_PICODET_17CLS = [
    "paragraph_title", "image", "text", "number", "abstract",
    "content", "figure_title", "formula", "table", "table_title",
    "reference", "doc_title", "footnote", "header",
    "algorithm", "footer", "seal",
]

_LABELS_DETR_17CLS = [
    "text", "title", "figure", "figure_caption", "table",
    "table_caption", "header", "footer", "reference", "equation",
    "equation_caption", "stamp", "abstract", "list", "code",
    "date", "page_number",
]

_LABELS_3CLS = ["text", "title", "table"]


def _load_labels_from_yml(model_dir: str) -> list | None:
    """从 inference.yml 中读取 label_list"""
    yml_path = os.path.join(model_dir, "inference.yml")
    if not os.path.isfile(yml_path):
        return None
    try:
        labels = []
        in_section = False
        with open(yml_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s == "label_list:":
                    in_section = True
                    continue
                if not in_section:
                    continue
                if s.startswith("- "):
                    val = s[2:].strip().strip("'\"")
                    labels.append(val)
                elif s and not s.startswith("-") and ":" in s:
                    break
        return labels if labels else None
    except Exception:
        return None


def _resolve_labels(model_path: str) -> list:
    """自动解析模型标签"""
    model_dir = os.path.dirname(model_path)
    basename = os.path.basename(model_dir).lower()
    # 优先从 inference.yml 读取
    labels = _load_labels_from_yml(model_dir)
    if labels:
        return labels
    # fallback
    if "picodet" in basename and "17cls" in basename:
        return _LABELS_PICODET_17CLS
    if "17cls" in basename:
        return _LABELS_DETR_17CLS
    return _LABELS_3CLS


def _is_picodet(model_path: str) -> bool:
    return "picodet" in os.path.basename(os.path.dirname(model_path)).lower()


def _resolve_target_size_from_onnx(session) -> tuple:
    """从 ONNX session 读取 image 输入的实际 H/W 尺寸。

    优先读取 image 输入的 dims[-2:]；若为动态（0/-1），返回 None。
    """
    for inp in session.get_inputs():
        if inp.name not in ("im_shape", "image_shape", "ori_shape", "scale_factor", "scale_factors", "scale"):
            shape = inp.shape
            if len(shape) >= 4 and shape[-2] and shape[-1] and shape[-2] > 0:
                return (int(shape[-2]), int(shape[-1]))
    return None


def _read_target_size_from_yml(model_path: str) -> tuple | None:
    """从 inference.yml 读取 target_size，若不存在返回 None。"""
    import re
    model_dir = os.path.dirname(model_path)
    yml_path = os.path.join(model_dir, "inference.yml")
    if not os.path.isfile(yml_path):
        return None
    try:
        with open(yml_path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return None
    m = re.search(r'target_size:\s*\n\s*-\s*(\d+)\s*\n\s*-\s*(\d+)', text)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return None


def _load_preprocess_config(model_path: str) -> tuple:
    """从 inference.yml 读取预处理配置。

    Returns:
        (keep_ratio, mean_array, std_array)
    """
    model_dir = os.path.dirname(model_path)
    yml_path = os.path.join(model_dir, "inference.yml")
    if not os.path.isfile(yml_path):
        return False, _MEAN_IMAGENET, _STD_IMAGENET

    try:
        with open(yml_path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return False, _MEAN_IMAGENET, _STD_IMAGENET

    import re

    # 解析 keep_ratio
    keep_ratio = False
    kr_match = re.search(r'keep_ratio:\s*(true|false)', text, re.IGNORECASE)
    if kr_match:
        keep_ratio = kr_match.group(1).lower() == "true"

    # 解析 NormalizeImage 参数
    # yml 结构中，NormalizeImage 块的字段（mean, std, norm_type）在 type: NormalizeImage 之前
    # 所以需要先找 type: NormalizeImage，再向上查找其 preceding 字段
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    norm_type = None

    # 方法：匹配从 Preprocess: 到下一个顶级 Key 之间的所有内容
    pp_match = re.search(r'^Preprocess:\s*\n((?:\s+- .*(?:\n|$))+)', text, re.MULTILINE)
    if pp_match:
        preprocess_section = pp_match.group(1)
    else:
        preprocess_section = text

    # 在 Preprocess 段落中找 mean/std/norm_type
    # 注意 yml 中这些字段可能以 "- mean:" 或 "mean:" 形式出现
    m_match = re.search(r'^\s*-?\s*mean:\s*\n\s*-\s*([0-9.]+)\s*\n\s*-\s*([0-9.]+)\s*\n\s*-\s*([0-9.]+)', preprocess_section, re.MULTILINE)
    if m_match:
        mean = [float(m_match.group(i)) for i in (1, 2, 3)]

    s_match = re.search(r'^\s*-?\s*std:\s*\n\s*-\s*([0-9.]+)\s*\n\s*-\s*([0-9.]+)\s*\n\s*-\s*([0-9.]+)', preprocess_section, re.MULTILINE)
    if s_match:
        std = [float(s_match.group(i)) for i in (1, 2, 3)]

    nt = re.search(r'^\s*-?\s*norm_type:\s*(\S+)', preprocess_section, re.MULTILINE)
    if nt:
        norm_type = nt.group(1).strip().strip('"\'')

    # 对齐 PaddleX 逻辑：norm_type="none" → mean_std（即用 yml 中的 mean/std 值）
    if norm_type and norm_type not in ("none", "mean_std"):
        mean, std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]

    return keep_ratio, mean, std


class LayoutDetection:
    """版面检测器，兼容 PicoDet / RT-DETR / PP-DocLayout。

    Args:
        model_path: ONNX 模型路径
        model_dir: 模型目录（备选）
        model_name: 模型名
        threshold: 检测置信度阈值
        nms_threshold: NMS IoU 阈值（PicoDet 有用）
        verbose: 是否打印加载信息
        providers: ONNX Runtime execution providers
    """

    def __init__(
        self, model_path="", model_dir="", model_name="",
        threshold=0.5, nms_threshold=0.5, img_size=None,
        layout_nms=False, layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None, verbose=True, providers=None,
        device=None, use_gpu=True, **common_args,
    ):
        if not model_path:
            if model_dir:
                model_path = os.path.join(model_dir, "inference.onnx")
            elif model_name:
                model_path = os.path.join(
                    PROJECT_ROOT, "models", model_name, "inference.onnx"
                )
            else:
                model_path = _DEFAULT_MODEL
        if not model_name:
            model_name = os.path.basename(os.path.dirname(model_path))

        if not os.path.isfile(model_path):
            auto_download_model(model_name, model_path)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"版面检测模型不存在: {model_path}")

        ort.set_default_logger_severity(3)
        if providers is None:
            providers = resolve_providers(device, use_gpu)
        self.session = ort.InferenceSession(model_path, providers=providers)

        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self.input_name = self._input_names[0]
        self._has_scale_factor = "scale_factor" in self._input_names
        self._is_picodet = _is_picodet(model_path)
        self.threshold = threshold
        self.nms_threshold = nms_threshold
        self.layout_nms = bool(layout_nms)
        self.layout_unclip_ratio = layout_unclip_ratio
        self.layout_merge_bboxes_mode = layout_merge_bboxes_mode
        self.model_name = model_name
        self.labels = _resolve_labels(model_path)

        # 从 yml 读取预处理参数
        self._keep_ratio, self._mean, self._std = _load_preprocess_config(model_path)

        # 从 ONNX session 读取实际的输入尺寸（优先于 yml，因为 ONNX 导出时可能改变尺寸）
        self._target_size = self._resolve_target_size(model_path, TARGET_SIZE)
        if img_size is not None:
            if isinstance(img_size, int):
                self._target_size = (img_size, img_size)
            elif len(img_size) == 2:
                # Public API documents img_size as (width, height).
                self._target_size = (int(img_size[1]), int(img_size[0]))
            else:
                raise ValueError("img_size must be an int or (width, height)")

        if verbose:
            logger.info("[LayoutDetection] 模型: %s (picodet=%s keep_ratio=%s size=%s)",
                       model_name, self._is_picodet, self._keep_ratio, self._target_size)
            logger.info("[LayoutDetection] 输入: %s", self._input_names)
            logger.info("[LayoutDetection] 归一化: mean=%s std=%s", self._mean, self._std)
            logger.info("[LayoutDetection] provider: %s", self.session.get_providers()[0])
            logger.info("[LayoutDetection] 标签(%d): %s", len(self.labels), self.labels[:5])

    def _resolve_target_size(self, model_path: str, fallback: tuple) -> tuple:
        """解析输入尺寸：ONNX session 优先 → yml → fallback"""
        from_onnx = _resolve_target_size_from_onnx(self.session)
        if from_onnx:
            return from_onnx
        from_yml = _read_target_size_from_yml(model_path)
        if from_yml:
            return from_yml
        return fallback

    # ═══════════════════════════════════════════════════════════════
    #  检测入口
    # ═══════════════════════════════════════════════════════════════

    def detect(
        self,
        img: np.ndarray,
        *,
        threshold=None,
        layout_nms=None,
        layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None,
    ) -> list:
        img = normalize_image(img)
        ori_h, ori_w = img.shape[:2]
        tensor, scale_info = self._preprocess(img)

        # 构建 ONNX feed（对齐 PaddleX sort_inputs 机制）
        sorted_names = sorted(self._input_names)

        # scale_factors = [target_h/ori_h, target_w/ori_w] → [h_scale, w_scale]
        # （PaddleX ToBatch 传 [w_scale, h_scale]，但 ONNX 模型内 DETRPostProcess
        #  用 im_shape[h,w] / scale_factor 恢复原图尺寸，故此顺序匹配模型）
        sf = np.array([[scale_info["scale_h"], scale_info["scale_w"]]], dtype=np.float32)
        # im_shape = [target_h, target_w]（Resize 后的输入尺寸）
        th, tw = self._target_size
        ims = np.array([[float(th), float(tw)]], dtype=np.float32)

        feed = {}
        for name in sorted_names:
            if name in ("im_shape", "image_shape", "ori_shape"):
                feed[name] = ims
            elif name in ("scale_factor", "scale_factors", "scale"):
                feed[name] = sf
            else:
                feed[name] = tensor  # 图像输入（image / x / input 等）

        outputs = self.session.run(None, feed)
        return self._postprocess(
            outputs,
            ori_w,
            ori_h,
            threshold=self.threshold if threshold is None else threshold,
            layout_nms=self.layout_nms if layout_nms is None else layout_nms,
            layout_unclip_ratio=(
                self.layout_unclip_ratio
                if layout_unclip_ratio is None
                else layout_unclip_ratio
            ),
            layout_merge_bboxes_mode=(
                self.layout_merge_bboxes_mode
                if layout_merge_bboxes_mode is None
                else layout_merge_bboxes_mode
            ),
        )

    def predict_iter(
        self,
        input,
        *,
        threshold=None,
        layout_nms=None,
        layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None,
    ):
        """Yield PaddleX-compatible layout detection results."""
        for item in iter_input_items(input):
            boxes = self.detect(
                item.image,
                threshold=threshold,
                layout_nms=layout_nms,
                layout_unclip_ratio=layout_unclip_ratio,
                layout_merge_bboxes_mode=layout_merge_bboxes_mode,
            )
            yield ModelResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": item.image,
                    "boxes": boxes,
                }
            )

    def predict(self, input, **kwargs):
        return list(self.predict_iter(input, **kwargs))

    __call__ = predict_iter

    # ═══════════════════════════════════════════════════════════════
    #  预处理 — 参数从 inference.yml 读取
    #  PicoDet:             keep_ratio=False, mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
    #  RT-DETR/PP-DocLayout: keep_ratio=False, mean=[0,0,0], std=[1,1,1]（仅 /255）
    # ═══════════════════════════════════════════════════════════════

    def _preprocess(self, img: np.ndarray):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ori_h, ori_w = img_rgb.shape[:2]
        th, tw = self._target_size

        if self._keep_ratio:
            # keep_ratio=True: 等比缩放 + letterbox pad
            scale = min(tw / ori_w, th / ori_h)
            nw, nh = int(ori_w * scale), int(ori_h * scale)
            resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            padded = np.full((th, tw, 3), 114, dtype=np.uint8)
            px, py = (tw - nw) // 2, (th - nh) // 2
            padded[py:py + nh, px:px + nw] = resized
            tensor = normalize_hwc(
                padded, scale=1.0 / 255.0, mean=self._mean, std=self._std
            )
            tensor = np.transpose(tensor, (2, 0, 1))
            tensor = np.expand_dims(tensor, 0).astype(np.float32)
            return tensor, {"scale_h": scale, "scale_w": scale}
        else:
            # keep_ratio=False: 直接拉伸
            resized = cv2.resize(img_rgb, (tw, th), interpolation=cv2.INTER_CUBIC)
            tensor = normalize_hwc(
                resized, scale=1.0 / 255.0, mean=self._mean, std=self._std
            )
            tensor = np.transpose(tensor, (2, 0, 1))
            tensor = np.expand_dims(tensor, 0).astype(np.float32)
            return tensor, {"scale_h": th / ori_h, "scale_w": tw / ori_w}

    # ═══════════════════════════════════════════════════════════════
    #  后处理
    # ═══════════════════════════════════════════════════════════════

    def _postprocess(
        self,
        outputs: list,
        ori_w: int,
        ori_h: int,
        *,
        threshold,
        layout_nms,
        layout_unclip_ratio,
        layout_merge_bboxes_mode,
    ) -> list:
        # PicoDet 和 RT-DETR 的 ONNX 导出均为同一格式:
        #   outputs[0]: [N, 6]  → class_id, score, x1, y1, x2, y2  (归一化到 [0,1])
        #   outputs[1]: [1]     → 检测框数量
        # 统一使用 PicoDet 解码路径（仅 PicoDet 会额外做 NMS）
        if not outputs or not hasattr(outputs[0], 'ndim'):
            return []
        det = outputs[0]
        if det.ndim == 0 or det.size == 0:
            return []
        # 兼容 [1, N, 6] 形状
        if det.ndim == 3 and det.shape[0] == 1:
            det = det[0]
        if det.ndim < 2 or det.shape[-1] < 6:
            return []
        if det.shape[0] == 0:
            return []

        return self._decode_simple(
            det,
            ori_w,
            ori_h,
            threshold=threshold,
            layout_nms=layout_nms,
            layout_unclip_ratio=layout_unclip_ratio,
            layout_merge_bboxes_mode=layout_merge_bboxes_mode,
        )

    def _decode_simple(
        self,
        det,
        ori_w,
        ori_h,
        *,
        threshold=None,
        layout_nms=None,
        layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None,
    ) -> list:
        """RT-DETR / PP-DocLayout: 解码 + MultiClass NMS + 大面积过滤。

        det shape: [N, 6] → class_id, score, x1, y1, x2, y2（原图像素坐标）
        对齐 paddlex DetPostProcess.apply() 的完整后处理逻辑：
        分数过滤 → MultiClass NMS → 大面积 image 过滤 → clamp
        """
        if det.ndim == 0 or det.size == 0:
            return []
        if det.ndim == 3 and det.shape[0] == 1:
            det = det[0]
        if det.shape[0] == 0:
            return []

        threshold = self.threshold if threshold is None else threshold

        # Exported Paddle detection models already output original-image pixel
        # coordinates by applying ``scale_factor`` inside the graph. This is
        # true for PicoDet as well as RT-DETR/PP-DocLayout.
        if isinstance(threshold, dict):
            mask = np.asarray(
                [
                    score > float(threshold.get(int(class_id), 0.5))
                    and class_id > -1
                    for class_id, score in det[:, :2]
                ],
                dtype=bool,
            )
        else:
            mask = (det[:, 1] > float(threshold)) & (det[:, 0] > -1)
        det = det[mask]
        if det.shape[0] == 0:
            return []

        # ── 2. Optional layout-aware NMS ──
        if layout_nms:
            keep = self._multiclass_nms(det[:, :6], iou_same=0.6, iou_diff=0.98)
            det = det[keep]

        # ── 3. 大面积 "image" 类过滤 ──
        img_area = float(ori_w) * float(ori_h)
        if det.shape[0] > 1:
            filtered = []
            for box in det:
                cid = int(box[0])
                if cid < len(self.labels) and self.labels[cid] == "image":
                    x1_v, y1_v, x2_v, y2_v = box[2:6]
                    box_area = abs(x2_v - x1_v) * abs(y2_v - y1_v)
                    area_thres = 0.82 if ori_w > ori_h else 0.93
                    if box_area > area_thres * img_area:
                        continue
                filtered.append(box)
            if filtered:
                det = np.asarray(filtered)

        # ── 4. Containment filtering ──
        if layout_merge_bboxes_mode:
            det = self._merge_contained_boxes(det, layout_merge_bboxes_mode)
            if det.shape[0] == 0:
                return []

        # Ordered PP-DocLayout models append an order column.
        if det.shape[1] == 8:
            det = det[np.lexsort((-det[:, 7], det[:, 6]))]
            det = det[:, :6]
        elif det.shape[1] == 7:
            det = det[np.argsort(det[:, 6])]
            det = det[:, :6]

        # ── 5. Optional bbox expansion ──
        if layout_unclip_ratio is not None:
            det = self._unclip_layout_boxes(det, layout_unclip_ratio)

        # ── 6. clamp + result schema ──
        results = []
        for i in range(det.shape[0]):
            cid = int(det[i, 0])
            conf = float(det[i, 1])
            if cid < 0 or cid >= len(self.labels):
                continue
            x1 = max(0.0, min(float(det[i, 2]), float(ori_w)))
            y1 = max(0.0, min(float(det[i, 3]), float(ori_h)))
            x2 = max(0.0, min(float(det[i, 4]), float(ori_w)))
            y2 = max(0.0, min(float(det[i, 5]), float(ori_h)))
            if x2 <= x1 or y2 <= y1:
                continue
            results.append({
                "cls_id": cid,
                "bbox": [x1, y1, x2, y2],
                "coordinate": [x1, y1, x2, y2],
                "label": self.labels[cid],
                "score": conf,
                **(
                    {"order": int(det[i, 6])}
                    if det.shape[1] >= 7
                    else {}
                ),
            })
        logger.debug("版面检测: %d 个区域", len(results))
        return results

    def _merge_contained_boxes(self, boxes: np.ndarray, mode) -> np.ndarray:
        """Apply PaddleX's large/small containment filtering."""
        keep = np.ones(len(boxes), dtype=bool)
        modes = mode if isinstance(mode, dict) else {None: mode}
        formula_index = (
            self.labels.index("formula") if "formula" in self.labels else None
        )

        def is_contained(inner, outer):
            if (
                formula_index is not None
                and int(inner[0]) == formula_index
                and int(outer[0]) != formula_index
            ):
                return False
            ix1, iy1 = max(inner[2], outer[2]), max(inner[3], outer[3])
            ix2, iy2 = min(inner[4], outer[4]), min(inner[5], outer[5])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area = max((inner[4] - inner[2]) * (inner[5] - inner[3]), 1e-9)
            return inter / area >= 0.9

        for category, category_mode in modes.items():
            if category_mode == "union":
                continue
            if category_mode not in {"large", "small"}:
                raise ValueError(
                    "layout_merge_bboxes_mode must be 'union', 'large', or 'small'"
                )
            category_id = int(category) if category is not None else None
            contains = np.zeros(len(boxes), dtype=bool)
            contained = np.zeros(len(boxes), dtype=bool)
            for i in range(len(boxes)):
                for j in range(len(boxes)):
                    if i == j:
                        continue
                    if category_id is not None:
                        if category_mode == "large" and int(boxes[j, 0]) != category_id:
                            continue
                        if category_mode == "small" and int(boxes[i, 0]) != category_id:
                            continue
                    if is_contained(boxes[i], boxes[j]):
                        contained[i] = True
                        contains[j] = True
            if category_mode == "large":
                keep &= ~contained
            else:
                keep &= (~contains) | contained
        return boxes[keep]

    @staticmethod
    def _unclip_layout_boxes(boxes: np.ndarray, ratio) -> np.ndarray:
        expanded = boxes.copy()
        for index, box in enumerate(expanded):
            class_id = int(box[0])
            class_ratio = ratio.get(class_id) if isinstance(ratio, dict) else ratio
            if class_ratio is None:
                continue
            if isinstance(class_ratio, (int, float)):
                width_ratio = height_ratio = float(class_ratio)
            else:
                width_ratio, height_ratio = map(float, class_ratio)
            width, height = box[4] - box[2], box[5] - box[3]
            center_x, center_y = box[2] + width / 2, box[3] + height / 2
            expanded[index, 2] = center_x - width * width_ratio / 2
            expanded[index, 3] = center_y - height * height_ratio / 2
            expanded[index, 4] = center_x + width * width_ratio / 2
            expanded[index, 5] = center_y + height * height_ratio / 2
        return expanded

    @staticmethod
    def _multiclass_nms(boxes: np.ndarray, iou_same=0.6, iou_diff=0.95) -> np.ndarray:
        """MultiClass NMS（对齐 paddlex DetPostProcess NMS）

        boxes: [N, 6] → cls_id, score, x1, y1, x2, y2
        Returns: 保留的 indices
        """
        scores = boxes[:, 1]
        indices = np.argsort(-scores)
        selected = []

        while len(indices) > 0:
            current = indices[0]
            current_box = boxes[current]
            current_cls = current_box[0]
            selected.append(current)
            indices = indices[1:]
            if len(indices) == 0:
                break

            remain = []
            for i in indices:
                box = boxes[i]
                box_cls = box[0]
                # 计算 IoU
                inter_x1 = max(current_box[2], box[2])
                inter_y1 = max(current_box[3], box[3])
                inter_x2 = min(current_box[4], box[4])
                inter_y2 = min(current_box[5], box[5])
                inter_area = max(0.0, inter_x2 - inter_x1 + 1) * max(
                    0.0, inter_y2 - inter_y1 + 1
                )
                area_a = (current_box[4] - current_box[2] + 1) * (
                    current_box[5] - current_box[3] + 1
                )
                area_b = (box[4] - box[2] + 1) * (
                    box[5] - box[3] + 1
                )
                iou_val = inter_area / max(area_a + area_b - inter_area, 1e-9)
                threshold = iou_same if current_cls == box_cls else iou_diff
                if iou_val < threshold:
                    remain.append(i)
            indices = np.array(remain, dtype=int)

        return np.array(selected, dtype=int)

    def _decode_picodet(self, det, ori_w, ori_h) -> list:
        """PicoDet: [N,6] → NMS → 阈值过滤（坐标直接缩放到原图）"""
        class_ids = det[:, 0].astype(int)
        scores = np.zeros((det.shape[0], len(self.labels)), dtype=np.float32)
        for i, cid in enumerate(class_ids):
            if 0 <= cid < len(self.labels):
                scores[i, cid] = float(det[i, 1])

        # xyxy 归一化 [0,1] → 原图像素坐标（用于 NMS 和过滤）
        x1 = det[:, 2] * ori_w
        y1 = det[:, 3] * ori_h
        x2 = det[:, 4] * ori_w
        y2 = det[:, 5] * ori_h
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        boxes = np.stack([cx, cy, w, h], axis=1)

        # NMS
        keep = self._nms(boxes, scores)
        boxes = boxes[keep]
        scores = scores[keep]
        return self._filter_boxes(boxes, scores, ori_w, ori_h, format="cxcywh")

    def _nms(self, boxes, scores) -> np.ndarray:
        """类别无关 NMS（PicoDet ONNX 输出已过 NMS，此处兜底）"""
        if boxes.shape[0] <= 1:
            return np.arange(boxes.shape[0])
        # cxcywh → xyxy
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2
        areas = (x2 - x1) * (y2 - y1)
        order = np.argsort(-scores.max(axis=1))
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            iou = (w * h) / (areas[i] + areas[order[1:]] - w * h + 1e-6)
            order = order[1:][iou < self.nms_threshold]
        return np.array(keep, dtype=int)

    def _filter_boxes(self, boxes, scores, ori_w, ori_h, format="cxcywh") -> list:
        """统一过滤：cxcywh → xyxy → clip → 阈值筛选"""
        if boxes is None or scores is None:
            return []
        if not hasattr(boxes, 'ndim') or boxes.ndim < 2 or boxes.shape[0] == 0:
            return []
        if not hasattr(scores, 'ndim') or scores.ndim == 0:
            return []
        if scores.ndim == 1:
            scores = scores.reshape(1, -1)
        if format == "cxcywh":
            x1 = boxes[:, 0] - boxes[:, 2] / 2
            y1 = boxes[:, 1] - boxes[:, 3] / 2
            x2 = boxes[:, 0] + boxes[:, 2] / 2
            y2 = boxes[:, 1] + boxes[:, 3] / 2
        else:
            x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]

        results = []
        for i in range(len(x1)):
            cid = int(np.argmax(scores[i]))
            conf = float(np.max(scores[i]))
            if conf < self.threshold or cid >= len(self.labels):
                continue
            bx1 = max(0.0, min(float(x1[i]), float(ori_w)))
            by1 = max(0.0, min(float(y1[i]), float(ori_h)))
            bx2 = max(0.0, min(float(x2[i]), float(ori_w)))
            by2 = max(0.0, min(float(y2[i]), float(ori_h)))
            if bx2 <= bx1 or by2 <= by1:
                continue
            results.append({
                "bbox": [bx1, by1, bx2, by2],
                "label": self.labels[cid],
                "score": round(conf, 4),
            })
        logger.debug("版面检测: %d 个区域 (阈值=%.2f)", len(results), self.threshold)
        return results


class LayoutParser:
    """版面解析器"""

    def __init__(self, model_path="", model_dir="", threshold=0.5, verbose=True, providers=None):
        self.detector = LayoutDetection(model_path=model_path, model_dir=model_dir,
                                         threshold=threshold, verbose=verbose, providers=providers)

    def parse(self, img: np.ndarray) -> list:
        return self.detector.detect(img)
