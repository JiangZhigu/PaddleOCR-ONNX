"""
text_detector - 文本检测器 ONNX Runtime 推理

使用 ONNX Runtime 加载并推理检测模型（DB 算法）。
"""

import logging
import os
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from ._inputs import iter_input_items, normalize_image
from .providers import get_available_providers
from .preprocessing import normalize_hwc
from .paths import get_model_paths, _default_paths
from .det_postprocess import DBPostProcess
from .results import ModelResult

logger = logging.getLogger(__name__)


class TextDetector:
    """使用 ONNX Runtime 加载并推理检测模型

    支持两种初始化方式：

    1. 传入 ``model_dir``（推荐）::

        det = TextDetector(model_dir="path/to/model")  # 自动加载 det/inference.onnx

    2. 直接指定模型路径::

        det = TextDetector(model_path="path/to/det.onnx")

    Args:
        model_dir: 模型主目录（内部需含 ``det/inference.onnx``），为空时使用项目默认模型。
        model_path: 直接指定检测模型 .onnx 路径（优先于 model_dir）。
        db_thresh: DB 二值化阈值，默认 0.2
        box_thresh: 文本框置信度阈值，默认 0.45
        max_candidates: 最大候选框数
        unclip_ratio: unclip 扩张比例，默认 1.4
        verbose: 是否打印模型信息，默认 True
    """

    def __init__(
        self,
        model_dir: str = "",
        model_path: str = "",
        db_thresh: float = None,
        box_thresh: float = None,
        max_candidates: int = 3000,
        unclip_ratio: float = None,
        limit_side_len: int = 736,
        limit_type: str = "min",
        max_side_limit: int = 4000,
        input_shape: list = None,
        thresh: float = None,
        box_type: str = "quad",
        use_dilation: bool = False,
        score_mode: str = "fast",
        verbose: bool = True,
        providers: list = None,
    ):
        # 优先使用 model_path，否则从 model_dir 自动解析
        if not model_path:
            if model_dir:
                paths = get_model_paths(model_dir)
            else:
                paths = _default_paths()
            model_path = paths["det_onnx"]

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"检测模型不存在: {model_path}")

        self._model_path = model_path
        if thresh is not None:
            if db_thresh is not None and db_thresh != thresh:
                raise ValueError("db_thresh and thresh are mutually exclusive")
            db_thresh = thresh
        db_thresh = 0.3 if db_thresh is None else float(db_thresh)
        box_thresh = 0.6 if box_thresh is None else float(box_thresh)
        unclip_ratio = 2.0 if unclip_ratio is None else float(unclip_ratio)
        if limit_type not in {"min", "max", "resize_long"}:
            raise ValueError("limit_type must be 'min', 'max', or 'resize_long'")
        if input_shape is not None and len(input_shape) != 3:
            raise ValueError("input_shape must be [C, H, W]")
        self.limit_side_len = int(limit_side_len)
        self.limit_type = limit_type
        self.max_side_limit = int(max_side_limit)
        self.input_shape = list(input_shape) if input_shape is not None else None

        # 抑制 onnxruntime 的日志噪声
        ort.set_default_logger_severity(3)

        # providers: None 时自动检测 GPU，显式传入则使用指定列表
        if providers is None:
            providers = get_available_providers()
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        if verbose:
            logger.info("[检测器] 输入: %s", self.session.get_inputs()[0])
            logger.info("[检测器] 输出: %s", self.session.get_outputs()[0])
            logger.info("[检测器] 使用 provider: %s", self.session.get_providers()[0])

        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.scale = 1.0 / 255.0

        self.post_process = DBPostProcess(
            thresh=db_thresh,
            box_thresh=box_thresh,
            max_candidates=max_candidates,
            unclip_ratio=unclip_ratio,
            box_type=box_type,
            use_dilation=use_dilation,
            score_mode=score_mode,
        )

        if verbose:
            logger.info("[检测器] ONNX Runtime 已加载: %s", os.path.basename(model_path))

    def _preprocess(
        self,
        img: np.ndarray,
        *,
        limit_side_len: int = None,
        limit_type: str = None,
        max_side_limit: int = None,
    ) -> Tuple[np.ndarray, dict]:
        """预处理：缩放 + ImageNet归一化 → NCHW [1,3,H,W]"""
        img = normalize_image(img)
        h, w = img.shape[:2]

        if h + w < 64:
            padded = np.zeros((max(32, h), max(32, w), 3), dtype=np.uint8)
            padded[:h, :w] = img
            img = padded
        work_h, work_w = img.shape[:2]

        if self.input_shape is not None:
            _, rh, rw = self.input_shape
        else:
            side_len = self.limit_side_len if limit_side_len is None else int(limit_side_len)
            side_type = self.limit_type if limit_type is None else limit_type
            max_limit = (
                self.max_side_limit
                if max_side_limit is None
                else int(max_side_limit)
            )
            if side_type == "max":
                ratio = min(float(side_len) / max(work_h, work_w), 1.0)
            elif side_type == "min":
                ratio = max(float(side_len) / min(work_h, work_w), 1.0)
            elif side_type == "resize_long":
                ratio = float(side_len) / max(work_h, work_w)
            else:
                raise ValueError(
                    "limit_type must be 'min', 'max', or 'resize_long'"
                )
            rh = int(work_h * ratio)
            rw = int(work_w * ratio)
            if max(rh, rw) > max_limit:
                ratio = float(max_limit) / max(rh, rw)
                rh, rw = int(rh * ratio), int(rw * ratio)
            rh = max(int(round(rh / 32) * 32), 32)
            rw = max(int(round(rw / 32) * 32), 32)

        resized = cv2.resize(img, (rw, rh))
        norm = normalize_hwc(
            resized, scale=self.scale, mean=self.mean, std=self.std
        )

        blob = np.expand_dims(np.transpose(norm, (2, 0, 1)), axis=0)
        return blob.astype(np.float32), {"ratio_h": rh / h, "ratio_w": rw / w}

    def detect(
        self,
        img: np.ndarray,
        debug_dir: str = "",
        *,
        limit_side_len: int = None,
        limit_type: str = None,
        max_side_limit: int = None,
        thresh: float = None,
        box_thresh: float = None,
        unclip_ratio: float = None,
        return_scores: bool = False,
    ):
        """检测图片中的文本区域

        Args:
            img: BGR 图片 (H, W, 3)
            debug_dir: 可选，保存概率图可视化

        Returns:
            文本框列表，每个框为 ``[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]``
        """
        img = normalize_image(img)
        blob, info = self._preprocess(
            img,
            limit_side_len=limit_side_len,
            limit_type=limit_type,
            max_side_limit=max_side_limit,
        )
        h, w = img.shape[:2]

        output = self.session.run(None, {self.input_name: blob})
        pred = output[0]  # [1, 1, H, W] 概率图

        if debug_dir:
            prob = pred[0, 0]
            prob_vis = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(
                os.path.join(debug_dir, "det_prob_map.png"),
                cv2.applyColorMap(prob_vis, cv2.COLORMAP_JET),
            )

        shape_list = [(h, w, info["ratio_h"], info["ratio_w"])]
        boxes, scores = self.post_process.process(
            pred[0],
            shape_list[0],
            thresh=thresh,
            box_thresh=box_thresh,
            unclip_ratio=unclip_ratio,
        )
        return (boxes, scores) if return_scores else boxes

    def predict_iter(
        self,
        input,
        *,
        limit_side_len: int = None,
        limit_type: str = None,
        thresh: float = None,
        box_thresh: float = None,
        unclip_ratio: float = None,
        max_side_limit: int = None,
    ):
        """Yield standalone text-detection results like PaddleOCR 3.x."""
        for item in iter_input_items(input):
            boxes, scores = self.detect(
                item.image,
                limit_side_len=limit_side_len,
                limit_type=limit_type,
                max_side_limit=max_side_limit,
                thresh=thresh,
                box_thresh=box_thresh,
                unclip_ratio=unclip_ratio,
                return_scores=True,
            )
            yield ModelResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": item.image,
                    "dt_polys": boxes,
                    "dt_scores": scores,
                }
            )

    def predict(self, input, **kwargs):
        return list(self.predict_iter(input, **kwargs))

    __call__ = predict_iter
