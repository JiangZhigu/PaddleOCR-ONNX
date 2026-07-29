"""
PP-LCNet ONNX Runtime 方向分类器

提供两类方向分类：
- TextClassifier: 文档方向分类（0°/90°/180°/270°），基于 PP-LCNet_x1_0_doc_ori
- TextLineClassifier: 文本行方向分类（0°/180°），基于 PP-LCNet_x1_0_textline

用法::

    from inference.classifier import TextClassifier, TextLineClassifier

    # 文档方向分类
    doc_cls = TextClassifier()
    angle, confidence = doc_cls.classify(image)
    corrected = doc_cls.auto_rotate(image)  # 自动旋转回正

    # 文本行方向分类
    line_cls = TextLineClassifier()
    angle, confidence = line_cls.classify(crop_img)
    if angle == 180:
        crop_img = cv2.rotate(crop_img, cv2.ROTATE_180)
"""

import os
import logging
from typing import Tuple

import cv2
import numpy as np
import onnxruntime as ort

from ._inputs import iter_input_items
from .model_auto_download import auto_download_model
from .paths import _get_project_root
from .providers import get_available_providers
from .preprocessing import normalize_hwc
from .results import ModelResult

logger = logging.getLogger(__name__)

PROJECT_ROOT = _get_project_root()
OCR_DIR = os.path.join(PROJECT_ROOT, "models")

# 默认模型路径
_DEFAULT_DOC_CLS = os.path.join(OCR_DIR, "PP-LCNet_x1_0_doc_ori", "inference.onnx")
_DEFAULT_LINE_CLS = os.path.join(OCR_DIR, "PP-LCNet_x1_0_textline_ori", "inference.onnx")


class _BaseClassifier:
    """分类器基类，封装 ONNX 推理 + softmax + topk 公共逻辑"""

    def __init__(self, model_path: str, labels: list, verbose: bool = True,
                 providers: list = None):
        if not os.path.exists(model_path):
            auto_download_model(os.path.basename(os.path.dirname(model_path)), model_path)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"分类模型不存在: {model_path}")

        ort.set_default_logger_severity(3)
        if providers is None:
            providers = get_available_providers()
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.labels = list(labels)

        if verbose:
            logger.info("[分类器] 输入: %s", self.session.get_inputs()[0])
            logger.info("[分类器] 输出: %s", self.session.get_outputs()[0])
            logger.info("[分类器] 类别: %s", self.labels)
            logger.info("[分类器] 使用 provider: %s", self.session.get_providers()[0])

        self._model_name = os.path.basename(model_path)

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _run(self, img: np.ndarray) -> np.ndarray:
        """Run inference and return the model's probability distribution.

        PP-LCNet inference models already include softmax. Applying it a second
        time changes the reported confidence substantially, so the output must
        be consumed directly just like PaddleX's ``Topk`` postprocessor.
        """
        blob = self._preprocess(img)
        probs = np.asarray(self.session.run(None, {self.input_name: blob})[0])[0]
        return probs.reshape(-1)

    def classify(self, img: np.ndarray) -> Tuple[str, float]:
        """对图片做方向分类

        Args:
            img: BGR 图片 (H, W, 3)

        Returns:
            (类别标签, 置信度)
        """
        probs = self._run(img)
        idx = int(np.argmax(probs))
        label = self.labels[idx]
        conf = float(probs[idx])
        return label, conf

    def classify_topk(self, img: np.ndarray, k: int = 2) -> list:
        """返回 top-k 分类结果

        Returns:
            [(label, confidence), ...]  按置信度降序
        """
        probs = self._run(img)
        top_indices = np.argsort(probs)[::-1][:k]
        return [(self.labels[i], float(probs[i])) for i in top_indices]

    def predict_iter(self, input, *, topk: int = 1):
        """Yield PaddleX-style image classification results."""
        topk = max(1, min(int(topk), len(self.labels)))
        for item in iter_input_items(input):
            probs = self._run(item.image)
            indices = np.argsort(probs)[::-1][:topk]
            yield ModelResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": item.image,
                    "class_ids": [int(index) for index in indices],
                    "scores": [float(probs[index]) for index in indices],
                    "label_names": [self.labels[index] for index in indices],
                }
            )

    def predict(self, input, *, topk: int = 1):
        return list(self.predict_iter(input, topk=topk))

    __call__ = predict_iter


class TextClassifier(_BaseClassifier):
    """文档方向分类器，判断整张文档图的方向（0°/90°/180°/270°）。
    输入 [1,3,224,224].
    Args:
        model_path: ONNX 模型路径
        verbose: 是否打印模型信息
    Example::

        cls = TextClassifier()
        angle, conf = cls.classify(img)
        corrected_img = cls.auto_rotate(img)
    """

    LABELS = ["0", "90", "180", "270"]

    def __init__(
        self,
        model_path: str = "",
        verbose: bool = True,
        providers: list = None,
    ):
        if not model_path:
            model_path = _DEFAULT_DOC_CLS
        super().__init__(model_path, self.LABELS, verbose, providers)

        # ImageNet 归一化参数
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.scale = 1.0 / 255.0

        # 预处理尺寸
        self.resize_short = 256
        self.crop_size = 224

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        对齐 PP-LCNet 预处理：
        1. 短边缩放到 256
        2. 中心裁剪 224 × 224
        3. ImageNet 归一化: (x/255 - mean) / std
        4. HWC → CHW → NCHW
        """
        # PaddleX's classification reader uses RGB for ndarray and path input.
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        ratio = self.resize_short / min(h, w)
        rh, rw = int(round(h * ratio)), int(round(w * ratio))
        resized = cv2.resize(img, (rw, rh))

        # 中心裁剪
        y0 = (rh - self.crop_size) // 2
        x0 = (rw - self.crop_size) // 2
        cropped = resized[y0:y0 + self.crop_size, x0:x0 + self.crop_size]

        # 归一化
        norm = normalize_hwc(
            cropped, scale=self.scale, mean=self.mean, std=self.std
        )

        # HWC → CHW → NCHW
        blob = np.expand_dims(np.transpose(norm, (2, 0, 1)), axis=0)
        return blob.astype(np.float32)

    def auto_rotate(self, img: np.ndarray) -> np.ndarray:
        """自动检测方向并旋转回 0°

        Args:
            img: BGR 图片 (H, W, 3)

        Returns:
            旋转矫正后的 BGR 图片
        """
        if img is None or img.size == 0:
            return img

        angle, conf = self.classify(img)
        logger.info("[分类] 检测方向: %s° (%.2f)", angle, conf)

        if angle == "0":
            return img
        elif angle == "90":
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif angle == "180":
            return cv2.rotate(img, cv2.ROTATE_180)
        elif angle == "270":
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return img


class TextLineClassifier(_BaseClassifier):
    """文本行方向分类器，判断文本行是否倒置（0° 或 180°）。
    常用于 OCR 流水线中，在识别前对检测到的文本行做方向校正。

    Args:
        model_path: ONNX 模型路径，默认使用项目内 PP-LCNet_x1_0_textline_ori
        verbose: 是否打印模型信息

    Example::

        line_cls = TextLineClassifier()
        angle, conf = line_cls.classify(text_crop)
        if angle == 180:
            text_crop = cv2.rotate(text_crop, cv2.ROTATE_180)
    """

    LABELS = ["0_degree", "180_degree"]

    def __init__(
        self,
        model_path: str = "",
        verbose: bool = True,
        providers: list = None,
    ):
        if not model_path:
            model_path = _DEFAULT_LINE_CLS
        super().__init__(model_path, self.LABELS, verbose, providers)

        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.scale = 1.0 / 255.0

        # 固定输入尺寸
        self.in_h = 80
        self.in_w = 160

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        对齐 PP-LCNet_textline 预处理：
        1. 缩放到 [160, 80]（w=160, h=80）
        2. ImageNet 归一化
        3. HWC → CHW → NCHW
        """
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img, (self.in_w, self.in_h))
        norm = normalize_hwc(
            resized, scale=self.scale, mean=self.mean, std=self.std
        )

        blob = np.expand_dims(np.transpose(norm, (2, 0, 1)), axis=0)
        return blob.astype(np.float32)

    def classify(self, img: np.ndarray) -> Tuple[int, float]:
        """对文本行图片做方向分类

        Args:
            img: BGR 文本行图片 (H, W, 3)

        Returns:
            (角度: 0 或 180, 置信度)
        """
        label, conf = super().classify(img)
        angle = 180 if label == "180_degree" else 0
        return angle, conf

    def auto_rotate(self, img: np.ndarray) -> np.ndarray:
        """自动检测文本行方向，若为 180° 则旋转回正

        Args:
            img: BGR 文本行图片

        Returns:
            旋转矫正后的图片
        """
        if img is None or img.size == 0:
            return img

        angle, conf = self.classify(img)
        logger.debug("[行分类] 方向: %d° (%.2f)", angle, conf)

        if angle == 180:
            return cv2.rotate(img, cv2.ROTATE_180)
        return img
