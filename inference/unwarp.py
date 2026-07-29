"""
UVDoc 文档图像矫正 ONNX Runtime 推理

对拍照/扫描产生的扭曲、倾斜、透视变形的文档图像做几何矫正，
输出平整的正面文档图像，提升后续 OCR 识别准确率。

基于 UVDoc 模型（PP-LCNet + Spatial Transformer + 矫正网络），
输入/输出均为 BGR 图片。

用法::

    from inference.unwarp import DocUnwarper

    unwarper = DocUnwarper()
    corrected_img = unwarper.predict(img)        # numpy 图片
    corrected_img = unwarper.predict_file("a.png")  # 文件路径
    unwarper.save_result(img, "output.png")      # 矫正并保存
"""

import os
import logging
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from ._inputs import iter_input_items, normalize_image
from .model_auto_download import auto_download_model
from .paths import _get_project_root
from .providers import get_available_providers
from .preprocessing import normalize_hwc
from .results import DocPreprocessorResult

logger = logging.getLogger(__name__)

PROJECT_ROOT = _get_project_root()
_DEFAULT_UVDOC = os.path.join(PROJECT_ROOT, "models", "UVDoc", "inference.onnx")


class DocUnwarper:
    """文档图像矫正器，消除扭曲/倾斜/透视变形。

    基于 UVDoc 模型，使用 ONNX Runtime 推理。

    Args:
        model_path: ONNX 模型路径，默认使用项目内 UVDoc
        resize_divisor: 输入尺寸对齐倍数，默认 32（对齐 Paddle 推理要求）
        max_size: 输入长边上限，默认 2560
        verbose: 是否打印模型信息

    Example::

        unwarper = DocUnwarper()
        corrected = unwarper.predict(document_img)
        cv2.imwrite("flat.jpg", corrected)
    """

    def __init__(
        self,
        model_path: str = "",
        resize_divisor: int = 32,
        max_size: int = 2560,
        verbose: bool = True,
        providers: list = None,
    ):
        if not model_path:
            model_path = _DEFAULT_UVDOC
        if not os.path.exists(model_path):
            auto_download_model("UVDoc", model_path)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"UVDoc 模型不存在: {model_path}")

        ort.set_default_logger_severity(3)
        if providers is None:
            providers = get_available_providers()
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.divisor = resize_divisor
        self.max_size = max_size

        if verbose:
            logger.info("[UVDoc] 输入: %s", self.session.get_inputs()[0])
            logger.info("[UVDoc] 输出: %s", self.session.get_outputs()[0])
            logger.info("[UVDoc] 使用 provider: %s", self.session.get_providers()[0])
            logger.info("[UVDoc] ONNX Runtime 已加载")

    @staticmethod
    def _round_up(size: int, divisor: int) -> int:
        """向上对齐到 divisor 倍数"""
        return max(((size + divisor - 1) // divisor) * divisor, divisor)

    def _preprocess(self, img: np.ndarray):
        """Normalize BGR pixels to NCHW exactly as PaddleX ``WarpRunnerPredictor``."""
        blob = normalize_hwc(
            img, scale=1.0 / 255.0, mean=0.0, std=1.0
        )
        blob = np.expand_dims(np.transpose(blob, (2, 0, 1)), axis=0)
        return blob.astype(np.float32, copy=False)

    def predict(self, img: np.ndarray) -> np.ndarray:
        """对文档图片做矫正

        Args:
            img: BGR 文档图片 (H, W, 3)

        Returns:
            矫正后的 BGR 图片（尺寸与原图一致）
        """
        if img is None or img.size == 0:
            raise ValueError("输入图片为空")

        img = normalize_image(img)

        blob = self._preprocess(img)
        output = self.session.run(None, {self.input_name: blob})
        # PaddleX's DocTrPostProcess reverses the network output once and the
        # doc-preprocessor pipeline reverses it again. The final public
        # ``output_img`` is therefore the transposed raw output in BGR order.
        result = np.asarray(output[0]).squeeze(0).transpose(1, 2, 0)
        return np.clip(result * 255.0, 0, 255).astype(np.uint8)

    def predict_file(self, image_path: str) -> np.ndarray:
        """从文件路径读取并矫正

        Args:
            image_path: 图片文件路径

        Returns:
            矫正后的 BGR 图片
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        logger.info("[UVDoc] %s  (%dx%d)", os.path.basename(image_path), img.shape[1], img.shape[0])
        return self.predict(img)

    def save_result(self, img: np.ndarray, save_path: str) -> np.ndarray:
        """矫正并保存到文件

        Args:
            img: BGR 文档图片
            save_path: 输出路径

        Returns:
            矫正后的 BGR 图片
        """
        result = self.predict(img)
        cv2.imwrite(save_path, result)
        logger.info("[UVDoc] 已保存: %s", save_path)
        return result


# ═══════════════════════════════════════════════════════════════
#  文档预处理流水线（方向分类 + 矫正 + OCR）
# ═══════════════════════════════════════════════════════════════

class DocumentPreprocessor:
    """文档预处理流水线，整合方向矫正和几何矫正。

    对应于 PaddleOCR 的 doc_preprocessor 流水线：
    1. 文档方向分类（可选）—— 自动旋转到 0°
    2. UVDoc 几何矫正（可选）—— 消除扭曲/透视

    Args:
        use_orientation: 是否启用方向分类，默认 True
        use_unwarp: 是否启用几何矫正，默认 True
        cls_model_path: TextClassifier 模型路径
        doc_model_path: UVDoc 模型路径
        verbose: 是否打印信息

    Example::

        preprocessor = DocumentPreprocessor()
        flat_doc = preprocessor.process(document_img)
    """

    def __init__(
        self,
        use_orientation: bool = True,
        use_unwarp: bool = True,
        cls_model_path: str = "",
        doc_model_path: str = "",
        verbose: bool = True,
        providers: list = None,
    ):
        self.use_orientation = use_orientation
        self.use_unwarp = use_unwarp

        self.classifier = None
        self.unwarper = None

        if use_orientation:
            from .classifier import TextClassifier
            self.classifier = TextClassifier(model_path=cls_model_path, verbose=verbose,
                                             providers=providers)

        if use_unwarp:
            self.unwarper = DocUnwarper(model_path=doc_model_path, verbose=verbose,
                                        providers=providers)

        if verbose:
            modules = []
            if use_orientation:
                modules.append("方向分类")
            if use_unwarp:
                modules.append("UVDoc矫正")
            logger.info("[预处理流水线] %s 就绪", " + ".join(modules))

    def process(self, img: np.ndarray) -> np.ndarray:
        """执行完整预处理流水线

        Args:
            img: BGR 文档图片

        Returns:
            处理后的 BGR 图片
        """
        if img is None or img.size == 0:
            return img

        if self.use_orientation and self.classifier is not None:
            img = self.classifier.auto_rotate(img)

        if self.use_unwarp and self.unwarper is not None:
            img = self.unwarper.predict(img)

        return img

    def process_file(self, image_path: str) -> np.ndarray:
        """从文件路径读取并执行流水线"""
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        return self.process(img)

    @staticmethod
    def _rotate_by_angle(img: np.ndarray, angle: int) -> np.ndarray:
        if angle == 0:
            return img
        if angle == 90:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if angle == 180:
            return cv2.rotate(img, cv2.ROTATE_180)
        if angle == 270:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        raise ValueError(f"Unsupported document angle: {angle}")

    def predict_iter(
        self,
        input,
        *,
        use_doc_orientation_classify: Optional[bool] = None,
        use_doc_unwarping: Optional[bool] = None,
    ):
        """Yield results using the PaddleOCR ``DocPreprocessor`` contract."""
        use_orientation = (
            self.use_orientation
            if use_doc_orientation_classify is None
            else bool(use_doc_orientation_classify)
        )
        use_unwarping = (
            self.use_unwarp
            if use_doc_unwarping is None
            else bool(use_doc_unwarping)
        )
        if use_orientation and self.classifier is None:
            raise ValueError(
                "Document orientation classification was requested, but its model "
                "was not initialized."
            )
        if use_unwarping and self.unwarper is None:
            raise ValueError(
                "Document unwarping was requested, but its model was not initialized."
            )

        settings = {
            "use_doc_orientation_classify": use_orientation,
            "use_doc_unwarping": use_unwarping,
        }
        for item in iter_input_items(input):
            input_img = item.image
            if use_orientation:
                label, _ = self.classifier.classify(input_img)
                angle = int(label)
                rot_img = self._rotate_by_angle(input_img, angle)
            else:
                angle = -1
                rot_img = input_img
            output_img = self.unwarper.predict(rot_img) if use_unwarping else rot_img
            yield DocPreprocessorResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": input_img,
                    "model_settings": settings,
                    "angle": angle,
                    "rot_img": rot_img,
                    "output_img": output_img,
                }
            )

    def predict(
        self,
        input,
        *,
        use_doc_orientation_classify: Optional[bool] = None,
        use_doc_unwarping: Optional[bool] = None,
    ):
        return list(
            self.predict_iter(
                input,
                use_doc_orientation_classify=use_doc_orientation_classify,
                use_doc_unwarping=use_doc_unwarping,
            )
        )

    __call__ = predict_iter


# PaddleOCR 3.x public name.
DocPreprocessor = DocumentPreprocessor
