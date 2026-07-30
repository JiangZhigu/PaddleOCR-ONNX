"""
text_recognizer - 文本识别器 ONNX Runtime 推理

使用 ONNX Runtime 加载并推理识别模型（CTC 解码）。
支持单图识别和批量流水线识别（CPU预处理 + GPU推理并行）。
"""

import logging
import os
import queue
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from ._inputs import iter_input_items
from .providers import get_available_providers
from .paths import get_model_paths, _default_paths, load_character_dict
from .results import ModelResult

logger = logging.getLogger(__name__)


class TextRecognizer:
    """使用 ONNX Runtime 加载并推理识别模型

    支持两种初始化方式：

    1. 传入 ``model_dir``（推荐）::

        rec = TextRecognizer(model_dir="path/to/model")  # 自动加载 rec/inference.onnx + rec/inference.yml

    2. 直接指定路径::

        rec = TextRecognizer(model_path="path/to/rec.onnx", dict_path="path/to/dict.yml")

    Args:
        model_dir: 模型主目录（内部需含 ``rec/inference.onnx`` + ``rec/inference.yml``）。
        model_path: 直接指定识别模型 .onnx 路径（优先于 model_dir）。
        character_dict: 字符字典列表，为 None 时自动从 dict_path 加载。
        dict_path: 字典 yaml 路径，为 "" 时从 model_dir 自动解析。
        rec_h: 识别输入高度，默认 48
        rec_w: 识别输入宽度，默认 320
        verbose: 是否打印模型信息
    """

    def __init__(
        self,
        model_dir: str = "",
        model_path: str = "",
        character_dict: Optional[List[str]] = None,
        dict_path: str = "",
        rec_h: int = 48,
        rec_w: int = 320,
        input_shape: Optional[List[int]] = None,
        verbose: bool = True,
        providers: list = None,
    ):
        # 解析模型路径
        if model_path or dict_path:
            # 显式路径模式
            pass
        elif model_dir:
            paths = get_model_paths(model_dir)
            model_path = paths["rec_onnx"]
            dict_path = paths["rec_yaml"]
        else:
            paths = _default_paths()
            model_path = paths["rec_onnx"]
            dict_path = paths["rec_yaml"]

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"识别模型不存在: {model_path}")

        if not dict_path and model_path:
            candidate = os.path.join(os.path.dirname(model_path), "inference.yml")
            if os.path.isfile(candidate):
                dict_path = candidate

        if character_dict is None:
            if not dict_path:
                raise ValueError("必须提供 character_dict 或 dict_path 之一")
            character_dict = load_character_dict(dict_path)

        self._model_path = model_path

        # 抑制 onnxruntime 的日志噪声
        ort.set_default_logger_severity(3)

        # providers: None 时自动检测 GPU，显式传入则使用指定列表
        if providers is None:
            providers = get_available_providers()
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        if verbose:
            logger.info("[识别器] 输入: %s", self.session.get_inputs()[0])
            logger.info("[识别器] 输出: %s", self.session.get_outputs()[0])
            logger.info("[识别器] 使用 provider: %s", self.session.get_providers()[0])

        output_shape = self.session.get_outputs()[0].shape
        class_count = output_shape[-1] if output_shape and isinstance(output_shape[-1], int) else None
        # CTCLabelDecode prepends ``blank`` and, by default, appends a space.
        # The exported class count lets us avoid adding a duplicate for custom
        # dictionaries that already include it.
        self.character_dict = list(character_dict)
        if class_count == len(self.character_dict) + 2:
            self.character_dict.append(" ")

        if input_shape is not None:
            if len(input_shape) != 3:
                raise ValueError("input_shape must be [C, H, W]")
            _, rec_h, rec_w = [int(value) for value in input_shape]
        self.input_shape = list(input_shape) if input_shape is not None else None
        self.rec_h = int(rec_h)
        self.rec_w = int(rec_w)
        self.max_img_w = 3200

        if verbose:
            logger.info("[识别器] ONNX Runtime 已加载: %s", os.path.basename(model_path))

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """预处理：等比例缩放到指定高度，归一化到 [-1, 1]"""
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            raise ValueError("裁剪区域为空")

        if self.input_shape is not None:
            _, img_h, img_w = self.input_shape
            resized = cv2.resize(img, (int(img_w), int(img_h))).astype(np.float32)
            resized = resized.transpose((2, 0, 1)) / 255.0
            resized -= 0.5
            resized /= 0.5
            return np.expand_dims(resized.astype(np.float32, copy=False), axis=0)

        imgC, imgH, max_imgW = 3, self.rec_h, self.max_img_w
        wh_ratio = w / h
        max_wh_ratio = max(self.rec_w / self.rec_h, wh_ratio)
        imgW = int(imgH * max_wh_ratio)
        if imgW > max_imgW:
            imgW = max_imgW

        resized_w = min(imgW, int(np.ceil(imgH * wh_ratio)))
        resized_w = max(resized_w, 1)
        resized = cv2.resize(img, (resized_w, imgH)).astype(np.float32)
        resized = resized.transpose((2, 0, 1)) / 255.0
        resized -= 0.5
        resized /= 0.5

        canvas = np.zeros((imgC, imgH, imgW), dtype=np.float32)
        canvas[:, :, :resized.shape[2]] = resized

        return np.expand_dims(canvas, axis=0)

    def _ctc_greedy_decode(self, logits: np.ndarray) -> Tuple[str, float]:
        """CTC 贪婪解码

        Args:
            logits: 模型原始输出 logits，shape [T, C]

        Returns:
            (文字内容, 置信度)
        """
        if len(logits.shape) == 3:
            logits = logits[0]

        indices = np.argmax(logits, axis=1)
        max_vals = np.max(logits, axis=1)

        selection = np.ones(len(indices), dtype=bool)
        selection[1:] = indices[1:] != indices[:-1]
        selection &= indices != 0

        valid_indices = indices[selection]
        valid_probs = max_vals[selection]

        chars = []
        for idx in valid_indices:
            char_idx = int(idx) - 1
            if 0 <= char_idx < len(self.character_dict):
                chars.append(self.character_dict[char_idx])

        text = "".join(chars)
        conf = np.mean(valid_probs).item() if len(valid_probs) > 0 else 0.0
        return text, conf

    def recognize(self, crop_img: np.ndarray) -> Tuple[str, float]:
        """识别单张裁剪文本图片

        Args:
            crop_img: BGR 文本行图片 (H, W, 3)

        Returns:
            (文字内容, 置信度)
        """
        if crop_img.size == 0 or crop_img.shape[0] < 2 or crop_img.shape[1] < 2:
            return "", 0.0

        blob = self._preprocess(crop_img)
        output = self.session.run(None, {self.input_name: blob})
        return self._ctc_greedy_decode(output[0])

    def _preprocess_batch(self, crops: List[np.ndarray]) -> np.ndarray:
        """批量预处理：将所有文本行填充到统一宽度，堆叠为 [B,3,H,maxW] 张量。

        利用 GPU 的并行能力，一次推理处理多个文本行。
        """
        if self.input_shape is not None:
            blobs = [self._preprocess(img)[0] for img in crops]
            return np.stack(blobs, axis=0).astype(np.float32, copy=False)

        imgC, imgH, max_imgW = 3, self.rec_h, self.max_img_w
        blobs = []
        max_w = 0

        for img in crops:
            h, w = img.shape[:2]
            if h <= 0 or w <= 0 or img.size == 0:
                raise ValueError(f"文本识别输入尺寸无效: {img.shape}")
            wh_ratio = w / max(h, 1)
            max_wh_ratio = max(self.rec_w / self.rec_h, wh_ratio)
            imgW = int(imgH * max_wh_ratio)
            if imgW > max_imgW:
                imgW = max_imgW

            resized_w = max(1, min(imgW, int(np.ceil(imgH * wh_ratio))))
            resized = cv2.resize(img, (resized_w, imgH)).astype(np.float32)
            resized = resized.transpose((2, 0, 1)) / 255.0
            resized -= 0.5
            resized /= 0.5

            canvas = np.zeros((imgC, imgH, imgW), dtype=np.float32)
            canvas[:, :, :resized.shape[2]] = resized
            blobs.append(canvas)
            if imgW > max_w:
                max_w = imgW

        # 填充到统一宽度
        batch = np.zeros((len(crops), imgC, imgH, max_w), dtype=np.float32)
        for i, blob in enumerate(blobs):
            batch[i, :, :, :blob.shape[2]] = blob
        return batch

    def recognize_batch(self, crops: List[np.ndarray], batch_size: int = 8) -> List[Tuple[str, float]]:
        """批量识别文本图片（流水线模式：预处理与 GPU 推理并行）

        使用 producer-consumer 队列，让 CPU 预处理下一批次的同时
        GPU 执行当前批次推理，消除 CPU/GPU 之间的空闲等待。

        Args:
            crops: BGR 文本行图片列表
            batch_size: 每批处理的图片数量，默认 8

        Returns:
            [(文字, 置信度), ...]
        """
        if not crops:
            return []
        if len(crops) <= batch_size:
            # 单批次：无需流水线
            return self._recognize_batch_direct(crops)

        # 分批
        batches = [crops[i:i + batch_size] for i in range(0, len(crops), batch_size)]

        # 队列：容量 2，允许预处理领先 GPU 1~2 批
        preprocess_queue: queue.Queue = queue.Queue(maxsize=2)

        def preprocess_worker():
            """后台线程：持续预处理下一批数据"""
            for idx, batch_crops in enumerate(batches):
                blob = self._preprocess_batch(batch_crops)
                preprocess_queue.put((idx, blob))
            preprocess_queue.put(None)  # 结束哨兵

        # 启动预处理线程
        worker = threading.Thread(target=preprocess_worker, daemon=True)
        worker.start()

        # 主线程：按顺序消费预处理结果并执行 GPU 推理
        results_per_batch = {}
        while True:
            item = preprocess_queue.get()
            if item is None:
                break
            idx, blob = item
            output = self.session.run(None, {self.input_name: blob})
            batch_results = []
            for b in range(blob.shape[0]):
                batch_results.append(self._ctc_greedy_decode(output[0][b]))
            results_per_batch[idx] = batch_results

        worker.join()

        # 按原始顺序拼接结果
        results = []
        for i in range(len(batches)):
            results.extend(results_per_batch[i])
        return results

    def _recognize_batch_direct(self, crops: List[np.ndarray]) -> List[Tuple[str, float]]:
        """单批次直接推理（无流水线开销）"""
        if len(crops) == 1:
            return [self.recognize(crops[0])]
        blob = self._preprocess_batch(crops)
        output = self.session.run(None, {self.input_name: blob})
        return [self._ctc_greedy_decode(output[0][b]) for b in range(len(crops))]

    def predict_iter(self, input, **kwargs):
        """Yield standalone text-recognition results like PaddleOCR 3.x."""
        batch_size = int(kwargs.pop("batch_size", 1))
        if kwargs:
            raise TypeError(f"Unexpected prediction arguments: {sorted(kwargs)}")

        items = list(iter_input_items(input))
        for start in range(0, len(items), max(batch_size, 1)):
            batch_items = items[start : start + max(batch_size, 1)]
            rec_results = self.recognize_batch(
                [item.image for item in batch_items],
                batch_size=max(batch_size, 1),
            )
            for item, (text, score) in zip(batch_items, rec_results):
                yield ModelResult(
                    {
                        "input_path": item.input_path,
                        "page_index": item.page_index,
                        "input_img": item.image,
                        "rec_text": text,
                        "rec_score": float(score),
                    }
                )

    def predict(self, input, **kwargs):
        return list(self.predict_iter(input, **kwargs))

    __call__ = predict_iter
