"""
seal_recognition - 印章识别 ONNX Runtime 推理

对齐 PaddleX 印章识别产线的预处理/后处理逻辑。
包括印章区域的文本检测（DB-based）和文本识别。

印章检测使用与通用文本检测相同的 DB 架构，但参数针对印章场景优化：
- 较小阈值（印章文字较淡）
- min 模式限制（印章区域较小，按最小边限制）
- 较小的 unclip_ratio（避免过度扩张）
"""

import logging
import os

import numpy as np
import onnxruntime as ort

from ._inputs import iter_input_items
from .text_detector import TextDetector
from .text_recognizer import TextRecognizer
from .paths import _get_project_root
from .model_auto_download import auto_download_model
from .providers import resolve_providers
from .geometry import crop_by_polygon, sort_poly_boxes
from .ocr_engine import _component_path
from .results import ModelResult, OCRResult

logger = logging.getLogger(__name__)

# ── 默认模型路径 ──
PROJECT_ROOT = _get_project_root()
_DEFAULT_SEAL_DET = os.path.join(PROJECT_ROOT, "models", "PP-OCRv4_server_seal", "det", "inference.onnx")


class SealTextDetection:
    """印章文本检测器。

    基于 DB 算法，使用针对印章场景优化的参数。

    Args:
        model_path: ONNX 模型路径
        model_dir: 模型目录（备选）
        limit_side_len: 限制边长，默认 736
        limit_type: 限制模式 ("min" / "max")，印章用 min
        thresh: 二值化阈值
        box_thresh: 文本框置信度阈值
        unclip_ratio: 扩张比例
        verbose: 是否打印加载信息
        providers: ONNX Runtime execution providers
    """

    def __init__(
        self,
        model_path: str = "",
        model_name: str = "",
        model_dir: str = "",
        limit_side_len: int = 736,
        limit_type: str = "min",
        thresh: float = 0.2,
        box_thresh: float = 0.6,
        unclip_ratio: float = 0.5,
        verbose: bool = True,
        providers: list = None,
        device=None,
        use_gpu=True,
        **common_args,
    ):
        if not model_path:
            if model_dir:
                model_path = os.path.join(model_dir, "inference.onnx")
            else:
                model_path = _DEFAULT_SEAL_DET
        if not os.path.isfile(model_path):
            auto_download_model(model_name or "PP-OCRv4_server_seal_det", model_path)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"印章检测模型不存在: {model_path}")

        ort.set_default_logger_severity(3)
        if providers is None:
            providers = resolve_providers(device, use_gpu)
        self.session = ort.InferenceSession(model_path, providers=providers)

        self.input_name = self.session.get_inputs()[0].name
        self.limit_side_len = limit_side_len
        self.limit_type = limit_type
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio

        # 复用 TextDetector 的后处理逻辑
        self._detector_proxy = TextDetector(
            model_path=model_path,
            db_thresh=thresh,
            box_thresh=box_thresh,
            max_candidates=1000,
            unclip_ratio=unclip_ratio,
            limit_side_len=limit_side_len,
            limit_type=limit_type,
            box_type="poly",
            verbose=False,
            providers=providers,
        )

        if verbose:
            logger.info("[SealDetect] 输入: %s", self.session.get_inputs()[0])
            logger.info("[SealDetect] 使用 provider: %s", self.session.get_providers()[0])
            logger.info("[SealDetect] limit_side_len=%d limit_type=%s", limit_side_len, limit_type)

    def detect(self, img: np.ndarray, **kwargs) -> list:
        """检测印章图片中的文本区域。

        Args:
            img: BGR 图片 (H, W, 3)

        Returns:
            list[np.ndarray]: 文本框坐标列表，每个框为 [N, 2] 形状
        """
        return self._detector_proxy.detect(
            img,
            limit_side_len=kwargs.get("seal_det_limit_side_len", self.limit_side_len),
            limit_type=kwargs.get("seal_det_limit_type", self.limit_type),
            thresh=kwargs.get("seal_det_thresh", self.thresh),
            box_thresh=kwargs.get("seal_det_box_thresh", self.box_thresh),
            unclip_ratio=kwargs.get("seal_det_unclip_ratio", self.unclip_ratio),
        )

    def predict_iter(self, input, **kwargs):
        for item in iter_input_items(input):
            yield from self._detector_proxy.predict_iter(item.image, **kwargs)

    def predict(self, input, **kwargs):
        return list(self.predict_iter(input, **kwargs))

    __call__ = predict_iter


class SealRecognition:
    """印章识别产线：检测 + 识别。

    Args:
        det_model_path: 印章检测模型路径
        rec_model_dir: 识别模型目录（复用通用 OCR 识别模型）
        seal_det_limit_side_len: 印章检测限边
        seal_det_thresh: 印章检测二值化阈值
        seal_det_box_thresh: 印章检测框阈值
        seal_det_unclip_ratio: 印章检测扩张比
        seal_rec_score_thresh: 识别置信度阈值
        verbose: 是否打印加载信息
        providers: ONNX Runtime execution providers
    """

    def __init__(
        self,
        det_model_path: str = "",
        rec_model_dir: str = "",
        seal_det_limit_side_len: int = 736,
        seal_det_limit_type: str = "min",
        seal_det_thresh: float = 0.2,
        seal_det_box_thresh: float = 0.6,
        seal_det_unclip_ratio: float = 0.5,
        seal_rec_score_thresh: float = 0.0,
        verbose: bool = True,
        providers: list = None,
        seal_text_detection_model_name=None,
        seal_text_detection_model_dir=None,
        text_recognition_model_name=None,
        text_recognition_model_dir=None,
        text_recognition_batch_size=None,
        device=None,
        use_gpu=True,
        **common_args,
    ):
        if seal_text_detection_model_dir and not det_model_path:
            det_model_path = os.path.join(
                seal_text_detection_model_dir, "inference.onnx"
            )
        elif seal_text_detection_model_name and not det_model_path:
            det_model_path = _component_path(
                None,
                seal_text_detection_model_name,
                "det",
                "PP-OCRv4_server_seal",
            )
        if text_recognition_model_dir and not rec_model_dir:
            rec_model_dir = text_recognition_model_dir
        elif text_recognition_model_name and not rec_model_dir:
            rec_model_dir = os.path.dirname(
                _component_path(
                    None,
                    text_recognition_model_name,
                    "rec",
                    "PP-OCRv6_medium",
                )
            )
        if providers is None:
            providers = resolve_providers(device, use_gpu)
        self.detector = SealTextDetection(
            model_path=det_model_path,
            model_name=seal_text_detection_model_name or "",
            limit_side_len=seal_det_limit_side_len,
            limit_type=seal_det_limit_type,
            thresh=seal_det_thresh,
            box_thresh=seal_det_box_thresh,
            unclip_ratio=seal_det_unclip_ratio,
            verbose=verbose,
            providers=providers,
        )
        if rec_model_dir and os.path.isfile(
            os.path.join(rec_model_dir, "inference.onnx")
        ):
            self.recognizer = TextRecognizer(
                model_path=os.path.join(rec_model_dir, "inference.onnx"),
                dict_path=os.path.join(rec_model_dir, "inference.yml"),
                verbose=verbose,
                providers=providers,
            )
        else:
            self.recognizer = TextRecognizer(
                model_dir=rec_model_dir,
                verbose=verbose,
                providers=providers,
            )
        self.score_thresh = seal_rec_score_thresh

    def recognize(self, img: np.ndarray, **kwargs) -> list:
        """对印章图片执行完整 OCR。

        Args:
            img: BGR 印章区域图片

        Returns:
            list[dict]: 每个元素包含 ``text``, ``confidence``, ``box``
        """
        boxes = sort_poly_boxes(self.detector.detect(img, **kwargs))
        crops = []
        valid_boxes = []
        for box in boxes:
            if box.shape[0] < 4:
                continue
            crop = crop_by_polygon(img, box)
            if crop.size:
                crops.append(crop)
                valid_boxes.append(box)
        rec_results = self.recognizer.recognize_batch(crops, batch_size=8)
        results = []
        for box, (text, confidence) in zip(valid_boxes, rec_results):
            score_thresh = kwargs.get(
                "seal_rec_score_thresh", self.score_thresh
            )
            if confidence >= score_thresh:
                results.append({
                    "text": text,
                    "confidence": round(confidence, 4),
                    "box": box.tolist(),
                })
        return results

    def predict_iter(
        self,
        input,
        *,
        seal_rec_score_thresh=None,
        **kwargs,
    ):
        score_thresh = (
            self.score_thresh
            if seal_rec_score_thresh is None
            else float(seal_rec_score_thresh)
        )
        for item in iter_input_items(input):
            lines = self.recognize(item.image, **kwargs)
            lines = [
                line for line in lines
                if float(line["confidence"]) >= score_thresh
            ]
            polys = [line["box"] for line in lines]
            yield OCRResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": item.image,
                    "dt_polys": polys,
                    "rec_polys": polys,
                    "rec_texts": [line["text"] for line in lines],
                    "rec_scores": [line["confidence"] for line in lines],
                    "text_type": "seal",
                    "text_rec_score_thresh": score_thresh,
                }
            )

    def predict(self, input, **kwargs):
        return list(self.predict_iter(input, **kwargs))

    __call__ = predict_iter

    @staticmethod
    def _crop_rotated_box(img: np.ndarray, box: np.ndarray) -> np.ndarray:
        """根据旋转框裁剪并矫正图片区域"""
        import cv2
        rect = cv2.minAreaRect(box.astype(np.float32))
        box_pts = cv2.boxPoints(rect)
        box_pts = np.intp(box_pts)

        width = int(rect[1][0]) if rect[1][0] > 0 else 1
        height = int(rect[1][1]) if rect[1][1] > 0 else 1

        src_pts = box_pts.astype(np.float32)
        dst_pts = np.array([[0, height - 1], [0, 0], [width - 1, 0], [width - 1, height - 1]],
                           dtype=np.float32)

        # 确保点顺序正确
        if width < height:
            src_pts = src_pts[[1, 2, 3, 0]]
            width, height = height, width

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        return cv2.warpPerspective(img, M, (width, height))
