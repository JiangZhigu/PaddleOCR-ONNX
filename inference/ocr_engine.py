"""PaddleOCR-compatible OCR pipeline implemented with ONNX Runtime.

The orchestration in this module follows PaddleX's OCR pipeline: document
preprocessing, text detection, polygon sorting/cropping, text-line orientation,
aspect-ratio sorted recognition, score filtering, and result assembly.
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np

from . import paths as _paths
from ._inputs import InputItem, iter_input_items
from .classifier import TextLineClassifier
from .geometry import crop_by_polygon, points_to_box, sort_quad_boxes
from .model_auto_download import auto_download_model
from .providers import get_available_providers, get_cpu_providers
from .results import DocPreprocessorResult, OCRResult
from .text_detector import TextDetector
from .text_recognizer import TextRecognizer
from .unwarp import DocumentPreprocessor

logger = logging.getLogger(__name__)

_PROJECT_ROOT = _paths._get_project_root()
_MODELS_ROOT = os.path.join(_PROJECT_ROOT, "models")
_DEPRECATED_PARAM_NAME_MAPPING = {
    "det_model_dir": "text_detection_model_dir",
    "det_limit_side_len": "text_det_limit_side_len",
    "det_limit_type": "text_det_limit_type",
    "det_db_thresh": "text_det_thresh",
    "det_db_box_thresh": "text_det_box_thresh",
    "det_db_unclip_ratio": "text_det_unclip_ratio",
    "rec_model_dir": "text_recognition_model_dir",
    "rec_batch_num": "text_recognition_batch_size",
    "use_angle_cls": "use_textline_orientation",
    "cls_model_dir": "textline_orientation_model_dir",
    "cls_batch_num": "textline_orientation_batch_size",
}
_SUPPORTED_OCR_VERSIONS = {"PP-OCRv3", "PP-OCRv4", "PP-OCRv5", "PP-OCRv6"}


def _component_path(
    model_dir: Optional[str],
    model_name: Optional[str],
    role: str,
    default_family: str,
) -> str:
    """Resolve PaddleOCR model names/directories to this project's layout."""
    if model_dir:
        direct = os.path.join(model_dir, "inference.onnx")
        nested = os.path.join(model_dir, role, "inference.onnx")
        if os.path.isfile(direct):
            return direct
        if os.path.isfile(nested):
            return nested
        raise FileNotFoundError(
            f"No inference.onnx found for {role!r} under: {model_dir}"
        )

    family = model_name or f"{default_family}_{role}"
    base_name = family
    suffix = f"_{role}"
    if base_name.endswith(suffix):
        base_name = base_name[: -len(suffix)]

    candidates = [
        os.path.join(_MODELS_ROOT, family, "inference.onnx"),
        os.path.join(_MODELS_ROOT, base_name, role, "inference.onnx"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    target = candidates[-1]
    auto_download_model(family, target)
    if not os.path.isfile(target):
        raise FileNotFoundError(f"{role} model not found: {target}")
    return target


def _standalone_model_path(
    model_dir: Optional[str],
    model_name: Optional[str],
    default_name: str,
) -> str:
    if model_dir:
        path = os.path.join(model_dir, "inference.onnx")
    else:
        name = model_name or default_name
        path = os.path.join(_MODELS_ROOT, name, "inference.onnx")
    if not os.path.isfile(path):
        auto_download_model(model_name or default_name, path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return path


class PaddleOCR:
    """PaddleOCR 3.x compatible OCR pipeline backed by ONNX Runtime."""

    def __init__(
        self,
        doc_orientation_classify_model_name=None,
        doc_orientation_classify_model_dir=None,
        doc_unwarping_model_name=None,
        doc_unwarping_model_dir=None,
        text_detection_model_name=None,
        text_detection_model_dir=None,
        textline_orientation_model_name=None,
        textline_orientation_model_dir=None,
        textline_orientation_batch_size=None,
        text_recognition_model_name=None,
        text_recognition_model_dir=None,
        text_recognition_batch_size=None,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        use_textline_orientation=None,
        text_det_limit_side_len=None,
        text_det_limit_type=None,
        text_det_thresh=None,
        text_det_box_thresh=None,
        text_det_unclip_ratio=None,
        text_det_input_shape=None,
        text_rec_score_thresh=None,
        return_word_box=None,
        text_rec_input_shape=None,
        lang=None,
        ocr_version=None,
        **kwargs,
    ):
        if ocr_version is not None and ocr_version not in _SUPPORTED_OCR_VERSIONS:
            raise ValueError(
                f"Invalid OCR version: {ocr_version}. "
                f"Supported values are {sorted(_SUPPORTED_OCR_VERSIONS)}."
            )

        params = {
            "text_detection_model_dir": text_detection_model_dir,
            "text_det_limit_side_len": text_det_limit_side_len,
            "text_det_limit_type": text_det_limit_type,
            "text_det_thresh": text_det_thresh,
            "text_det_box_thresh": text_det_box_thresh,
            "text_det_unclip_ratio": text_det_unclip_ratio,
            "text_recognition_model_dir": text_recognition_model_dir,
            "text_recognition_batch_size": text_recognition_batch_size,
            "use_textline_orientation": use_textline_orientation,
            "textline_orientation_model_dir": textline_orientation_model_dir,
            "textline_orientation_batch_size": textline_orientation_batch_size,
        }
        for old_name, new_name in _DEPRECATED_PARAM_NAME_MAPPING.items():
            if old_name not in kwargs:
                continue
            if params[new_name] is not None:
                raise ValueError(f"`{old_name}` and `{new_name}` are mutually exclusive.")
            warnings.warn(
                f"`{old_name}` is deprecated; use `{new_name}` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            params[new_name] = kwargs.pop(old_name)

        text_detection_model_dir = params["text_detection_model_dir"]
        text_det_limit_side_len = params["text_det_limit_side_len"]
        text_det_limit_type = params["text_det_limit_type"]
        text_det_thresh = params["text_det_thresh"]
        text_det_box_thresh = params["text_det_box_thresh"]
        text_det_unclip_ratio = params["text_det_unclip_ratio"]
        text_recognition_model_dir = params["text_recognition_model_dir"]
        text_recognition_batch_size = params["text_recognition_batch_size"]
        use_textline_orientation = params["use_textline_orientation"]
        textline_orientation_model_dir = params["textline_orientation_model_dir"]
        textline_orientation_batch_size = params["textline_orientation_batch_size"]

        if (
            lang is not None
            and lang not in {"ch", "chinese", "en", "japan", "chinese_cht"}
            and text_recognition_model_dir is None
            and text_recognition_model_name is None
        ):
            warnings.warn(
                f"Local ONNX models do not include a dedicated `{lang}` recognizer; "
                "the configured/default recognition model will be used.",
                stacklevel=2,
            )

        verbose = bool(kwargs.pop("verbose", True))
        use_gpu = bool(kwargs.pop("use_gpu", True))
        device = kwargs.pop("device", None)
        if isinstance(device, str) and device.lower().startswith("cpu"):
            use_gpu = False
        # PaddleOCR base options such as enable_hpi are accepted for API
        # compatibility; ONNX Runtime provider selection is controlled above.
        self._extra_options = dict(kwargs)
        self._providers = (
            get_available_providers() if use_gpu else get_cpu_providers()
        )

        default_family = {
            "PP-OCRv4": "PP-OCRv4_mobile",
            "PP-OCRv5": "PP-OCRv5_mobile",
            "PP-OCRv6": "PP-OCRv6_medium",
        }.get(ocr_version, "PP-OCRv6_medium")
        if ocr_version == "PP-OCRv3":
            warnings.warn(
                "No PP-OCRv3 ONNX export is bundled; PP-OCRv4_mobile will be used.",
                stacklevel=2,
            )
            default_family = "PP-OCRv4_mobile"
        det_path = _component_path(
            text_detection_model_dir,
            text_detection_model_name,
            "det",
            default_family,
        )
        rec_path = _component_path(
            text_recognition_model_dir,
            text_recognition_model_name,
            "rec",
            default_family,
        )

        self._text_det_limit_side_len = int(
            64 if text_det_limit_side_len is None else text_det_limit_side_len
        )
        self._text_det_limit_type = text_det_limit_type or "min"
        self._text_det_max_side_limit = 4000
        self._text_det_thresh = float(
            0.3 if text_det_thresh is None else text_det_thresh
        )
        self._text_det_box_thresh = float(
            0.6 if text_det_box_thresh is None else text_det_box_thresh
        )
        self._text_det_unclip_ratio = float(
            1.5 if text_det_unclip_ratio is None else text_det_unclip_ratio
        )
        self._text_rec_score_thresh = float(
            0.0 if text_rec_score_thresh is None else text_rec_score_thresh
        )
        self._return_word_box = bool(
            False if return_word_box is None else return_word_box
        )
        self._text_recognition_batch_size = max(
            1, int(6 if text_recognition_batch_size is None else text_recognition_batch_size)
        )
        self._textline_orientation_batch_size = max(
            1,
            int(
                1
                if textline_orientation_batch_size is None
                else textline_orientation_batch_size
            ),
        )
        self._use_doc_orientation = (
            True
            if use_doc_orientation_classify is None
            else bool(use_doc_orientation_classify)
        )
        self._use_doc_unwarping = (
            True if use_doc_unwarping is None else bool(use_doc_unwarping)
        )
        self._use_textline_orientation = (
            True
            if use_textline_orientation is None
            else bool(use_textline_orientation)
        )

        self.detector = TextDetector(
            model_path=det_path,
            limit_side_len=self._text_det_limit_side_len,
            limit_type=self._text_det_limit_type,
            max_side_limit=self._text_det_max_side_limit,
            db_thresh=self._text_det_thresh,
            box_thresh=self._text_det_box_thresh,
            unclip_ratio=self._text_det_unclip_ratio,
            input_shape=text_det_input_shape,
            box_type="quad",
            verbose=verbose,
            providers=self._providers,
        )
        self.recognizer = TextRecognizer(
            model_path=rec_path,
            dict_path=os.path.join(os.path.dirname(rec_path), "inference.yml"),
            input_shape=text_rec_input_shape,
            verbose=verbose,
            providers=self._providers,
        )
        self.character_dict = self.recognizer.character_dict

        self._doc_preprocessor: Optional[DocumentPreprocessor] = None
        if self._use_doc_orientation or self._use_doc_unwarping:
            cls_path = (
                _standalone_model_path(
                    doc_orientation_classify_model_dir,
                    doc_orientation_classify_model_name,
                    "PP-LCNet_x1_0_doc_ori",
                )
                if self._use_doc_orientation
                else ""
            )
            unwarp_path = (
                _standalone_model_path(
                    doc_unwarping_model_dir,
                    doc_unwarping_model_name,
                    "UVDoc",
                )
                if self._use_doc_unwarping
                else ""
            )
            self._doc_preprocessor = DocumentPreprocessor(
                use_orientation=self._use_doc_orientation,
                use_unwarp=self._use_doc_unwarping,
                cls_model_path=cls_path,
                doc_model_path=unwarp_path,
                verbose=verbose,
                providers=self._providers,
            )

        self._textline_classifier: Optional[TextLineClassifier] = None
        if self._use_textline_orientation:
            line_path = _standalone_model_path(
                textline_orientation_model_dir,
                textline_orientation_model_name,
                "PP-LCNet_x1_0_textline_ori",
            )
            self._textline_classifier = TextLineClassifier(
                model_path=line_path,
                verbose=verbose,
                providers=self._providers,
            )

        self._model_dir = str(Path(det_path).parent.parent)
        self._processed_image: Optional[np.ndarray] = None
        self._warned_word_box = False

    def _resolve_model_settings(
        self,
        use_doc_orientation_classify,
        use_doc_unwarping,
        use_textline_orientation,
    ) -> dict:
        use_orientation = (
            self._use_doc_orientation
            if use_doc_orientation_classify is None
            else bool(use_doc_orientation_classify)
        )
        use_unwarping = (
            self._use_doc_unwarping
            if use_doc_unwarping is None
            else bool(use_doc_unwarping)
        )
        use_line_orientation = (
            self._use_textline_orientation
            if use_textline_orientation is None
            else bool(use_textline_orientation)
        )
        if (use_orientation or use_unwarping) and self._doc_preprocessor is None:
            raise ValueError(
                "Document preprocessing was enabled at prediction time, but its "
                "models were not initialized."
            )
        if use_orientation and self._doc_preprocessor.classifier is None:
            raise ValueError("Document orientation model was not initialized.")
        if use_unwarping and self._doc_preprocessor.unwarper is None:
            raise ValueError("Document unwarping model was not initialized.")
        if use_line_orientation and self._textline_classifier is None:
            raise ValueError("Text-line orientation model was not initialized.")
        return {
            "use_doc_preprocessor": use_orientation or use_unwarping,
            "use_textline_orientation": use_line_orientation,
            "_use_doc_orientation_classify": use_orientation,
            "_use_doc_unwarping": use_unwarping,
        }

    def _preprocess_document(
        self,
        item: InputItem,
        settings: dict,
    ) -> tuple[np.ndarray, object]:
        if not settings["use_doc_preprocessor"]:
            return item.image, {"output_img": item.image}

        result = next(
            self._doc_preprocessor.predict_iter(
                item.image,
                use_doc_orientation_classify=settings[
                    "_use_doc_orientation_classify"
                ],
                use_doc_unwarping=settings["_use_doc_unwarping"],
            )
        )
        result["input_path"] = item.input_path
        result["page_index"] = item.page_index
        return result["output_img"], result

    def _predict_item(
        self,
        item: InputItem,
        *,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        use_textline_orientation=None,
        text_det_limit_side_len=None,
        text_det_limit_type=None,
        text_det_thresh=None,
        text_det_box_thresh=None,
        text_det_unclip_ratio=None,
        text_rec_score_thresh=None,
        return_word_box=None,
    ) -> OCRResult:
        settings = self._resolve_model_settings(
            use_doc_orientation_classify,
            use_doc_unwarping,
            use_textline_orientation,
        )
        clean_settings = {
            key: value for key, value in settings.items() if not key.startswith("_")
        }
        image, doc_preprocessor_res = self._preprocess_document(item, settings)
        self._processed_image = image

        det_params = {
            "limit_side_len": (
                self._text_det_limit_side_len
                if text_det_limit_side_len is None
                else int(text_det_limit_side_len)
            ),
            "limit_type": text_det_limit_type or self._text_det_limit_type,
            "thresh": (
                self._text_det_thresh
                if text_det_thresh is None
                else float(text_det_thresh)
            ),
            "max_side_limit": self._text_det_max_side_limit,
            "box_thresh": (
                self._text_det_box_thresh
                if text_det_box_thresh is None
                else float(text_det_box_thresh)
            ),
            "unclip_ratio": (
                self._text_det_unclip_ratio
                if text_det_unclip_ratio is None
                else float(text_det_unclip_ratio)
            ),
        }
        score_thresh = (
            self._text_rec_score_thresh
            if text_rec_score_thresh is None
            else float(text_rec_score_thresh)
        )
        word_box = (
            self._return_word_box if return_word_box is None else bool(return_word_box)
        )
        if word_box and not self._warned_word_box:
            warnings.warn(
                "`return_word_box=True` is accepted, but the exported ONNX "
                "recognizers do not expose character positions; word-box fields "
                "will be empty.",
                stacklevel=3,
            )
            self._warned_word_box = True

        boxes = self.detector.detect(
            image,
            limit_side_len=det_params["limit_side_len"],
            limit_type=det_params["limit_type"],
            max_side_limit=det_params["max_side_limit"],
            thresh=det_params["thresh"],
            box_thresh=det_params["box_thresh"],
            unclip_ratio=det_params["unclip_ratio"],
        )
        dt_polys = sort_quad_boxes(boxes)

        filtered_polys: List[np.ndarray] = []
        crops: List[np.ndarray] = []
        for polygon in dt_polys:
            crop = crop_by_polygon(image, polygon)
            if crop.size and crop.shape[0] > 0 and crop.shape[1] > 0:
                filtered_polys.append(np.asarray(polygon))
                crops.append(crop)
        dt_polys = filtered_polys

        if settings["use_textline_orientation"]:
            angles = []
            rotated_crops = []
            for crop in crops:
                angle, _ = self._textline_classifier.classify(crop)
                class_id = 1 if int(angle) == 180 else 0
                angles.append(class_id)
                rotated_crops.append(
                    cv2.rotate(crop, cv2.ROTATE_180)
                    if class_id == 1
                    else crop
                )
            crops = rotated_crops
        else:
            angles = [-1] * len(crops)

        sorted_info = sorted(
            enumerate(crops),
            key=lambda pair: pair[1].shape[1] / float(max(pair[1].shape[0], 1)),
        )
        rec_by_index = [("", 0.0)] * len(crops)
        if sorted_info:
            sorted_results = self.recognizer.recognize_batch(
                [crop for _, crop in sorted_info],
                batch_size=self._text_recognition_batch_size,
            )
            for (original_index, _), rec_result in zip(
                sorted_info, sorted_results
            ):
                rec_by_index[original_index] = rec_result

        rec_texts = []
        rec_scores = []
        rec_polys = []
        for polygon, (text, score) in zip(dt_polys, rec_by_index):
            if float(score) >= score_thresh:
                rec_texts.append(text)
                rec_scores.append(float(score))
                rec_polys.append(polygon)

        result = OCRResult(
            {
                "input_path": item.input_path,
                "page_index": item.page_index,
                "doc_preprocessor_res": doc_preprocessor_res,
                "dt_polys": dt_polys,
                "model_settings": clean_settings,
                "text_det_params": det_params,
                "text_type": "general",
                "textline_orientation_angles": angles,
                "text_rec_score_thresh": score_thresh,
                "return_word_box": word_box,
                "rec_texts": rec_texts,
                "rec_scores": rec_scores,
                "rec_polys": rec_polys,
                "rec_boxes": [points_to_box(poly) for poly in rec_polys],
                "vis_fonts": [],
            }
        )
        if word_box:
            result["text_word"] = []
            result["text_word_region"] = []
            result["text_word_boxes"] = []
        return result

    def predict_iter(
        self,
        input,
        *,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        use_textline_orientation=None,
        text_det_limit_side_len=None,
        text_det_limit_type=None,
        text_det_thresh=None,
        text_det_box_thresh=None,
        text_det_unclip_ratio=None,
        text_rec_score_thresh=None,
        return_word_box=None,
    ) -> Iterator[OCRResult]:
        for item in iter_input_items(input):
            yield self._predict_item(
                item,
                use_doc_orientation_classify=use_doc_orientation_classify,
                use_doc_unwarping=use_doc_unwarping,
                use_textline_orientation=use_textline_orientation,
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_limit_type=text_det_limit_type,
                text_det_thresh=text_det_thresh,
                text_det_box_thresh=text_det_box_thresh,
                text_det_unclip_ratio=text_det_unclip_ratio,
                text_rec_score_thresh=text_rec_score_thresh,
                return_word_box=return_word_box,
            )

    def predict(
        self,
        input,
        *,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        use_textline_orientation=None,
        text_det_limit_side_len=None,
        text_det_limit_type=None,
        text_det_thresh=None,
        text_det_box_thresh=None,
        text_det_unclip_ratio=None,
        text_rec_score_thresh=None,
        return_word_box=None,
    ) -> List[OCRResult]:
        return list(
            self.predict_iter(
                input,
                use_doc_orientation_classify=use_doc_orientation_classify,
                use_doc_unwarping=use_doc_unwarping,
                use_textline_orientation=use_textline_orientation,
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_limit_type=text_det_limit_type,
                text_det_thresh=text_det_thresh,
                text_det_box_thresh=text_det_box_thresh,
                text_det_unclip_ratio=text_det_unclip_ratio,
                text_rec_score_thresh=text_rec_score_thresh,
                return_word_box=return_word_box,
            )
        )

    def ocr(self, img, **kwargs) -> List[OCRResult]:
        warnings.warn(
            "`ocr` is deprecated in PaddleOCR 3.x; use `predict` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.predict(img, **kwargs)

    __call__ = predict_iter

    @property
    def model_info(self) -> dict:
        return {
            "model_dir": self._model_dir,
            "model_name": os.path.basename(self._model_dir),
            "det_model": os.path.basename(self.detector._model_path),
            "rec_model": os.path.basename(self.recognizer._model_path),
            "dict_chars": len(self.character_dict),
        }

    @property
    def processed_image(self) -> Optional[np.ndarray]:
        return self._processed_image


class PaddleOCR_ONNX(PaddleOCR):
    """Backward-compatible facade for the project's original API.

    ``ocr``/``predict`` return one flat list of ``box/text/confidence`` items.
    New code should use :class:`PaddleOCR`, whose results match PaddleOCR 3.x.
    """

    def __init__(
        self,
        model_dir: str = "",
        det_thresh: float = 0.2,
        det_box_thresh: float = 0.45,
        use_angle_cls: bool = False,
        auto_orient: bool = False,
        auto_unwarp: bool = False,
        use_gpu: bool = True,
        verbose: bool = True,
    ):
        if model_dir:
            det_dir = os.path.join(model_dir, "det")
            rec_dir = os.path.join(model_dir, "rec")
        else:
            legacy_paths = _paths._default_paths()
            det_dir = os.path.dirname(legacy_paths["det_onnx"])
            rec_dir = os.path.dirname(legacy_paths["rec_onnx"])
        super().__init__(
            text_detection_model_dir=det_dir,
            text_recognition_model_dir=rec_dir,
            use_doc_orientation_classify=bool(use_angle_cls or auto_orient),
            use_doc_unwarping=bool(auto_unwarp),
            use_textline_orientation=False,
            text_det_limit_side_len=736,
            text_det_limit_type="min",
            text_det_thresh=det_thresh,
            text_det_box_thresh=det_box_thresh,
            text_det_unclip_ratio=1.5,
            text_recognition_batch_size=8,
            use_gpu=use_gpu,
            verbose=verbose,
        )

    @staticmethod
    def _legacy_lines(result: OCRResult) -> List[dict]:
        return [
            {
                "box": np.asarray(poly).tolist(),
                "text": text,
                "confidence": float(score),
            }
            for poly, text, score in zip(
                result["rec_polys"],
                result["rec_texts"],
                result["rec_scores"],
            )
        ]

    def ocr(self, img: np.ndarray) -> List[dict]:
        item = next(iter_input_items(img))
        return self._legacy_lines(self._predict_item(item))

    predict = ocr

    def predict_file(self, image_path: str) -> List[dict]:
        result = next(super().predict_iter(image_path))
        return self._legacy_lines(result)


PPOCREngine = PaddleOCR_ONNX
