"""PaddleOCR-compatible standalone text-detection model."""

from __future__ import annotations

import os

from .ocr_engine import _component_path
from .providers import resolve_providers
from .text_detector import TextDetector


class TextDetection(TextDetector):
    """Compatibility facade matching ``paddleocr.TextDetection``."""

    def __init__(
        self,
        *,
        limit_side_len=None,
        limit_type=None,
        thresh=None,
        box_thresh=None,
        unclip_ratio=None,
        input_shape=None,
        model_name=None,
        model_dir=None,
        **common_args,
    ):
        device = common_args.pop("device", None)
        use_gpu = bool(common_args.pop("use_gpu", True))
        verbose = bool(common_args.pop("verbose", True))
        providers = resolve_providers(device, use_gpu)
        model_path = _component_path(
            model_dir,
            model_name,
            "det",
            "PP-OCRv6_medium",
        )
        super().__init__(
            model_path=model_path,
            limit_side_len=64 if limit_side_len is None else limit_side_len,
            limit_type=limit_type or "min",
            thresh=0.3 if thresh is None else thresh,
            box_thresh=0.6 if box_thresh is None else box_thresh,
            unclip_ratio=1.5 if unclip_ratio is None else unclip_ratio,
            input_shape=input_shape,
            verbose=verbose,
            providers=providers,
        )
        self._model_name = model_name or os.path.basename(
            os.path.dirname(model_path)
        )

