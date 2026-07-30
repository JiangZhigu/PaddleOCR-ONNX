"""PaddleOCR-compatible standalone text-recognition model."""

from __future__ import annotations

import os

from .ocr_engine import _component_path
from .providers import resolve_providers
from .text_recognizer import TextRecognizer


class TextRecognition(TextRecognizer):
    """Compatibility facade matching ``paddleocr.TextRecognition``."""

    def __init__(
        self,
        *,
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
            "rec",
            "PP-OCRv6_medium",
        )
        super().__init__(
            model_path=model_path,
            dict_path=os.path.join(os.path.dirname(model_path), "inference.yml"),
            input_shape=input_shape,
            verbose=verbose,
            providers=providers,
        )
        self._model_name = model_name or os.path.basename(
            os.path.dirname(model_path)
        )

