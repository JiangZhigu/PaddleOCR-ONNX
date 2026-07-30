"""PaddleOCR text-line orientation classification facade."""

from __future__ import annotations

import os

from .classifier import TextLineClassifier
from .ocr_engine import _standalone_model_path
from .providers import resolve_providers


class TextLineOrientationClassification(TextLineClassifier):
    def __init__(
        self,
        *,
        topk=None,
        model_name=None,
        model_dir=None,
        **common_args,
    ):
        device = common_args.pop("device", None)
        use_gpu = bool(common_args.pop("use_gpu", True))
        verbose = bool(common_args.pop("verbose", True))
        providers = resolve_providers(device, use_gpu)
        path = _standalone_model_path(
            model_dir,
            model_name,
            "PP-LCNet_x1_0_textline_ori",
        )
        super().__init__(model_path=path, verbose=verbose, providers=providers)
        self.topk = 1 if topk is None else int(topk)
        self._model_name = model_name or os.path.basename(os.path.dirname(path))

    def predict_iter(self, input, *, topk=None):
        return super().predict_iter(
            input, topk=self.topk if topk is None else topk
        )

    def predict(self, input, *, topk=None):
        return list(self.predict_iter(input, topk=topk))

    __call__ = predict_iter

# PaddleOCR's public spelling uses ``TextLine``; keep the older compact
# spelling as a harmless compatibility alias.
TextlineOrientationClassification = TextLineOrientationClassification
