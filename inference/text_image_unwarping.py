"""PaddleOCR-compatible standalone document unwarping model."""

from __future__ import annotations

import os

from ._inputs import iter_input_items
from .ocr_engine import _standalone_model_path
from .providers import resolve_providers
from .results import ImageResult
from .unwarp import DocUnwarper


class TextImageUnwarping:
    def __init__(self, *, model_name=None, model_dir=None, **common_args):
        device = common_args.pop("device", None)
        use_gpu = bool(common_args.pop("use_gpu", True))
        verbose = bool(common_args.pop("verbose", True))
        providers = resolve_providers(device, use_gpu)
        path = _standalone_model_path(model_dir, model_name, "UVDoc")
        self._model_name = model_name or os.path.basename(os.path.dirname(path))
        self.predictor = DocUnwarper(
            model_path=path,
            verbose=verbose,
            providers=providers,
        )

    def predict_iter(self, input):
        for item in iter_input_items(input):
            yield ImageResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": item.image,
                    # Standalone PaddleX model applies DocTrPostProcess's
                    # channel reversal; DocPreprocessor reverses it back.
                    "doctr_img": self.predictor.predict(item.image)[:, :, ::-1],
                }
            )

    def predict(self, input):
        return list(self.predict_iter(input))

    __call__ = predict_iter
