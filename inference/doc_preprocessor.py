"""PaddleOCR-compatible document preprocessing pipeline."""

from __future__ import annotations

from .ocr_engine import _standalone_model_path
from .providers import resolve_providers
from .unwarp import DocumentPreprocessor


class DocPreprocessor(DocumentPreprocessor):
    def __init__(
        self,
        doc_orientation_classify_model_name=None,
        doc_orientation_classify_model_dir=None,
        doc_unwarping_model_name=None,
        doc_unwarping_model_dir=None,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        **kwargs,
    ):
        device = kwargs.pop("device", None)
        use_gpu = bool(kwargs.pop("use_gpu", True))
        verbose = bool(kwargs.pop("verbose", True))
        providers = resolve_providers(device, use_gpu)
        use_orientation = (
            True
            if use_doc_orientation_classify is None
            else bool(use_doc_orientation_classify)
        )
        use_unwarping = (
            True if use_doc_unwarping is None else bool(use_doc_unwarping)
        )
        cls_path = (
            _standalone_model_path(
                doc_orientation_classify_model_dir,
                doc_orientation_classify_model_name,
                "PP-LCNet_x1_0_doc_ori",
            )
            if use_orientation
            else ""
        )
        unwarp_path = (
            _standalone_model_path(
                doc_unwarping_model_dir,
                doc_unwarping_model_name,
                "UVDoc",
            )
            if use_unwarping
            else ""
        )
        super().__init__(
            use_orientation=use_orientation,
            use_unwarp=use_unwarping,
            cls_model_path=cls_path,
            doc_model_path=unwarp_path,
            verbose=verbose,
            providers=providers,
        )


__all__ = ["DocPreprocessor", "DocumentPreprocessor"]
