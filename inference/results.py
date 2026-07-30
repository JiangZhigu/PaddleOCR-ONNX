"""Lightweight PaddleX-compatible result objects."""

from __future__ import annotations

import json
import mimetypes
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def to_builtin(value: Any) -> Any:
    """Recursively convert numpy values and result objects to JSON data."""
    if isinstance(value, BaseResult):
        return value._json_payload()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if hasattr(value, "to_dict"):
        return to_builtin(value.to_dict())
    return value


class BaseResult(dict):
    """Dictionary result with the commonly used PaddleX result methods."""

    _json_excluded_keys: frozenset[str] = frozenset()

    def __init__(self, data: Optional[dict] = None):
        super().__init__(data or {})
        self._random_name: Optional[str] = None

    def _json_payload(self) -> dict:
        return {
            key: to_builtin(value)
            for key, value in self.items()
            if key not in self._json_excluded_keys
        }

    @property
    def json(self) -> Dict[str, dict]:
        return {"res": self._json_payload()}

    @property
    def str(self) -> Dict[str, dict]:
        return {"res": self._json_payload()}

    def print(
        self,
        json_format: bool = False,
        indent: int = 4,
        ensure_ascii: bool = False,
        **_: Any,
    ) -> None:
        print(
            json.dumps(
                self._json_payload(),
                indent=indent,
                ensure_ascii=ensure_ascii,
            )
        )

    def _input_stem(self) -> str:
        input_path = self.get("input_path")
        if input_path:
            return Path(input_path).stem
        if self._random_name is None:
            self._random_name = f"{int(time.time())}_{random.randint(1000, 9999)}"
        return self._random_name

    def save_to_json(
        self,
        save_path: str,
        indent: int = 4,
        ensure_ascii: bool = False,
        **_: Any,
    ) -> str:
        path = Path(save_path)
        mime_type, _ = mimetypes.guess_type(str(path))
        if mime_type != "application/json":
            path = path / f"{self._input_stem()}_res.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                self._json_payload(),
                file,
                indent=indent,
                ensure_ascii=ensure_ascii,
            )
        return str(path)

    def save_all(self, save_path: str) -> None:
        self.save_to_json(save_path)


class OCRResult(BaseResult):
    """General OCR pipeline result."""

    _json_excluded_keys = frozenset({"input_img", "vis_fonts"})

    def _json_payload(self) -> dict:
        def convert(value):
            if isinstance(value, BaseResult):
                return value._json_payload()
            if isinstance(value, dict):
                return {
                    key: convert(item)
                    for key, item in value.items()
                    if key not in {
                        "input_img", "output_img", "rot_img", "doctr_img",
                        "vis_fonts",
                    }
                }
            if isinstance(value, (list, tuple)):
                return [convert(item) for item in value]
            return to_builtin(value)

        return {
            key: convert(value)
            for key, value in self.items()
            if key not in self._json_excluded_keys
        }


class DocPreprocessorResult(BaseResult):
    """Document orientation/unwarping pipeline result."""

    _json_excluded_keys = frozenset({"input_img", "rot_img", "output_img"})

    def _json_payload(self) -> dict:
        keys = ("input_path", "page_index", "model_settings", "angle")
        return {key: to_builtin(self.get(key)) for key in keys}


class ModelResult(BaseResult):
    """Result returned by a standalone ONNX model wrapper."""

    _json_excluded_keys = frozenset({"input_img"})


class ImageResult(ModelResult):
    """Standalone image-to-image model result."""

    def _json_payload(self) -> dict:
        payload = super()._json_payload()
        if "doctr_img" in payload:
            payload["doctr_img"] = "..."
        return payload
