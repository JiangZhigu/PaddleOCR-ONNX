"""Input sampling helpers compatible with PaddleX image pipelines.

The public PaddleOCR APIs accept a single image/path, a list of them, a
directory, and multi-page PDF/TIFF documents.  The ONNX implementation keeps
that contract without importing PaddleX.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Union
from urllib.parse import urlparse
from urllib.request import urlopen

import cv2
import numpy as np


_IMAGE_SUFFIXES = {
    ".bmp", ".dib", ".jpeg", ".jpg", ".png", ".webp",
    ".pbm", ".pgm", ".ppm", ".pnm", ".sr", ".ras",
}
_TIFF_SUFFIXES = {".tif", ".tiff"}
_PDF_SUFFIXES = {".pdf"}


@dataclass(frozen=True)
class InputItem:
    """One decoded image and its document metadata."""

    image: np.ndarray
    input_path: Optional[str] = None
    page_index: Optional[int] = None
    page_count: Optional[int] = None


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize an ndarray to a contiguous uint8 BGR image."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(image).__name__}")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(f"Invalid image shape: {image.shape}")

    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            max_value = float(np.nanmax(image)) if image.size else 0.0
            scale = 255.0 if max_value <= 1.0 else 1.0
            image = np.nan_to_num(image * scale, nan=0.0, posinf=255.0, neginf=0.0)
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.shape[2] != 3:
        raise ValueError(f"Expected 1, 3, or 4 channels, got {image.shape[2]}")
    return np.ascontiguousarray(image)


def _decode_image_bytes(data: bytes, source: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to decode image: {source}")
    return normalize_image(image)


def _read_image(path: Path) -> np.ndarray:
    # cv2.imread can fail on some Windows paths containing non-ASCII text.
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise FileNotFoundError(f"Unable to read image: {path}") from exc
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return normalize_image(image)


def _iter_pdf(path: Path) -> Iterator[InputItem]:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PDF input requires PyMuPDF (`pip install PyMuPDF`).") from exc

    document = fitz.open(str(path))
    page_count = len(document)
    try:
        for page_index, page in enumerate(document):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
            rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
            if pixmap.n == 4:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR)
            else:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            yield InputItem(
                normalize_image(bgr), str(path), page_index, page_count
            )
    finally:
        document.close()


def _iter_tiff(path: Path) -> Iterator[InputItem]:
    try:
        from PIL import Image, ImageSequence
    except ImportError as exc:
        raise RuntimeError("TIFF input requires Pillow.") from exc

    with Image.open(path) as image:
        page_count = getattr(image, "n_frames", 1)
        for page_index, frame in enumerate(ImageSequence.Iterator(image)):
            rgb = np.asarray(frame.convert("RGB"))
            yield InputItem(
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                str(path),
                page_index,
                page_count,
            )


def _is_url(value: str) -> bool:
    return urlparse(value).scheme.lower() in {"http", "https"}


def _iter_path(value: str) -> Iterator[InputItem]:
    if _is_url(value):
        suffix = Path(urlparse(value).path).suffix.lower()
        if suffix in _PDF_SUFFIXES or suffix in _TIFF_SUFFIXES:
            raise ValueError("Remote PDF/TIFF inputs are not supported by the ONNX sampler.")
        with urlopen(value, timeout=30) as response:
            yield InputItem(_decode_image_bytes(response.read(), value), value)
        return

    path = Path(value).expanduser()
    if path.is_dir():
        supported = _IMAGE_SUFFIXES | _TIFF_SUFFIXES | _PDF_SUFFIXES
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in supported)
        if not files:
            raise FileNotFoundError(f"No supported image or PDF files found in: {path}")
        for file_path in files:
            yield from _iter_path(str(file_path))
        return
    if not path.is_file():
        raise FileNotFoundError(f"Input does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix in _PDF_SUFFIXES:
        yield from _iter_pdf(path)
    elif suffix in _TIFF_SUFFIXES:
        yield from _iter_tiff(path)
    elif suffix in _IMAGE_SUFFIXES:
        yield InputItem(_read_image(path), str(path))
    else:
        raise ValueError(f"Unsupported input file type: {path.suffix or '<none>'}")


InputType = Union[str, np.ndarray, Iterable[Union[str, np.ndarray]]]


def iter_input_items(input_value: InputType) -> Iterator[InputItem]:
    """Yield decoded inputs in the same order as PaddleX's image sampler."""
    if isinstance(input_value, np.ndarray):
        yield InputItem(normalize_image(input_value))
        return
    if isinstance(input_value, str):
        yield from _iter_path(input_value)
        return
    if isinstance(input_value, Iterable):
        for item in input_value:
            if isinstance(item, (str, np.ndarray)):
                yield from iter_input_items(item)
            else:
                raise TypeError(
                    "Input lists may only contain paths/URLs or numpy arrays; "
                    f"got {type(item).__name__}"
                )
        return
    raise TypeError(
        "Input must be a path/URL, numpy array, or a list of those values; "
        f"got {type(input_value).__name__}"
    )
