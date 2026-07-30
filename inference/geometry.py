"""Geometry operators shared by the OCR pipelines."""

from __future__ import annotations

from typing import Iterable, List

import cv2
import numpy as np


def sort_quad_boxes(boxes: Iterable[np.ndarray]) -> List[np.ndarray]:
    """Sort quadrilaterals top-to-bottom and left-to-right like PaddleX."""
    ordered = [np.asarray(box) for box in boxes]
    ordered.sort(key=lambda box: (box[0][1], box[0][0]))
    for i in range(len(ordered) - 1):
        for j in range(i, -1, -1):
            if (
                abs(float(ordered[j + 1][0][1]) - float(ordered[j][0][1])) < 10
                and ordered[j + 1][0][0] < ordered[j][0][0]
            ):
                ordered[j], ordered[j + 1] = ordered[j + 1], ordered[j]
            else:
                break
    return ordered


def sort_poly_boxes(boxes: Iterable[np.ndarray]) -> List[np.ndarray]:
    """Sort arbitrary polygons by their minimum y coordinate."""
    return sorted(
        (np.asarray(box) for box in boxes),
        key=lambda box: float(np.min(box[:, 1])),
    )


def get_minarea_rect_crop(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Perspective-crop a quadrilateral using PaddleX's point ordering."""
    bounding_box = cv2.minAreaRect(np.asarray(points, dtype=np.float32))
    rect_points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda point: point[0])

    if rect_points[1][1] > rect_points[0][1]:
        index_a, index_d = 0, 1
    else:
        index_a, index_d = 1, 0
    if rect_points[3][1] > rect_points[2][1]:
        index_b, index_c = 2, 3
    else:
        index_b, index_c = 3, 2

    ordered = np.asarray(
        [
            rect_points[index_a],
            rect_points[index_b],
            rect_points[index_c],
            rect_points[index_d],
        ],
        dtype=np.float32,
    )
    return get_rotate_crop_image(image, ordered)


def get_rotate_crop_image(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Perspective-transform four ordered points into a horizontal text crop."""
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError(f"Expected four 2D points, got shape {points.shape}")

    crop_width = max(
        1,
        int(max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3]))),
    )
    crop_height = max(
        1,
        int(max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2]))),
    )
    target = np.float32(
        [[0, 0], [crop_width, 0], [crop_width, crop_height], [0, crop_height]]
    )
    transform = cv2.getPerspectiveTransform(points, target)
    crop = cv2.warpPerspective(
        image,
        transform,
        (crop_width, crop_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if crop.shape[0] / float(max(crop.shape[1], 1)) >= 1.5:
        crop = np.rot90(crop)
    return np.ascontiguousarray(crop)


def crop_by_polygon(image: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Crop either a quadrilateral or an arbitrary polygon by min-area rect."""
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(points) < 4:
        return np.empty((0, 0, 3), dtype=image.dtype)
    return get_minarea_rect_crop(image, points)


def points_to_box(points: np.ndarray) -> List[int]:
    """Convert polygon points to an axis-aligned [x1, y1, x2, y2] box."""
    points = np.asarray(points)
    return [
        int(np.min(points[:, 0])),
        int(np.min(points[:, 1])),
        int(np.max(points[:, 0])),
        int(np.max(points[:, 1])),
    ]
