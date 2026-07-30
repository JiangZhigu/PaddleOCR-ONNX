"""Small preprocessing primitives mirroring PaddleX's OpenCV operators."""

from __future__ import annotations

import cv2
import numpy as np


def normalize_hwc(image, *, scale=1.0 / 255.0, mean=0.0, std=1.0):
    """Apply PaddleX ``Normalize`` channel by channel in float32."""
    if isinstance(mean, (int, float)):
        mean = [float(mean)] * image.shape[2]
    else:
        mean = [float(value) for value in mean]
    if isinstance(std, (int, float)):
        std = [float(std)] * image.shape[2]
    else:
        std = [float(value) for value in std]
    alpha = [scale / std[index] for index in range(len(std))]
    beta = [-mean[index] / std[index] for index in range(len(std))]
    channels = list(cv2.split(image))
    for index in range(image.shape[2]):
        channels[index] = channels[index].astype(np.float32)
        channels[index] *= alpha[index]
        channels[index] += beta[index]
    return cv2.merge(channels)
