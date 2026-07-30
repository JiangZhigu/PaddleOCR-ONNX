"""
det_postprocess - DB（Differentiable Binarization）后处理

从概率图中提取文本框，对齐 PaddleOCR DBPostProcess 实现。
使用 pyclipper 进行 unclip 操作。
"""

from typing import List, Tuple

import cv2
import numpy as np
import pyclipper


class DBPostProcess:
    """从概率图中提取文本框，对齐 PaddleOCR DBPostProcess 实现。

    使用 pyclipper 进行 unclip 操作。

    Args:
        thresh: 二值化阈值，默认 0.3
        box_thresh: 文本框置信度阈值，默认 0.7
        max_candidates: 最大候选框数，默认 1000
        unclip_ratio: unclip 扩张比例，默认 2.0
    """

    def __init__(
        self,
        thresh: float = 0.3,
        box_thresh: float = 0.7,
        max_candidates: int = 1000,
        unclip_ratio: float = 2.0,
        use_dilation: bool = False,
        score_mode: str = "fast",
        box_type: str = "quad",
    ):
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.min_size = 3
        if score_mode not in {"fast", "slow"}:
            raise ValueError("score_mode must be 'fast' or 'slow'")
        if box_type not in {"quad", "poly"}:
            raise ValueError("box_type must be 'quad' or 'poly'")
        self.use_dilation = bool(use_dilation)
        self.score_mode = score_mode
        self.box_type = box_type

    @staticmethod
    def _get_mini_boxes(contour: np.ndarray) -> Tuple[list, float]:
        """用最小外接矩形获取 4 个角点"""
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        points = sorted(box.tolist(), key=lambda p: p[0])
        i1, i4 = (0, 1) if points[1][1] > points[0][1] else (1, 0)
        i2, i3 = (2, 3) if points[3][1] > points[2][1] else (3, 2)
        return [points[i1], points[i2], points[i3], points[i4]], min(rect[1])

    @staticmethod
    def _box_score_fast(bitmap: np.ndarray, box: np.ndarray) -> float:
        """计算文本框内的平均概率值作为置信度"""
        h, w = bitmap.shape[:2]
        box = box.copy()
        xmin = max(0, min(int(np.floor(box[:, 0].min())), w - 1))
        xmax = max(0, min(int(np.ceil(box[:, 0].max())), w - 1))
        ymin = max(0, min(int(np.floor(box[:, 1].min())), h - 1))
        ymax = max(0, min(int(np.ceil(box[:, 1].max())), h - 1))

        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] -= xmin
        box[:, 1] -= ymin
        cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
        return cv2.mean(bitmap[ymin:ymax + 1, xmin:xmax + 1], mask)[0]

    @staticmethod
    def _box_score_slow(bitmap: np.ndarray, contour: np.ndarray) -> float:
        """Compute the mean probability inside the original contour."""
        h, w = bitmap.shape[:2]
        contour = np.asarray(contour).copy().reshape(-1, 2)
        xmin = int(np.clip(np.min(contour[:, 0]), 0, w - 1))
        xmax = int(np.clip(np.max(contour[:, 0]), 0, w - 1))
        ymin = int(np.clip(np.min(contour[:, 1]), 0, h - 1))
        ymax = int(np.clip(np.max(contour[:, 1]), 0, h - 1))
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        contour[:, 0] -= xmin
        contour[:, 1] -= ymin
        cv2.fillPoly(mask, contour.reshape(1, -1, 2).astype(np.int32), 1)
        return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]

    def _unclip(self, box: np.ndarray, unclip_ratio: float = None) -> np.ndarray:
        """使用 pyclipper 进行多边形扩张"""
        area = cv2.contourArea(box)
        length = cv2.arcLength(box, True)
        if length <= 0:
            return np.empty((0, 2), dtype=np.float32)
        ratio = self.unclip_ratio if unclip_ratio is None else unclip_ratio
        distance = area * ratio / length

        offset = pyclipper.PyclipperOffset()
        offset.AddPath(
            np.asarray(box).reshape(-1, 2).tolist(),
            pyclipper.JT_ROUND,
            pyclipper.ET_CLOSEDPOLYGON,
        )
        expanded = offset.Execute(distance)
        return np.asarray(expanded)

    def boxes_from_bitmap(
        self, pred: np.ndarray, bitmap: np.ndarray,
        dest_width: int, dest_height: int,
        box_thresh: float = None,
        unclip_ratio: float = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """从二值图中提取文本框列表"""
        height, width = bitmap.shape
        width_scale = dest_width / width
        height_scale = dest_height / height

        contours, _ = cv2.findContours(
            (bitmap * 255).astype(np.uint8),
            cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE,
        )

        num_contours = min(len(contours), self.max_candidates)
        boxes, scores = [], []
        for idx in range(num_contours):
            contour = contours[idx]
            pts, sside = self._get_mini_boxes(contour)
            if sside < self.min_size:
                continue
            pts = np.array(pts, dtype=np.float32)

            score = (
                self._box_score_fast(pred, pts.reshape(-1, 2))
                if self.score_mode == "fast"
                else self._box_score_slow(pred, contour)
            )
            threshold = self.box_thresh if box_thresh is None else box_thresh
            if threshold > score:
                continue

            box = self._unclip(pts, unclip_ratio)
            if len(box) != 1:
                continue
            box = box.reshape(-1, 1, 2)
            box, sside = self._get_mini_boxes(box)
            if sside < self.min_size + 2:
                continue

            box = np.array(box, dtype=np.float32)
            for i in range(box.shape[0]):
                box[i, 0] = max(0, min(round(box[i, 0] * width_scale), dest_width))
                box[i, 1] = max(0, min(round(box[i, 1] * height_scale), dest_height))

            boxes.append(box.astype(np.int32))
            scores.append(float(score))
        return boxes, scores

    def polygons_from_bitmap(
        self,
        pred: np.ndarray,
        bitmap: np.ndarray,
        dest_width: int,
        dest_height: int,
        box_thresh: float = None,
        unclip_ratio: float = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Decode arbitrary polygons, used by the seal text detector."""
        height, width = bitmap.shape
        width_scale = dest_width / width
        height_scale = dest_height / height
        contours, _ = cv2.findContours(
            (bitmap * 255).astype(np.uint8),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        threshold = self.box_thresh if box_thresh is None else box_thresh
        boxes, scores = [], []
        for contour in contours[: self.max_candidates]:
            epsilon = 0.002 * cv2.arcLength(contour, True)
            points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            if len(points) < 4:
                continue
            score = self._box_score_fast(pred, points)
            if score < threshold:
                continue
            expanded = self._unclip(points, unclip_ratio)
            if len(expanded) != 1:
                continue
            expanded = expanded.reshape(-1, 2)
            if not len(expanded):
                continue
            _, short_side = self._get_mini_boxes(expanded.reshape(-1, 1, 2))
            if short_side < self.min_size + 2:
                continue
            expanded = expanded.astype(np.float32)
            expanded[:, 0] = np.clip(
                np.round(expanded[:, 0] * width_scale), 0, dest_width
            )
            expanded[:, 1] = np.clip(
                np.round(expanded[:, 1] * height_scale), 0, dest_height
            )
            boxes.append(expanded.astype(np.int32))
            scores.append(float(score))
        return boxes, scores

    def __call__(
        self, pred: np.ndarray,
        shape_list: List[Tuple[int, int, float, float]],
        thresh: float = None,
        box_thresh: float = None,
        unclip_ratio: float = None,
    ) -> List[List[np.ndarray]]:
        """主入口：pred [B,1,H,W] → 文本框列表"""
        if len(pred.shape) == 4:
            pred = pred[:, 0, :, :]
        threshold = self.thresh if thresh is None else thresh
        segmentation = pred > threshold
        result = []
        for bi in range(pred.shape[0]):
            src_h, src_w, _, _ = shape_list[bi]
            bitmap = segmentation[bi]
            if self.use_dilation:
                bitmap = cv2.dilate(
                    bitmap.astype(np.uint8), np.array([[1, 1], [1, 1]])
                )
            decoder = (
                self.polygons_from_bitmap
                if self.box_type == "poly"
                else self.boxes_from_bitmap
            )
            boxes, _ = decoder(
                pred[bi],
                bitmap,
                src_w,
                src_h,
                box_thresh,
                unclip_ratio,
            )
            result.append(boxes)
        return result

    def process(
        self,
        pred: np.ndarray,
        shape: Tuple[int, int, float, float],
        *,
        thresh: float = None,
        box_thresh: float = None,
        unclip_ratio: float = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Decode one probability map and preserve per-box scores."""
        if pred.ndim == 3:
            pred = pred[0]
        threshold = self.thresh if thresh is None else thresh
        bitmap = pred > threshold
        if self.use_dilation:
            bitmap = cv2.dilate(
                bitmap.astype(np.uint8), np.array([[1, 1], [1, 1]])
            )
        src_h, src_w, _, _ = shape
        decoder = (
            self.polygons_from_bitmap
            if self.box_type == "poly"
            else self.boxes_from_bitmap
        )
        return decoder(
            pred, bitmap, src_w, src_h, box_thresh, unclip_ratio
        )
