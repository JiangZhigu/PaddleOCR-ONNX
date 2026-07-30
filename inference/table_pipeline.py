"""
table_pipeline - 表格识别全管线（结构识别 + 单元格检测 + 修正）

组合 SLANeXt_wired 结构识别和 RT-DETR 单元格检测，
通过 cells_det_results_reprocessing 对齐两个模型的输出。
"""

import logging
from typing import List, Tuple

import numpy as np

from .cell_detection import CellDetection
from .table_recognition import TableStructureRecognition

logger = logging.getLogger(__name__)

# 尝试导入 sklearn（cells_det_results_reprocessing 需要 KMeans）
try:
    from sklearn.cluster import KMeans

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    logger.warning(
        "[TablePipeline] sklearn 未安装，cells_det_results_reprocessing 中的 "
        "KMeans 合并功能不可用，将回退为直接截断策略。"
    )


class TablePipeline:
    """表格识别全管线。

    流程：
    1. SLANeXt_wired → 结构 token（rowspan/colspan）+ 结构 bbox
    2. RT-DETR-L → 单元格检测 bbox
    3. cells_det_results_nms → NMS 去重
    4. cells_det_results_reprocessing → 用结构 token 数校正单元格数
    5. 产出一致的 HTML + 单元格坐标

    Args:
        cell_threshold: 单元格检测置信度阈值（默认 0.3）
        model_dir: 表格结构识别模型目录（传给 TableStructureRecognition）
        cell_det_dir: 单元格检测模型目录（传给 CellDetection）
        verbose: 是否打印加载信息
        providers: ONNX Runtime execution providers
    """

    def __init__(
        self,
        cell_threshold: float = 0.3,
        model_dir: str = "",
        cell_det_dir: str = "",
        verbose: bool = True,
        providers: list = None,
    ):
        self.verbose = verbose

        if verbose:
            logger.info("[TablePipeline] 加载 SLANeXt_wired (结构识别)...")
        self.structure_model = TableStructureRecognition(
            model_type="SLANeXt_wired",
            model_dir=model_dir,
            verbose=verbose,
            providers=providers,
        )

        if verbose:
            logger.info("[TablePipeline] 加载 RT-DETR-L (单元格检测)...")
        self.cell_detector = CellDetection(
            model_dir=cell_det_dir,
            threshold=cell_threshold,
            verbose=verbose,
            providers=providers,
        )

    def recognize(self, img: np.ndarray, ocr_boxes: List[list] = None) -> dict:
        """完整表格识别。

        Args:
            img: BGR 表格图片 (H, W, 3)

        Returns:
            dict:
                - ``html``: HTML 表格字符串
                - ``structure_score``: 结构识别置信度
                - ``cell_bboxes``: 单元格边界框列表 [[x1,y1,x2,y2], ...]
                - ``cell_scores``: 单元格检测置信度
                - ``tokens``: 结构 token 列表
                - ``num_cells``: 结构定义的单元格数
        """
        ori_h, ori_w = img.shape[:2]

        # 1. 结构识别
        if self.verbose:
            logger.info("[TablePipeline] 步骤 1/3: 结构识别...")
        structure_result = self.structure_model.recognize(img)

        # 计算结构定义的单元格数（统计 </td> 和 <td></td>）
        tokens = structure_result["tokens"]
        num_structure_cells = sum(
            1 for t in tokens if t in ("</td>", "<td></td>")
        )

        # 2. 单元格检测
        if self.verbose:
            logger.info("[TablePipeline] 步骤 2/3: 单元格检测...")
        det_boxes, det_scores = self.cell_detector.detect(
            img,
            threshold=self.cell_detector.threshold,
            apply_nms=True,
        )

        if self.verbose:
            logger.info(
                "[TablePipeline] 结构单元格: %d, 检测单元格: %d",
                num_structure_cells, len(det_boxes),
            )

        # 3. 单元格修正（对齐两个模型的输出）
        if self.verbose:
            logger.info("[TablePipeline] 步骤 3/3: 单元格修正...")
        if len(det_boxes) > 0:
            adjusted_boxes, adjusted_scores = self._cells_reprocessing(
                det_boxes,
                det_scores,
                num_structure_cells,
                ocr_boxes=ocr_boxes,
            )
        else:
            adjusted_boxes = []
            adjusted_scores = []

        return {
            "html": structure_result["html"],
            "structure_score": structure_result["structure_score"],
            "cell_bboxes": adjusted_boxes,
            "cell_scores": adjusted_scores,
            "tokens": tokens,
            "num_cells": num_structure_cells,
        }

    def _cells_reprocessing(
        self,
        cell_boxes: List[list],
        cell_scores: List[float],
        target_count: int,
        ocr_boxes: List[list] = None,
    ) -> Tuple[List[list], List[float]]:
        """对齐单元格检测结果与结构定义的单元格数。

        对齐 PaddleX ``cells_det_results_reprocessing`` 逻辑。

        Args:
            cell_boxes: 检测的单元格 [x1,y1,x2,y2]
            cell_scores: 检测置信度
            target_count: 结构 token 定义的单元格数

        Returns:
            adjusted (boxes, scores)
        """
        if target_count <= 0:
            return [], []
        if len(cell_boxes) == 0 and not ocr_boxes:
            return [], []

        # 恰好匹配：直接返回
        if len(cell_boxes) == target_count:
            return cell_boxes, cell_scores

        more_cells = len(cell_boxes) > target_count
        if len(cell_boxes) > target_count:
            indices = np.argsort(cell_scores)[::-1][:target_count]
            cell_boxes = [cell_boxes[i] for i in indices]
            cell_scores = [cell_scores[i] for i in indices]

        # PaddleX supplements missed cells with OCR boxes. Its overlap score is
        # intersection / OCR-box area (despite the helper being named IoU).
        missed_ocr_boxes = []
        for ocr_box in ocr_boxes or []:
            overlap_sum = 0.0
            covered = False
            ox1, oy1, ox2, oy2 = ocr_box
            ocr_area = max((ox2 - ox1) * (oy2 - oy1), 1e-6)
            for cell_box in cell_boxes:
                cx1, cy1, cx2, cy2 = cell_box
                ix1, iy1 = max(ox1, cx1), max(oy1, cy1)
                ix2, iy2 = min(ox2, cx2), min(oy2, cy2)
                overlap = (
                    max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / ocr_area
                )
                if overlap > 0:
                    overlap_sum += overlap
                if overlap >= 0.6 or overlap_sum >= 0.6:
                    covered = True
                    break
            if not covered:
                missed_ocr_boxes.append(list(ocr_box))

        if not missed_ocr_boxes:
            return list(cell_boxes), list(cell_scores)

        def combine_rectangles(rectangles: List[list], count: int) -> List[list]:
            if count <= 0:
                return []
            if count >= len(rectangles) or not _HAS_SKLEARN:
                return [list(box) for box in rectangles]
            centers = np.asarray(
                [
                    [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]
                    for box in rectangles
                ],
                dtype=np.float32,
            )
            labels = KMeans(
                n_clusters=count, random_state=0, n_init="auto"
            ).fit_predict(centers)
            combined = []
            boxes_array = np.asarray(rectangles, dtype=np.float32)
            for label in range(count):
                cluster = boxes_array[labels == label]
                if len(cluster):
                    combined.append(
                        [
                            float(np.min(cluster[:, 0])),
                            float(np.min(cluster[:, 1])),
                            float(np.max(cluster[:, 2])),
                            float(np.max(cluster[:, 3])),
                        ]
                    )
            return combined

        if more_cells:
            final_boxes = combine_rectangles(
                list(cell_boxes) + missed_ocr_boxes, target_count
            )
        else:
            supplements = combine_rectangles(
                missed_ocr_boxes, target_count - len(cell_boxes)
            )
            final_boxes = list(cell_boxes) + supplements

        if len(final_boxes) <= 0.6 * target_count and ocr_boxes:
            final_boxes = combine_rectangles(list(ocr_boxes), target_count)

        # Supplemental OCR boxes do not have detector confidence.
        score_by_box = {
            tuple(round(float(value), 3) for value in box): float(score)
            for box, score in zip(cell_boxes, cell_scores)
        }
        final_scores = [
            score_by_box.get(
                tuple(round(float(value), 3) for value in box), 0.0
            )
            for box in final_boxes
        ]
        return final_boxes, final_scores

    @staticmethod
    def _kmeans_split(
        boxes: List[list],
        scores: List[float],
        target_count: int,
    ) -> Tuple[List[list], List[float]]:
        """用 KMeans 将不足的单元格拆分为 target_count 个。

        思路：将每个检测框中心点聚类成 target_count 个簇，
        每簇的最小包围框作为新单元格。
        """
        if len(boxes) == 0:
            return [], []

        boxes_np = np.array(boxes, dtype=np.float32)

        # 每个框的中心点
        centers = np.column_stack([
            (boxes_np[:, 0] + boxes_np[:, 2]) / 2,
            (boxes_np[:, 1] + boxes_np[:, 3]) / 2,
        ])

        # KMeans 聚类
        k = min(target_count, len(centers))
        kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto")
        labels = kmeans.fit_predict(centers)

        # 每个簇的最小包围框
        result_boxes = []
        result_scores = []
        for i in range(k):
            indices = np.where(labels == i)[0]
            if len(indices) == 0:
                continue
            cluster_boxes = boxes_np[indices]
            x1 = float(np.min(cluster_boxes[:, 0]))
            y1 = float(np.min(cluster_boxes[:, 1]))
            x2 = float(np.max(cluster_boxes[:, 2]))
            y2 = float(np.max(cluster_boxes[:, 3]))
            result_boxes.append([x1, y1, x2, y2])
            result_scores.append(float(np.mean([scores[j] for j in indices])))

        # 如果 KMeans 后还是不足，复制最大的框
        while len(result_boxes) < target_count:
            result_boxes.append(result_boxes[-1].copy())
            result_scores.append(result_scores[-1])

        return result_boxes[:target_count], result_scores[:target_count]

    @staticmethod
    def get_character_dict() -> list:
        """获取 SLANeXt_wired 字符字典"""
        return TableStructureRecognition.get_character_dict("SLANeXt_wired")
