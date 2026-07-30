"""
cell_detection - RT-DETR-L 表格单元格检测（ONNX Runtime，无 PaddlePaddle 依赖）

对齐 PaddleX ``DetRunnerPredictor`` 的预处理 / 后处理逻辑，
从表格图片中检测单元格边界框。
"""

import logging
import os

import cv2
import numpy as np
import onnxruntime as ort

from ._inputs import iter_input_items, normalize_image
from .model_auto_download import auto_download_model
from .paths import _get_project_root
from .providers import resolve_providers
from .preprocessing import normalize_hwc
from .results import ModelResult

logger = logging.getLogger(__name__)

# ── 默认模型路径 ──
PROJECT_ROOT = _get_project_root()
_DEFAULT_MODEL = os.path.join(
    PROJECT_ROOT, "models", "RT-DETR-L_wired_table_cell_det", "inference.onnx"
)

# ── 预处理参数（对齐 inference.yml） ──
TARGET_SIZE = (640, 640)  # (w, h)


class CellDetection:
    """RT-DETR-L 表格单元格检测器。

    检测表格图片中的所有单元格（cell）边界框。

    Args:
        model_path: ONNX 模型路径
        model_dir: 模型目录（备选）
        threshold: 检测置信度阈值，默认 0.3
        verbose: 是否打印加载信息
        providers: ONNX Runtime execution providers
    """

    def __init__(
        self,
        model_path: str = "",
        model_name: str = "",
        model_dir: str = "",
        threshold: float = 0.3,
        img_size=None,
        layout_nms=None,
        layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None,
        verbose: bool = True,
        providers: list = None,
        device=None,
        use_gpu=True,
        **common_args,
    ):
        if not model_path:
            if model_dir:
                model_path = os.path.join(model_dir, "inference.onnx")
            elif model_name:
                model_path = os.path.join(
                    PROJECT_ROOT, "models", model_name, "inference.onnx"
                )
            else:
                model_path = _DEFAULT_MODEL
        if not os.path.isfile(model_path):
            auto_download_model(
                model_name or "RT-DETR-L_wired_table_cell_det", model_path
            )
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"单元格检测模型不存在: {model_path}")

        ort.set_default_logger_severity(3)
        if providers is None:
            providers = resolve_providers(device, use_gpu)

        # RT-DETR 的 ONNX 模型不需要特殊选项即可正常推理
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.threshold = threshold

        # 获取输入名称
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        if verbose:
            logger.info("[CellDetection] 输入: %s", [
                (i.name, i.shape) for i in self.session.get_inputs()
            ])
            logger.info("[CellDetection] 输出: %s", [
                (o.name, o.shape) for o in self.session.get_outputs()
            ])

    def detect(
        self,
        img: np.ndarray,
        threshold: float = None,
        *,
        apply_nms: bool = False,
    ) -> tuple:
        """检测表格图片中的单元格。

        Args:
            img: BGR 表格图片 (H, W, 3)
            threshold: 置信度阈值，默认使用实例的 threshold

        Returns:
            tuple: (boxes, scores)
                - boxes: list of [x1, y1, x2, y2]
                - scores: list of float
        """
        if threshold is None:
            threshold = self.threshold
        img = normalize_image(img)
        ori_h, ori_w = img.shape[:2]

        # 预处理
        inputs = self._preprocess(img)

        # ONNX 推理
        outputs = self.session.run(None, inputs)

        # 后处理
        boxes, scores = self._postprocess(
            outputs, ori_w, ori_h, threshold, apply_nms=apply_nms
        )

        return boxes, scores

    def _preprocess(self, img: np.ndarray) -> dict:
        """预处理：BGR→RGB → resize 640×640 → Permute CHW → 构建输入字典

        RT-DETR ONNX 模型输入:
            image: [1, 3, 640, 640] float32
            scale_factor: [1, 2] float32  (h_scale, w_scale)
            im_shape: [1, 2] float32 (h, w)
        """
        ori_h, ori_w = img.shape[:2]

        # 1. BGR → RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 2. Resize 到 [640, 640]（不保持比例，INTER_CUBIC 对齐官方）
        resized = cv2.resize(rgb, TARGET_SIZE, interpolation=cv2.INTER_CUBIC)

        # 3. 归一化: pixel/255 (mean=[0,0,0], std=[1,1,1])
        tensor = normalize_hwc(
            resized, scale=1.0 / 255.0, mean=0.0, std=1.0
        )

        # 3. HWC → CHW → batch
        tensor = np.transpose(tensor, (2, 0, 1))  # [3, 640, 640]
        tensor = np.expand_dims(tensor, axis=0)    # [1, 3, 640, 640]

        # 4. 缩放因子: [h_scale, w_scale]
        h_scale = 640.0 / ori_h
        w_scale = 640.0 / ori_w
        scale_factor = np.array([[h_scale, w_scale]], dtype=np.float32)

        # PaddleX batches the resized ``img_size`` as [h, w]. The exported
        # DETR postprocessor combines this with scale_factor and therefore
        # already emits coordinates in the original crop coordinate system.
        im_shape = np.array([[640.0, 640.0]], dtype=np.float32)

        return {
            "image": tensor,
            "scale_factor": scale_factor,
            "im_shape": im_shape,
        }

    def _postprocess(
        self,
        outputs: list,
        ori_w: int,
        ori_h: int,
        threshold: float,
        *,
        apply_nms: bool = False,
    ) -> tuple:
        """后处理：提取 det_boxes → 坐标缩放回原图 → 阈值过滤 → NMS

        RT-DETR 输出:
            outputs[0]: [N, 6] — [cls_id, score, x1, y1, x2, y2]  (归一化到 640×640)
            outputs[1]: [batch_size] — 每张图的 box 数量
        """
        pred_boxes = outputs[0]  # [N, 6]
        box_nums = outputs[1]    # [batch_size]

        if len(pred_boxes) == 0:
            return [], []

        # 提取第一个 batch 的 boxes（我们一次只推理一张图）
        np_boxes_num = int(box_nums[0]) if len(box_nums) > 0 else len(pred_boxes)
        boxes = pred_boxes[:np_boxes_num]

        # cls_id, score, x1, y1, x2, y2
        result_boxes = []
        result_scores = []

        for box in boxes:
            score = float(box[1])
            if score <= threshold:
                continue
            x1 = box[2]
            y1 = box[3]
            x2 = box[4]
            y2 = box[5]

            # Clamp to image bounds
            x1 = max(0.0, min(float(x1), float(ori_w)))
            y1 = max(0.0, min(float(y1), float(ori_h)))
            x2 = max(0.0, min(float(x2), float(ori_w)))
            y2 = max(0.0, min(float(y2), float(ori_h)))

            if x2 <= x1 or y2 <= y1:
                continue

            result_boxes.append([x1, y1, x2, y2])
            result_scores.append(score)

        if apply_nms:
            result_boxes, result_scores = self._nms(
                result_boxes, result_scores, iou_threshold=0.3
            )

        return result_boxes, result_scores

    def predict_iter(self, input, *, threshold: float = None):
        for item in iter_input_items(input):
            boxes, scores = self.detect(item.image, threshold=threshold)
            yield ModelResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "input_img": item.image,
                    "boxes": [
                        {
                            "cls_id": 0,
                            "label": "cell",
                            "score": float(score),
                            "coordinate": box,
                        }
                        for box, score in zip(boxes, scores)
                    ],
                }
            )

    def predict(self, input, *, threshold: float = None):
        return list(self.predict_iter(input, threshold=threshold))

    __call__ = predict_iter

    @staticmethod
    def _nms(boxes: list, scores: list, iou_threshold: float = 0.3) -> tuple:
        """标准 NMS，按分数降序排序"""
        if len(boxes) == 0:
            return boxes, scores

        boxes_np = np.array(boxes)
        scores_np = np.array(scores)

        x1 = boxes_np[:, 0]
        y1 = boxes_np[:, 1]
        x2 = boxes_np[:, 2]
        y2 = boxes_np[:, 3]
        areas = (x2 - x1) * (y2 - y1)

        order = scores_np.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= iou_threshold)[0]
            order = order[inds + 1]

        return (
            [boxes[i] for i in keep],
            [scores[i] for i in keep],
        )


class TableCellsDetection(CellDetection):
    """PaddleOCR public name for the table-cell detector."""
