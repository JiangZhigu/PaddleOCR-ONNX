"""PaddleOCR-compatible table recognition v2 pipeline."""

from __future__ import annotations

import os

from ._inputs import InputItem, iter_input_items
from .layout_detection import LayoutDetection
from .ocr_engine import PaddleOCR
from .paths import _get_project_root
from .providers import resolve_providers
from .results import BaseResult
from .table_pipeline import TablePipeline


class TableRecognitionPipelineV2:
    """Table-recognition facade using the project's available ONNX models.

    The wired structure/cell path is fully local. Parameters for unavailable
    wireless/table-classification exports are accepted to keep the public call
    contract compatible with PaddleOCR.
    """

    def __init__(
        self,
        layout_detection_model_name=None,
        layout_detection_model_dir=None,
        table_classification_model_name=None,
        table_classification_model_dir=None,
        wired_table_structure_recognition_model_name=None,
        wired_table_structure_recognition_model_dir=None,
        wireless_table_structure_recognition_model_name=None,
        wireless_table_structure_recognition_model_dir=None,
        wired_table_cells_detection_model_name=None,
        wired_table_cells_detection_model_dir=None,
        wireless_table_cells_detection_model_name=None,
        wireless_table_cells_detection_model_dir=None,
        doc_orientation_classify_model_name=None,
        doc_orientation_classify_model_dir=None,
        doc_unwarping_model_name=None,
        doc_unwarping_model_dir=None,
        text_detection_model_name=None,
        text_detection_model_dir=None,
        text_det_limit_side_len=None,
        text_det_limit_type=None,
        text_det_thresh=None,
        text_det_box_thresh=None,
        text_det_unclip_ratio=None,
        text_recognition_model_name=None,
        text_recognition_model_dir=None,
        text_recognition_batch_size=None,
        text_rec_score_thresh=None,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        use_layout_detection=None,
        use_ocr_model=None,
        **kwargs,
    ):
        device = kwargs.pop("device", None)
        use_gpu = bool(kwargs.pop("use_gpu", True))
        verbose = bool(kwargs.pop("verbose", True))
        providers = resolve_providers(device, use_gpu)
        root = _get_project_root()

        self.use_layout_detection = bool(
            False if use_layout_detection is None else use_layout_detection
        )
        self.use_ocr_model = bool(False if use_ocr_model is None else use_ocr_model)
        self.table_pipeline = TablePipeline(
            model_dir=(
                wired_table_structure_recognition_model_dir
                or os.path.join(root, "models", "SLANeXt_wired")
            ),
            cell_det_dir=(
                wired_table_cells_detection_model_dir
                or os.path.join(root, "models", "RT-DETR-L_wired_table_cell_det")
            ),
            verbose=verbose,
            providers=providers,
        )

        self.layout_detector = None
        if self.use_layout_detection:
            self.layout_detector = LayoutDetection(
                model_name=layout_detection_model_name or "PP-DocLayout_plus-L",
                model_dir=layout_detection_model_dir or "",
                verbose=verbose,
                providers=providers,
            )

        self.ocr_pipeline = None
        if self.use_ocr_model:
            self.ocr_pipeline = PaddleOCR(
                text_detection_model_name=text_detection_model_name,
                text_detection_model_dir=text_detection_model_dir,
                text_recognition_model_name=text_recognition_model_name,
                text_recognition_model_dir=text_recognition_model_dir,
                text_recognition_batch_size=text_recognition_batch_size or 8,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                text_det_limit_side_len=text_det_limit_side_len or 736,
                text_det_limit_type=text_det_limit_type or "min",
                text_det_thresh=0.3 if text_det_thresh is None else text_det_thresh,
                text_det_box_thresh=(
                    0.4 if text_det_box_thresh is None else text_det_box_thresh
                ),
                text_det_unclip_ratio=(
                    1.5 if text_det_unclip_ratio is None else text_det_unclip_ratio
                ),
                text_rec_score_thresh=(
                    0.0 if text_rec_score_thresh is None else text_rec_score_thresh
                ),
                use_gpu=use_gpu,
                verbose=verbose,
            )

    def predict_iter(
        self,
        input,
        *,
        use_doc_orientation_classify=None,
        use_doc_unwarping=None,
        use_layout_detection=None,
        use_ocr_model=None,
        overall_ocr_res=None,
        layout_det_res=None,
        **kwargs,
    ):
        use_layout = (
            self.use_layout_detection
            if use_layout_detection is None
            else bool(use_layout_detection)
        )
        use_ocr = self.use_ocr_model if use_ocr_model is None else bool(use_ocr_model)
        if use_layout and self.layout_detector is None:
            raise ValueError("Layout detection was requested but not initialized.")
        if use_ocr and self.ocr_pipeline is None:
            raise ValueError("OCR was requested but not initialized.")

        for item in iter_input_items(input):
            image = item.image
            ocr_res = overall_ocr_res
            if use_ocr:
                ocr_res = dict(
                    self.ocr_pipeline._predict_item(
                        InputItem(image),
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                    )
                )
            if ocr_res is None:
                ocr_res = {}

            current_layout = layout_det_res
            if use_layout:
                current_layout = {
                    "boxes": self.layout_detector.detect(image)
                }
            boxes = (current_layout or {}).get("boxes", [])
            table_boxes = [
                box for box in boxes
                if str(box.get("label", "")).lower() == "table"
            ]
            if not table_boxes:
                height, width = image.shape[:2]
                table_boxes = [{"coordinate": [0, 0, width, height]}]

            table_results = []
            for region_id, table_box in enumerate(table_boxes, start=1):
                coordinate = table_box.get("coordinate", table_box.get("bbox"))
                x1, y1, x2, y2 = map(int, coordinate)
                crop = image[y1:y2, x1:x2]
                relative_ocr_boxes = []
                for box in ocr_res.get("rec_boxes", []):
                    bx1, by1, bx2, by2 = box
                    cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
                    if x1 <= cx <= x2 and y1 <= cy <= y2:
                        relative_ocr_boxes.append(
                            [bx1 - x1, by1 - y1, bx2 - x1, by2 - y1]
                        )
                prediction = self.table_pipeline.recognize(
                    crop, ocr_boxes=relative_ocr_boxes
                )
                full_cells = [
                    [box[0] + x1, box[1] + y1, box[2] + x1, box[3] + y1]
                    for box in prediction["cell_bboxes"]
                ]
                table_results.append(
                    {
                        "table_region_id": region_id,
                        "table_bbox": [x1, y1, x2, y2],
                        "cell_box_list": full_cells,
                        "pred_html": prediction["html"],
                        "structure_score": prediction["structure_score"],
                    }
                )

            yield BaseResult(
                {
                    "input_path": item.input_path,
                    "page_index": item.page_index,
                    "doc_preprocessor_res": {"output_img": image},
                    "layout_det_res": current_layout,
                    "overall_ocr_res": ocr_res,
                    "table_res_list": table_results,
                    "model_settings": {
                        "use_doc_preprocessor": False,
                        "use_layout_detection": use_layout,
                        "use_ocr_model": use_ocr,
                    },
                }
            )

    def predict(self, input, **kwargs):
        return list(self.predict_iter(input, **kwargs))

    __call__ = predict_iter


TableRecognitionPipeline = TableRecognitionPipelineV2

__all__ = ["TableRecognitionPipelineV2", "TableRecognitionPipeline"]
