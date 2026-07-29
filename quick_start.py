"""PaddleOCR 3.x 风格的最简 ONNX Runtime 调用示例。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import PaddleOCR

input_path = "test.png" if len(sys.argv) < 2 else sys.argv[1]
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=True,
)
for page_result in ocr.predict(input_path):
    for text, score, box in zip(
        page_result["rec_texts"],
        page_result["rec_scores"],
        page_result["rec_polys"],
    ):
        print(f"[{score:.2f}] {text} {box.tolist()}")
