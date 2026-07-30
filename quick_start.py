"""PaddleOCR 3.x 风格的最简 ONNX Runtime 调用示例。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import PaddleOCR, save_result

# 默认使用 web.png 作为输入
input_path = "test.png" if len(sys.argv) < 2 else sys.argv[1]
ocr = PaddleOCR(
    ocr_version="PP-OCRv6",
    use_gpu=True,    # 默认使用 CPU 推理
)

pages = ocr.predict(input_path)

for page_result in pages:
    for text, score, box in zip(
        page_result["rec_texts"],
        page_result["rec_scores"],
        page_result["rec_polys"],
    ):
        print(f"[{score:.2f}] {text} {box.tolist()}")

# 绘制结果并保存：save_result 自动读图、转换结果格式、绘制、保存
if pages:
    save_result(input_path, pages[0], output_path="result.png")
