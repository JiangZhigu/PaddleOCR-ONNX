"""
PP-OCR ONNX Runtime 示例程序

演示核心功能：文本检测、文本识别、方向分类、结果可视化。

用法:
    python demo.py                        # 默认演示（生成示例图片 + OCR）
    python demo.py --image path/to/img    # 指定图片路径
    python demo.py --image test.jpg --orient --unwarp  # 启用预处理
    python demo.py --model PP-OCRv6_tiny  # 指定模型
    python demo.py --det-only             # 仅检测
    python demo.py --output result.jpg    # 保存可视化结果
"""

import argparse
import logging
import os
import sys

import cv2
import numpy as np

# 将项目根目录加入 path，确保可直接运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

from inference import (
    PaddleOCR_ONNX,
    TextDetector,
    TextRecognizer,
    TextClassifier,
    TextLineClassifier,
    DocUnwarper,
    DocumentPreprocessor,
    draw_results,
    draw_boxes,
    draw_orientation,
    draw_compare,
    get_model_paths,
    load_character_dict,
)


def create_demo_image(
    width: int = 800,
    height: int = 400,
) -> np.ndarray:
    """生成一张包含文字区域的示例图片（纯色背景 + 深色文字块）。"""
    img = np.ones((height, width, 3), dtype=np.uint8) * 250  # 浅灰背景

    # 模拟文字区域：画几个深色矩形 + 白色文字
    regions = [
        {"x": 50, "y": 50, "w": 200, "h": 60, "text": "Hello World"},
        {"x": 300, "y": 40, "w": 280, "h": 80, "text": "OCR Example"},
        {"x": 80, "y": 160, "w": 400, "h": 70, "text": "PaddleOCR"},
        {"x": 50, "y": 280, "w": 350, "h": 55, "text": "ONNX Runtime Demo"},
    ]

    for r in regions:
        x, y, w, h = r["x"], r["y"], r["w"], r["h"]
        # 深色文字块
        cv2.rectangle(img, (x, y), (x + w, y + h), (40, 40, 40), -1)
        # 白色文字
        cv2.putText(
            img, r["text"],
            (x + 10, y + h // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0, (255, 255, 255), 2,
        )

    return img


def demo_basic_ocr(image: np.ndarray, model_name: str = "",
                   auto_orient: bool = False, auto_unwarp: bool = False):
    """演示 1：完整 OCR 流水线（检测 + 识别）"""
    print("\n" + "=" * 56)
    print("  [1] 完整 OCR — 文本检测 + 识别")
    print("=" * 56)

    ocr = PaddleOCR_ONNX(
        model_dir=model_name,
        auto_orient=auto_orient,
        auto_unwarp=auto_unwarp,
    )

    results = ocr.ocr(image)
    processed = ocr.processed_image if ocr.processed_image is not None else image
    print(f"\n  检测到 {len(results)} 个文本区域:\n")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] {r['text']:<20s}  置信度: {r['confidence']:.4f}")

    # 模型信息
    info = ocr.model_info
    print(f"\n  模型: {info['model_name']}")
    print(f"  字符字典: {info['dict_chars']} 个字符")

    return results, processed


def demo_detection_only(image: np.ndarray, model_name: str = ""):
    """演示 2：仅文本检测"""
    print("\n" + "=" * 56)
    print("  [2] 文本检测（仅定位文本框）")
    print("=" * 56)

    from inference.paths import _get_project_root, _get_default_model_dir, get_model_paths

    if model_name:
        paths = get_model_paths(model_name)
    else:
        paths = get_model_paths(_get_default_model_dir())

    detector = TextDetector(model_path=paths["det_onnx"])
    boxes = detector.detect(image)
    print(f"\n  检测到 {len(boxes)} 个文本框:")
    for i, box in enumerate(boxes, 1):
        x1, y1 = box[:, 0].min(), box[:, 1].min()
        x2, y2 = box[:, 0].max(), box[:, 1].max()
        print(f"  [{i}] ({x1:.0f},{y1:.0f}) → ({x2:.0f},{y2:.0f})")

    return boxes


def demo_recognition_only(image: np.ndarray, model_name: str = ""):
    """演示 3：仅文本识别（需要先检测文本框）"""
    print("\n" + "=" * 56)
    print("  [3] 文本识别（对裁剪区域逐行识别）")
    print("=" * 56)

    from inference.paths import _get_project_root, _get_default_model_dir, get_model_paths, load_character_dict

    if model_name:
        paths = get_model_paths(model_name)
    else:
        paths = get_model_paths(_get_default_model_dir())

    chars = load_character_dict(paths["rec_yaml"])
    recognizer = TextRecognizer(model_path=paths["rec_onnx"],
                                character_dict=chars)

    # 先用检测器获取文本框
    detector = TextDetector(model_path=paths["det_onnx"])
    boxes = detector.detect(image)

    print(f"  正在识别 {len(boxes)} 个文本区域...\n")
    for i, box in enumerate(boxes, 1):
        xmin = max(0, int(box[:, 0].min()))
        xmax = min(image.shape[1], int(box[:, 0].max()))
        ymin = max(0, int(box[:, 1].min()))
        ymax = min(image.shape[0], int(box[:, 1].max()))
        crop = image[ymin:ymax, xmin:xmax]
        text, conf = recognizer.recognize(crop)
        print(f"  [{i}] {text:<20s}  置信度: {conf:.4f}")

    return boxes


def demo_orientation(image: np.ndarray):
    """演示 4：文档方向分类"""
    print("\n" + "=" * 56)
    print("  [4] 文档方向分类 (0°/90°/180°/270°)")
    print("=" * 56)

    classifier = TextClassifier()

    # 原始图片方向
    angle, confidence = classifier.classify(image)
    print(f"\n  原始图片 → 方向: {angle}°  置信度: {confidence:.4f}")

    corrected = classifier.auto_rotate(image)
    print(f"  自动矫正后尺寸: {corrected.shape[1]}x{corrected.shape[0]}")

    # 旋转 90 度再测试
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    angle_r, conf_r = classifier.classify(rotated)
    print(f"  旋转90°后 → 方向: {angle_r}°  置信度: {conf_r:.4f}")

    return classifier


def demo_document_preprocessor(image: np.ndarray):
    """演示 5：文档预处理流水线（方向矫正 + 几何矫正）"""
    print("\n" + "=" * 56)
    print("  [5] 文档预处理 (方向矫正 + UVDoc 几何矫正)")
    print("=" * 56)

    preprocessor = DocumentPreprocessor(use_orientation=True, use_unwarp=True)
    print(f"  已启用模块: 方向分类 + UVDoc几何矫正")

    result = preprocessor.process(image)
    print(f"  输入尺寸: {image.shape[1]}x{image.shape[0]}")
    print(f"  输出尺寸: {result.shape[1]}x{result.shape[0]}")

    return result


def demo_visualization(image: np.ndarray, results: list,
                       output_path: str = ""):
    """演示 6：结果可视化"""
    print("\n" + "=" * 56)
    print("  [6] 结果可视化")
    print("=" * 56)

    annotated = draw_results(image, results, show_confidence=True,
                             line_color=(0, 255, 0), line_width=2, font_size=16)

    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"\n  可视化结果已保存到: {output_path}")
    else:
        output_path = "ocr_result.jpg"
        cv2.imwrite(output_path, annotated)
        print(f"\n  可视化结果已保存到: {output_path}")
        print(f"  (可用 --output 参数指定保存路径)")

    return annotated


def main():
    parser = argparse.ArgumentParser(
        description="PP-OCR ONNX Runtime 示例程序",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python demo.py                                    # 默认演示（生成示例图片）
  python demo.py --image test.jpg                   # 对指定图片做 OCR
  python demo.py --image test.jpg --orient --unwarp # 启用方向+几何矫正
  python demo.py --model PP-OCRv6_tiny              # 指定轻量模型
  python demo.py --det-only                         # 仅文本检测
  python demo.py --rec-only                         # 仅文本识别
  python demo.py --orient-only                      # 仅方向分类
  python demo.py --output result.jpg                # 保存可视化结果
  python demo.py --all                              # 运行全部演示
        """,
    )
    parser.add_argument("--image", "-i", type=str, default="",
                        help="输入图片路径（不指定则自动生成示例图片）")
    parser.add_argument("--model", "-m", type=str, default="",
                        help="模型目录名称，如 PP-OCRv6_small / PP-OCRv6_tiny")
    parser.add_argument("--orient", action="store_true",
                        help="启用文档方向自动矫正")
    parser.add_argument("--unwarp", action="store_true",
                        help="启用 UVDoc 几何矫正")
    parser.add_argument("--output", "-o", type=str, default="",
                        help="可视化结果输出路径（默认 ocr_result.jpg）")
    parser.add_argument("--det-only", action="store_true",
                        help="仅运行文本检测（不识别）")
    parser.add_argument("--rec-only", action="store_true",
                        help="仅运行文本识别")
    parser.add_argument("--orient-only", action="store_true",
                        help="仅运行方向分类演示")
    parser.add_argument("--all", action="store_true",
                        help="运行全部演示功能")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="减少日志输出")

    args = parser.parse_args()

    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)

    # 加载或生成图片
    if args.image:
        image_path = args.image
        if not os.path.isfile(image_path):
            print(f"[错误] 图片不存在: {image_path}")
            sys.exit(1)
        image = cv2.imread(image_path)
        if image is None:
            print(f"[错误] 无法读取图片: {image_path}")
            sys.exit(1)
        print(f"加载图片: {image_path}  ({image.shape[1]}x{image.shape[0]})")
    else:
        print("未指定图片，生成示例图片用于演示...")
        image = create_demo_image()
        print(f"生成示例图片: {image.shape[1]}x{image.shape[0]}")

    # 运行指定演示
    if args.det_only:
        demo_detection_only(image, args.model)
    elif args.rec_only:
        demo_recognition_only(image, args.model)
    elif args.orient_only:
        demo_orientation(image)
    elif args.all:
        # 完整演示
        results, proc_img = demo_basic_ocr(image, args.model, args.orient, args.unwarp)
        demo_detection_only(image, args.model)
        demo_orientation(image)
        demo_visualization(proc_img, results, args.output)
    else:
        # 默认：OCR + 可视化
        results, proc_img = demo_basic_ocr(image, args.model, args.orient, args.unwarp)
        demo_visualization(proc_img, results, args.output)

    print("\n完成!\n")


if __name__ == "__main__":
    main()
