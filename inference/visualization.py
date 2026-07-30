"""
visualization - OCR 结果可视化工具

提供文本框绘制、文本标注、方向标注、并排对比、版面结构重建等可视化函数。
"""

from typing import List

import cv2
import numpy as np


def draw_results(
    img: np.ndarray,
    results: List[dict],
    show_text: bool = True,
    show_confidence: bool = True,
    line_color: tuple = (0, 255, 0),
    line_width: int = 2,
    font_size: int = 16,
) -> np.ndarray:
    """在图片上绘制 OCR 识别结果

    Args:
        img: BGR numpy 图片 (H, W, 3)
        results: OCR 识别结果列表
        show_text: 是否显示识别文字，默认 True
        show_confidence: 是否显示置信度
        line_color: 框线颜色 BGR，默认绿色
        line_width: 框线宽度
        font_size: 文字大小

    Returns:
        带标注的 BGR numpy 图片
    """
    from PIL import Image, ImageDraw
    from platform_utils.fonts import get_chinese_font

    def _load_font(size: int):
        return get_chinese_font(size)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    font = _load_font(font_size)

    # PIL 颜色需要 RGB 格式
    line_rgb = (line_color[2], line_color[1], line_color[0])

    for r in results:
        box = np.array(r["box"], dtype=np.int32)
        pts = [(int(p[0]), int(p[1])) for p in box]
        draw.polygon(pts, outline=line_rgb, width=line_width)

        if show_text:
            if show_confidence:
                label = f"{r['text']} {r['confidence']:.2f}"
            else:
                label = r["text"]
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

            tx = int(box[:, 0].min())
            ty = max(int(box[:, 1].min()) - th - 4, 2)

            draw.rectangle(
                (tx - 2, ty - 2, tx + tw + 2, ty + th + 2),
                fill=(0, 0, 0, 160),
            )
            draw.text((tx, ty), label, fill=(255, 255, 255), font=font)

    result_rgb = np.array(pil_img)
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)


def draw_boxes(
    img: np.ndarray,
    boxes: list,
    color: tuple = (0, 255, 0),
    width: int = 2,
    labels: list = None,
    font_size: int = 16,
) -> np.ndarray:
    """在图片上仅绘制文本框（不含识别文字）

    Args:
        img: BGR 图片 (H, W, 3)
        boxes: 文本框列表，每个框为 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
        color: 框线颜色 BGR
        width: 线宽
        labels: 可选的标签列表，长度与 boxes 一致
        font_size: 标签字体大小

    Returns:
        带标注的 BGR 图片
    """
    from PIL import Image, ImageDraw
    from platform_utils.fonts import get_chinese_font

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    font = get_chinese_font(font_size)
    line_rgb = (color[2], color[1], color[0])

    for i, box in enumerate(boxes):
        box_arr = np.array(box, dtype=np.int32)
        pts = [(int(p[0]), int(p[1])) for p in box_arr]
        draw.polygon(pts, outline=line_rgb, width=width)

        if labels and i < len(labels):
            label = str(labels[i])
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = int(box_arr[:, 0].min())
            ty = max(int(box_arr[:, 1].min()) - th - 4, 2)
            draw.rectangle((tx - 2, ty - 2, tx + tw + 2, ty + th + 2), fill=(0, 0, 0, 160))
            draw.text((tx, ty), label, fill=(255, 255, 255), font=font)

    result_rgb = np.array(pil_img)
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)


def draw_orientation(
    img: np.ndarray,
    angle: str,
    confidence: float,
    font_size: int = 20,
) -> np.ndarray:
    """在图片上绘制文档方向检测结果

    Args:
        img: BGR 图片
        angle: 检测到的角度标签，如 '0', '90', '180', '270'
        confidence: 置信度
        font_size: 字体大小

    Returns:
        带标注的 BGR 图片
    """
    from PIL import Image, ImageDraw
    from platform_utils.fonts import get_chinese_font

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    font = get_chinese_font(font_size)

    label = f"Orientation: {angle}°  ({confidence:.2%})"

    # 左上角半透明背景
    bbox = draw.textbbox((10, 10), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle((8, 8, tw + 16, th + 16), fill=(0, 0, 0, 180))
    draw.text((12, 12), label, fill=(0, 255, 0), font=font)

    result_rgb = np.array(pil_img)
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)


def draw_compare(
    img: np.ndarray,
    result_img: np.ndarray,
    title_left: str = "Original",
    title_right: str = "Result",
    font_size: int = 18,
) -> np.ndarray:
    """并排对比原图和结果图（用于 UVDoc 矫正效果展示）

    Args:
        img: 左侧原图 BGR
        result_img: 右侧结果图 BGR
        title_left: 左标题
        title_right: 右标题
        font_size: 标题字体大小

    Returns:
        并排拼接的 BGR 图片
    """
    from PIL import Image, ImageDraw
    from platform_utils.fonts import get_chinese_font

    # 统一高度
    h = max(img.shape[0], result_img.shape[0])
    left = _pad_to_height(img, h)
    right = _pad_to_height(result_img, h)

    # 顶部标题栏
    bar_h = font_size + 16
    canvas_h = h + bar_h
    canvas_w = left.shape[1] + right.shape[1]

    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 40
    canvas[bar_h:bar_h + h, :left.shape[1], :] = left
    canvas[bar_h:bar_h + h, left.shape[1]:, :] = right

    # PIL 绘制标题
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = get_chinese_font(font_size)

    draw.text((10, 6), title_left, fill=(255, 255, 255), font=font)
    draw.text((left.shape[1] + 10, 6), title_right, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _pad_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    """填充图片到目标高度（底部填黑）"""
    h, w = img.shape[:2]
    if h >= target_h:
        return img
    pad = target_h - h
    return cv2.copyMakeBorder(img, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))


def draw_structure(
    img: np.ndarray,
    results: List[dict],
    bg_color: tuple = (255, 255, 255),
    text_color: tuple = (50, 50, 50),
    box_color: tuple = (200, 200, 200),
    box_width: int = 1,
) -> np.ndarray:
    """根据 OCR 结果在空白画布上按版面布局绘制识别文本。

    创建一张与原图等大的白色画布，保留原图文本框的位置关系，
    用识别结果文本重建文档结构，生成干净的"结构化文本"图像。

    Args:
        img: 原图 (H, W, 3) BGR
        results: OCR 识别结果列表，每项含 ``box`` / ``text`` / ``confidence``
        bg_color: 画布背景颜色 BGR，默认白色 (255,255,255)
        text_color: 文字颜色 BGR，默认深灰 (50,50,50)
        box_color: 文本框线颜色 BGR，默认浅灰 (200,200,200)
        box_width: 框线宽度，默认 1（设为 0 不绘框）

    Returns:
        BGR numpy 图片 (H, W, 3)
    """
    from PIL import Image, ImageDraw
    from platform_utils.fonts import get_chinese_font

    h, w = img.shape[:2]
    canvas = np.ones((h, w, 3), dtype=np.uint8) * np.array(bg_color, dtype=np.uint8)

    if not results:
        return canvas

    # 按阅读顺序排序（从上到下，从左到右）
    sorted_results = sorted(results, key=lambda r: (
        np.array(r["box"])[:, 1].min(),
        np.array(r["box"])[:, 0].min(),
    ))

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    tc_rgb = (text_color[2], text_color[1], text_color[0])
    bc_rgb = (box_color[2], box_color[1], box_color[0])

    for r in sorted_results:
        box = np.array(r["box"], dtype=np.int32)
        text = r["text"]
        if not text:
            continue

        xmin = int(box[:, 0].min())
        xmax = int(box[:, 0].max())
        ymin = int(box[:, 1].min())
        ymax = int(box[:, 1].max())
        bbox_w = xmax - xmin
        bbox_h = ymax - ymin
        if bbox_w <= 0 or bbox_h <= 0:
            continue

        # 自适应字体：以高度为基准，再按宽度拉伸/收缩以填满检测框
        font_size = max(8, int(bbox_h * 0.8))
        try:
            font = get_chinese_font(font_size)
        except Exception:
            continue

        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        if text_w > 0:
            # 计算缩放比例使文字填满 95% 的框宽
            scale = bbox_w / text_w * 0.95
            if scale > 1.0:
                max_from_h = int(bbox_h * 0.9)
                new_size = min(max_from_h, int(font_size * scale))
            else:
                new_size = max(8, int(font_size * scale))

            if abs(new_size - font_size) > 1:
                try:
                    font = get_chinese_font(new_size)
                    text_bbox = draw.textbbox((0, 0), text, font=font)
                    text_w = text_bbox[2] - text_bbox[0]
                    text_h = text_bbox[3] - text_bbox[1]
                except Exception:
                    pass

        tx = xmin + max(1, (bbox_w - text_w) // 2) if text_w < bbox_w else xmin + 1
        ty = ymin + max(0, (bbox_h - text_h) // 2)

        if box_width > 0:
            draw.rectangle((xmin - 1, ymin - 1, xmax + 1, ymax + 1),
                           outline=bc_rgb, width=box_width)

        draw.text((tx, ty), text, fill=tc_rgb, font=font)

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _normalize_results(result) -> List[dict]:
    """将 OCRResult / dict / 扁平列表统一转换为 draw_results 所需的扁平列表。

    支持两种输入：
      - PaddleOCR 3.x 的 OCRResult（含 rec_texts / rec_scores / rec_polys）
      - 扁平列表 [{"box":..., "text":..., "confidence":...}, ...]
    """
    if isinstance(result, list):
        return result
    if isinstance(result, dict) and "rec_texts" in result:
        flat = []
        for text, score, poly in zip(
            result.get("rec_texts", []),
            result.get("rec_scores", []),
            result.get("rec_polys", []),
        ):
            box = poly.tolist() if hasattr(poly, "tolist") else list(poly)
            flat.append({"box": box, "text": text, "confidence": float(score)})
        return flat
    return []


def save_result(
    image_path: str,
    result,
    output_path: str = "result.png",
    show_text: bool = True,
    show_confidence: bool = True,
    line_color: tuple = (0, 255, 0),
    line_width: int = 2,
    font_size: int = 16,
) -> bool:
    """读取图片、绘制 OCR 结果并保存为图片文件（draw_results 的便捷封装）。

    自动将 PaddleOCR 3.x 的 OCRResult（含 rec_texts / rec_scores /
    rec_polys）转换为 draw_results 所需的扁平列表，无需手动转换。

    Args:
        image_path: 输入图片路径（将通过 cv2.imread 读取为 BGR）
        result: OCR 识别结果，支持两种形式：
            - OCRResult / dict：含 rec_texts、rec_scores、rec_polys 字段
            - 扁平列表：[{"box":..., "text":..., "confidence":...}, ...]
        output_path: 输出图片路径，默认 "result.png"
        show_text: 是否显示识别文字，默认 True
        show_confidence: 是否显示置信度
        line_color: 框线颜色 BGR，默认绿色
        line_width: 框线宽度
        font_size: 文字大小

    Returns:
        True 表示保存成功；False 表示图片读取失败或无识别结果。
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图片: {image_path}")
        return False

    flat = _normalize_results(result)
    if not flat:
        print("未检测到文本，跳过可视化。")
        return False

    annotated = draw_results(
        img,
        flat,
        show_text=show_text,
        show_confidence=show_confidence,
        line_color=line_color,
        line_width=line_width,
        font_size=font_size,
    )
    cv2.imwrite(output_path, annotated)
    print(f"可视化结果已保存到 {output_path}")
    return True
