"""
inference - PP-OCR ONNX Runtime 推理包

提供文本检测、识别、方向分类、文档矫正、版面检测、
表格结构识别、印章识别、PP-StructureV3 产线的完整 OCR 能力。
全程使用 onnxruntime，不依赖 PaddlePaddle。

模块结构::

    inference/
        providers.py            ← Provider 管理（GPU/CPU 检测）
        paths.py                ← 路径解析 + 字符字典
        det_postprocess.py      ← DB 后处理
        text_detector.py        ← 文本检测器
        text_recognizer.py      ← 文本识别器
        ocr_engine.py           ← 完整 OCR 引擎 (PaddleOCR_ONNX)
        classifier.py           ← 方向分类器
        unwarp.py               ← 文档矫正
        layout_detection.py     ← 版面检测
        table_recognition.py    ← 表格结构识别 (SLANet_plus / SLANeXt_wired)
        cell_detection.py       ← 表格单元格检测 (RT-DETR-L)
        table_pipeline.py       ← 表格识别全管线（结构+检测+修正）
        seal_recognition.py     ← 印章识别
        pp_structurev3.py      ← PP-StructureV3 产线
        visualization.py        ← 可视化工具

主要导出::

    from inference import (
        # OCR 引擎
        PaddleOCR_ONNX,          # 完整 OCR（检测 + 识别）
        PPOCREngine,            # 向后兼容别名
        TextDetector,           # 独立文本检测器
        TextRecognizer,         # 独立文本识别器
        DBPostProcess,          # DB 后处理器

        # 方向分类
        TextClassifier,         # 文档方向分类 (0/90/180/270)
        TextLineClassifier,     # 文本行方向分类 (0/180)

        # 文档矫正
        DocUnwarper,            # UVDoc 几何矫正
        DocumentPreprocessor,   # 预处理流水线（方向+矫正）

        # 版面检测
        LayoutDetection,        # RT-DETR-H 版面检测

        # 表格结构识别
        TableStructureRecognition,  # SLANeXt_wired / SLANet_plus 表格结构
        CellDetection,              # RT-DETR-L 单元格检测
        TablePipeline,              # 表格识别全管线

        # 印章识别
        SealTextDetection,      # 印章文本检测
        SealRecognition,        # 印章识别产线

        # PP-StructureV3 产线
        PPStructureV3,          # 版面解析产线
        StructureResult,        # 解析结果对象

        # 工具
        get_model_paths,        # 模型路径解析
        load_character_dict,    # 字符字典加载
        get_available_providers,# Provider 检测
        get_cpu_providers,      # 强制 CPU
        resolve_providers,      # device 字符串解析（cpu/gpu/gpu:N）
        draw_results,           # 绘制 OCR 结果
        draw_boxes,             # 绘制检测框
        draw_orientation,       # 绘制方向标注
        draw_compare,           # 并排对比图
        draw_structure,         # 版面结构重建
        save_result,            # 读取图片+绘制+保存（draw_results 封装）
    )
"""

# ── OCR 引擎 ──
from .ocr_engine import (
    PaddleOCR,
    PaddleOCR_ONNX,
    PPOCREngine,
)

# ── 检测器 / 识别器 / 后处理 ──
from .text_detector import TextDetector
from .text_recognizer import TextRecognizer
from .text_detection import TextDetection
from .text_recognition import TextRecognition
from .det_postprocess import DBPostProcess

# ── 方向分类 ──
from .classifier import (
    TextClassifier,
    TextLineClassifier,
)
from .doc_img_orientation_classification import DocImgOrientationClassification
from .textline_orientation_classification import (
    TextLineOrientationClassification,
    TextlineOrientationClassification,
)

# ── 文档矫正 ──
from .unwarp import (
    DocUnwarper,
    DocumentPreprocessor,
)
from .doc_preprocessor import DocPreprocessor
from .text_image_unwarping import TextImageUnwarping

# ── 版面检测 ──
from .layout_detection import (
    LayoutDetection,
    LayoutParser,
)

# ── 表格结构识别 ──
from .table_recognition import (
    TableStructureRecognition,
)
from .cell_detection import (
    CellDetection,
    TableCellsDetection,
)
from .table_pipeline import (
    TablePipeline,
)
from .table_recognition_v2 import (
    TableRecognitionPipelineV2,
    TableRecognitionPipeline,
)

# ── 印章识别 ──
from .seal_recognition import (
    SealTextDetection,
    SealRecognition,
)

# ── PP-StructureV3 产线 ──
from .pp_structurev3 import (
    PPStructureV3,
    StructureResult,
)

# ── 工具 ──
from .providers import get_available_providers, get_cpu_providers, resolve_providers
from .paths import get_model_paths, load_character_dict
from .visualization import (
    draw_results,
    draw_boxes,
    draw_orientation,
    draw_compare,
    draw_structure,
    save_result,
)

__all__ = [
    # OCR 引擎
    "PaddleOCR",
    "PaddleOCR_ONNX",
    "PPOCREngine",
    "TextDetector",
    "TextRecognizer",
    "TextDetection",
    "TextRecognition",
    "DBPostProcess",
    # 方向分类
    "TextClassifier",
    "TextLineClassifier",
    "DocImgOrientationClassification",
    "TextLineOrientationClassification",
    "TextlineOrientationClassification",
    # 文档矫正
    "DocUnwarper",
    "DocPreprocessor",
    "DocumentPreprocessor",
    "TextImageUnwarping",
    # 版面检测
    "LayoutDetection",
    "LayoutParser",
    # 表格结构识别
    "TableStructureRecognition",
    "CellDetection",
    "TableCellsDetection",
    "TablePipeline",
    "TableRecognitionPipelineV2",
    "TableRecognitionPipeline",
    # 印章识别
    "SealTextDetection",
    "SealRecognition",
    # PP-StructureV3 产线
    "PPStructureV3",
    "StructureResult",
    # 工具
    "get_model_paths",
    "load_character_dict",
    "get_available_providers",
    "get_cpu_providers",
    "resolve_providers",
    "draw_results",
    "draw_boxes",
    "draw_orientation",
    "draw_compare",
    "draw_structure",
    "save_result",
]
