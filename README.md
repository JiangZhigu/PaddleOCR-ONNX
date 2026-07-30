<div align="center">

# PaddleOCR-ONNX

基于 **ONNX Runtime** 重构的 PaddleOCR，无需安装 PaddlePaddle 即可完成 OCR、版面解析与文档结构化。

[![License](https://img.shields.io/badge/license-Apache_2.0-green)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.8+-blue)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/onnxruntime-1.10+-orange)](https://onnxruntime.ai/)
[![GitHub](https://img.shields.io/badge/GitHub-PaddleOCR--ONNX-181717?logo=github)](https://github.com/JiangZhigu/PaddleOCR-ONNX)

</div>

---

## 📖 项目立意

官方 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 功能强大，但完整使用它需要安装体积庞大的 PaddlePaddle 框架，对以下场景并不友好：

- 仅需 OCR / 文档解析能力，不想引入整个深度学习框架；
- 部署到服务器、边缘设备、Docker 容器，希望依赖最小化；
- 已有 ONNX 推理环境，希望复用同一套 Runtime 处理多种模型；
- 想要一个开箱即用、可交互的 Web Demo 验证效果。

**PaddleOCR-ONNX** 正是为这些场景而生：

1. **纯 ONNX Runtime 推理** — 移除对 `paddlepaddle` / `paddlex` 运行时的强依赖，模型以 `.onnx` 形式分发，按需自动下载；
2. **API 兼容 PaddleOCR 3.x** — 提供 `PaddleOCR` 类与 `predict()` 接口，参数命名、返回字段与官方保持一致，迁移成本低；
3. **保留经典 `PaddleOCR_ONNX` 简化接口** — `ocr(img)` 直接返回 `box / text / confidence` 列表，适合快速集成；
4. **开箱即用 WebUI** — 内置 OCR 识别、版面解析（PP-StructureV3）两个标签页，支持图片 / PDF、模型切换、结果可视化与 Word / Markdown 导出；
5. **多后端加速** — 自动检测 `CUDAExecutionProvider` / `DmlExecutionProvider` / `CPUExecutionProvider`，GPU 优先，CPU 兜底。

> 本项目模型权重与算法逻辑均来自 PaddleOCR 团队，本项目仅做 ONNX Runtime 工程化封装，向 PaddleOCR 团队致敬。

---

## ✨ 核心能力

| 能力 | 说明 | 涉及模型 |
| --- | --- | --- |
| 文本检测 + 识别 | PP-OCRv3 / v4 / v5 / v6 全系列 | `PP-OCRv6_*` |
| 文档方向分类 | 0°/90°/180°/270° 自动矫正 | `PP-LCNet_x1_0_doc_ori` |
| 文本行方向分类 | 0°/180° 文本行矫正 | `PP-LCNet_x1_0_textline_ori` |
| 文档几何矫正 | UVDoc 弯曲/畸变矫正 | `UVDoc` |
| 版面检测 | 文字 / 标题 / 表格 / 图片 / 印章等区域 | `PP-DocLayout_plus-L` 等 |
| 表格结构识别 | 还原为 HTML / Markdown / Word | `SLANet_plus` / `SLANeXt_wired` |
| 印章识别 | 印章区域文字提取 | `PP-OCRv4_server_seal_det` |
| PP-StructureV3 产线 | 端到端文档解析，导出 JSON / Markdown / Word | 上述模型组合 |

---

## 🚀 快速开始

### 1. 环境准备

```bash
git clone https://github.com/JiangZhigu/PaddleOCR-ONNX.git
cd PaddleOCR-ONNX
pip install -r requirements.txt
```

依赖非常精简：`numpy` / `opencv-python` / `onnxruntime` / `pyclipper` / `Pillow` / `PyMuPDF` / `scikit-learn`。
需要 GPU 加速时安装 `onnxruntime-gpu`（替换 `onnxruntime`），Windows 也可使用 `onnxruntime-directml`。

> 模型文件**不随仓库分发**，首次运行时会从 [ModelScope](https://www.modelscope.cn/) / [HuggingFace](https://huggingface.co/PaddlePaddle) 自动下载到 `models/` 目录，也可在 WebUI 的「模型管理」页面手动安装。

### 2. 命令行示例

```bash
# 默认演示（自动生成示例图片并 OCR）
python demo.py

# 指定图片 + 启用方向/几何矫正
python demo.py --image test.jpg --orient --unwarp

# 指定模型
python demo.py --model PP-OCRv6_tiny

# 仅检测 / 仅识别 / 仅方向分类
python demo.py --det-only
python demo.py --rec-only
python demo.py --orient-only
```

### 3. 代码调用

#### 方式 A：PaddleOCR 3.x 兼容接口（推荐迁移目标）

```python
from inference import PaddleOCR

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=True,
)
for page in ocr.predict("web.png"):           # 支持图片路径、numpy、PDF
    for text, score, poly in zip(
        page["rec_texts"],
        page["rec_scores"],
        page["rec_polys"],
    ):
        print(f"[{score:.2f}] {text}  {poly}")
```

`predict()` 返回 `List[OCRResult]`，常用字段：`rec_texts` / `rec_scores` / `rec_polys` / `rec_boxes` / `dt_polys` / `doc_preprocessor_res`。

#### 方式 B：简化接口 `PaddleOCR_ONNX`（适合快速集成）

```python
from inference import PaddleOCR_ONNX

engine = PaddleOCR_ONNX(auto_orient=False, auto_unwarp=False)
results = engine.ocr(img)        # img: numpy.ndarray (BGR)
for r in results:
    print(r["text"], r["confidence"], r["box"])
# engine.predict(img) 与 ocr() 等价
```

#### 方式 C：PP-StructureV3 文档解析

```python
from inference import PPStructureV3

pipeline = PPStructureV3(use_formula_recognition=False)
for res in pipeline.predict("doc.pdf"):
    res.print()                       # 打印结构化结果
    res.save_to_json("output")        # 导出 JSON
    res.save_to_markdown("output")    # 导出 Markdown
    res.save_to_word("output")        # 导出 Word
```

### 4. 启动 WebUI

**快速启动**：运行主目录下的 `run_webui.py`，自动启动服务并在 2 秒后打开浏览器。

```bash
python run_webui.py                 # 默认 0.0.0.0:7788，自动开浏览器
python run_webui.py --port 8080     # 指定端口
python run_webui.py --no-browser    # 不自动打开浏览器
```

**直接启动服务**（不经过启动器）：

```bash
python webui/webui.py               # 默认 0.0.0.0:7788
python webui/webui.py --port 8080
```

浏览器访问 `http://localhost:7788`：

- **OCR 识别**：上传图片/PDF → 选模型 → 查看标注图、结构图、文本列表，支持 PDF 多页翻页；
- **版面解析**：上传文档 → 自动检测版面区域，还原表格 HTML，支持下载 Word / Markdown / ZIP；
- **模型管理**：访问 `http://localhost:7788/manage` 查看注册模型、一键下载缺失模型、配置 OCR/版面解析流水线。

---

## 🔁 从 PaddleOCR 迁移代码的注意事项

本项目目标是**接口兼容 + 实现替换**，但底层从 PaddlePaddle 切到 ONNX Runtime，迁移时请注意以下几点。

### ✅ 可以平滑迁移的部分

1. **类名与构造参数**：`PaddleOCR(...)` 的关键参数（`use_doc_orientation_classify` / `use_doc_unwarping` / `use_textline_orientation` / `text_detection_model_dir` / `text_recognition_model_dir` / `text_det_thresh` 等）与官方 3.x 一致。
2. **`predict()` 调用方式**：支持图片路径、`numpy.ndarray`、PDF 路径，返回 `OCRResult` 列表，字段名（`rec_texts` / `rec_scores` / `rec_polys`）与官方对齐。
3. **结果对象方法**：`OCRResult` 提供 `print()` / `save_to_json()` / `json` / `str` 等方法，PP-StructureV3 的 `StructureResult` 还提供 `save_to_markdown()` / `save_to_word()` / `to_markdown()`。
4. **旧参数兼容**：`det_model_dir` / `rec_model_dir` / `use_angle_cls` / `cls_model_dir` 等旧版参数仍可用（会触发 `DeprecationWarning` 并自动映射到新名）。

### ⚠️ 需要注意的差异

1. **不再依赖 `paddlepaddle` / `paddlex`**
   - 迁移时移除 `import paddle` / `from paddlex import ...` 等导入；
   - 训练、微调、模型导出仍需官方 PaddleOCR，本项目**只做推理**。

2. **模型文件必须是 ONNX 格式**
   - 官方 Paddle 推理模型（`inference.pdmodel` / `inference.pdiparams`）不能直接使用，需先转换为 ONNX；
   - 模型目录约定：`models/<模型名>/inference.onnx` 或 `models/<族名>/det|rec/inference.onnx`，并附带 `inference.yml`（字符字典）。

   > 💡 **推荐做法**：绝大多数场景下无需手动转换。启动 WebUI 后访问「[模型管理](http://localhost:7788/manage)」页面，可**一键下载并安装本项目所需的全部官方 ONNX 模型**（检测/识别/方向/矫正/版面/表格/印章等），下载后即可直接运行，免去安装 paddlepaddle 与转换的繁琐流程。代码中调用 `from inference.model_auto_download import auto_download_model` 也会在首次推理时自动下载缺失模型。

   以下转换步骤仅适用于：需要转换**自定义微调模型**、或官方尚未提供 ONNX 版本的特殊模型。

   **转换步骤：**

   转换前需先安装 `paddlepaddle` 框架，且**必须使用以下链接指定的版本**——新版本会报错，老版本不支持 PP-OCRv6：

   ```bash
   pip install --pre paddlepaddle==3.0.0.dev20250426 -i https://www.paddlepaddle.org.cn/packages/nightly/cpu/
   ```

   方式一：使用 `paddlex` CLI 转换（多行 / 单行等价）：

   ```bash
   # 多行写法
   paddlex \
       --paddle2onnx \
       --paddle_model_dir /your/paddle_model/dir \
       --onnx_model_dir /your/onnx_model/output/dir \
       --opset_version 15

   # 单行写法
   paddlex --paddle2onnx --paddle_model_dir /your/paddle_model/dir --onnx_model_dir /your/onnx_model/output/dir --opset_version 15
   ```

   方式二：直接使用本项目提供的 `paddle2onnx_convertor.py`：

   ```bash
   python paddle2onnx_convertor.py --paddle_model_dir /your/paddle_model/dir --onnx_model_dir /your/onnx_model/output/dir --opset_version 15
   ```

3. **`PaddleOCR_ONNX.ocr()` 与官方 `PaddleOCR.ocr()` 返回结构不同**
   - 官方旧版 `ocr()` 返回嵌套 `[[[box, (text, score)], ...]]`；
   - 本项目 `PaddleOCR_ONNX.ocr(img)` 返回**扁平列表** `[{box, text, confidence}, ...]`，省去外层嵌套，更易遍历；
   - 如需与官方完全一致的字段，请改用 `PaddleOCR.predict()` 拿到 `rec_texts` / `rec_scores` / `rec_polys`。

4. **`device` / `use_gpu` 参数**
   - 本项目同时支持 `use_gpu=True/False` 与 `device` 字符串，`device` 非空时以其为准：
     - `device="cpu"`：强制 CPU；
     - `device="gpu"` / `device="cuda"`：使用 GPU（默认 0 号卡）；
     - `device="gpu:0"` / `device="gpu:1"` / `device="cuda:2"`：使用指定编号的 GPU。
   - 指定 GPU 卡号时，内部通过设置 `CUDA_VISIBLE_DEVICES` 将目标卡重映射为 0 号卡（`CUDAExecutionProvider` 默认使用 0 号卡），**需在首个 GPU 会话创建前生效**，因此请在本进程首次实例化引擎时传入 `device`。
   - 底层走 ONNX Runtime 的 ExecutionProvider（CUDA / DirectML / CPU），`PaddleOCR`、`PaddleOCR_ONNX`、`PPStructureV3` 三个入口均支持 `device` 参数。

   ```python
   ocr = PaddleOCR(device="gpu:0")          # 指定 0 号 GPU
   ocr = PaddleOCR(device="cpu")            # 强制 CPU
   pipeline = PPStructureV3(device="gpu:1") # 版面解析用 1 号 GPU
   ```

5. **`lang` 参数**
   - 本地 ONNX 模型不内置多语言识别器，`lang` 仅用于兼容传参，实际识别语言由所选 `rec` 模型决定。需要其他语种请下载对应的 PP-OCRv5/v6 小语种识别模型。

6. **不支持的官方功能**
   - 公式识别（`use_formula_recognition`）当前未启用，公式区域会被识别为图片；
   - `enable_hpi`、`device="npu/xpu"`、流水线并行推理等高级特性暂不支持；
   - 训练 / 微调 / 模型导出请回到官方 PaddleOCR 仓库。

7. **可视化函数**
   - 本项目提供 `draw_results` / `draw_boxes` / `draw_orientation` / `draw_compare` / `draw_structure`，签名与官方略有差异，迁移时按需调整参数。

### 迁移速查表

| PaddleOCR 官方写法 | 本项目对应写法 |
| --- | --- |
| `from paddleocr import PaddleOCR` | `from inference import PaddleOCR` |
| `PaddleOCR(use_angle_cls=True)` | `PaddleOCR(use_textline_orientation=True)` |
| `ocr.ocr(img)` 嵌套列表 | `ocr.predict(img)` → `OCRResult`，或 `PaddleOCR_ONNX(img).ocr()` 扁平 dict |
| `result[0][1][0]` 取文本 | `result["rec_texts"][i]` |
| `PPStructure` | `PPStructureV3` |
| `paddlepaddle` 推理后端 | `onnxruntime` ExecutionProvider |
| `device="gpu:0"` 指定 GPU | `device="gpu:0"` / `device="cpu"`（同样支持） |

---

## 📁 项目结构

```
PaddleOCR-ONNX/
├── inference/              # 推理包（核心）
│   ├── ocr_engine.py       # PaddleOCR / PaddleOCR_ONNX 主引擎
│   ├── text_detector.py    # 文本检测
│   ├── text_recognizer.py  # 文本识别
│   ├── classifier.py       # 方向分类
│   ├── unwarp.py           # 文档矫正
│   ├── layout_detection.py # 版面检测
│   ├── table_*.py          # 表格结构识别
│   ├── seal_recognition.py # 印章识别
│   ├── pp_structurev3.py   # PP-StructureV3 产线
│   ├── model_auto_download.py  # 模型自动下载
│   ├── model_registry.py   # 模型注册表
│   └── providers.py        # ExecutionProvider 管理
├── models/                 # 模型目录（自动下载）
├── webui/                  # Web Demo
│   ├── webui.py            # 极简 Web 框架 + OCR API
│   ├── paddle2onnx_convertor.py
│   └── static/             # 前端资源
├── platform_utils/         # 平台相关工具（字体等）
├── demo.py                 # 命令行 OCR 示例
├── ppstructure_demo.py     # PP-StructureV3 示例
├── quick_start.py          # 最简调用示例
├── download_official_onnx.py  # 从 ModelScope 下载官方 ONNX
├── requirements.txt
└── webui_config.json       # WebUI 流水线配置
```

---

## 📄 许可证

本项目遵循 [Apache License 2.0](./LICENSE)。
所使用的模型权重与算法归 [PaddlePaddle / PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 团队所有，请同时遵守其许可与使用条款。

---

## 🙏 致谢

- [PaddlePaddle / PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — 提供 SOTA 模型与算法
- [ONNX Runtime](https://onnxruntime.ai/) — 跨平台高性能推理引擎
- [ModelScope](https://www.modelscope.cn/) / [HuggingFace](https://huggingface.co/PaddlePaddle) — 模型分发
