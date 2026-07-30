"""
providers - ONNX Runtime Execution Provider 管理

自动检测 GPU/CPU 可用性，返回合适的 ExecutionProvider 列表。
"""

import logging
import os

import onnxruntime as ort

logger = logging.getLogger(__name__)

# GPU providers 优先级列表（模仿 PaddleOCR ONNX 推理的设备选择策略）
# 注意：TensorrtExecutionProvider 需单独安装 TensorRT 库，默认不列入自动检测列表
_GPU_PROVIDERS = [
    "CUDAExecutionProvider",        # NVIDIA CUDA
    "DmlExecutionProvider",          # DirectML (Windows)
]


def get_available_providers() -> list:
    """返回当前环境可用的 ONNX Runtime providers，GPU 优先。

    模仿 PaddleOCR 的设备选择逻辑：
    1. 检查可用的 GPU provider
    2. 按优先级排列 GPU provider
    3. 以 CPUExecutionProvider 兜底

    Returns:
        providers 列表，例如 ``['CUDAExecutionProvider', 'CPUExecutionProvider']``
    """
    available = ort.get_available_providers()
    providers = []
    for p in _GPU_PROVIDERS:
        if p in available:
            providers.append(p)

    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")

    if not providers:
        # 极端情况兜底
        return ["CPUExecutionProvider"]

    logger.info("ONNX Runtime providers: %s", " → ".join(providers))
    return providers


def get_cpu_providers() -> list:
    """仅返回 CPU provider，用于强制 CPU 模式"""
    return ["CPUExecutionProvider"]


def resolve_providers(device=None, use_gpu: bool = True) -> list:
    """根据 ``device`` 字符串与 ``use_gpu`` 解析 ONNX Runtime providers。

    ``device`` 支持以下取值（大小写不敏感）：

    - ``"cpu"`` / ``"cpu:0"``：强制使用 CPU；
    - ``"gpu"`` / ``"cuda"``：使用 GPU（默认 0 号卡）；
    - ``"gpu:0"`` / ``"gpu:1"`` / ``"cuda:2"``：使用指定编号的 GPU。

    当指定了 GPU 编号时，会设置 ``CUDA_VISIBLE_DEVICES`` 环境变量将目标卡
    重映射为 0 号卡（CUDAExecutionProvider 默认使用 0 号卡）。

    .. note::
        ``CUDA_VISIBLE_DEVICES`` 必须在首个 GPU 会话创建前设置才能生效，
        因此应在各模型 ``__init__`` 中、调用 ``InferenceSession`` 之前调用本函数。

    Args:
        device: 设备字符串，为 ``None`` 时由 ``use_gpu`` 决定。
        use_gpu: 是否使用 GPU，``device`` 非空时以 ``device`` 为准。

    Returns:
        providers 列表，例如 ``['CUDAExecutionProvider', 'CPUExecutionProvider']``。
    """
    gpu_flag = bool(use_gpu)
    if isinstance(device, str) and device:
        d = device.lower().strip()
        if d.startswith("cpu"):
            gpu_flag = False
        elif d.startswith("gpu") or d.startswith("cuda"):
            gpu_flag = True
            # 解析 "gpu:N" / "cuda:N" 中的卡号
            if ":" in d:
                try:
                    device_id = int(d.split(":", 1)[1])
                except ValueError:
                    device_id = None
                if device_id is not None and device_id >= 0:
                    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
                    logger.info("CUDA_VISIBLE_DEVICES=%s (来自 device=%r)", device_id, device)
    return get_available_providers() if gpu_flag else get_cpu_providers()
