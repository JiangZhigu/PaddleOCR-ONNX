"""
model_auto_download - 模型自动下载与转换

复刻 PaddleX ``_ModelManager`` + ``_ModelScopeModelHoster`` / ``_BosModelHoster`` 的下载逻辑。
当本地缺少 ONNX 模型时，按以下优先级自动下载：

1. **ModelScope 直下 ONNX**（首选）— 下载 ``PaddlePaddle/{name}_onnx`` 仓库，
   已包含转换好的 ``inference.onnx``，无需 paddlex。
2. **BOS + paddlex 转换**（回退）— 从 BOS 下载 Paddle 模型并用 paddlex 转为 ONNX。

架构::

    auto_download_model(name)          ← 对外入口
      ├── model_registry.find_paddle_name()  ← 查模型列表
      ├── model_registry.get_model_url()     ← 生成 BOS 下载 URL
      ├── model_registry.get_modelscope_repo_id()  ← 生成 ModelScope repo ID
      └── download_and_install()            ← ModelScope直下 → 失败回退BOS转换
"""

import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from .model_registry import (
    find_paddle_name,
    get_model_url,
    get_modelscope_repo_id,
    is_modelscope_onnx_supported,
    is_onnx_supported,
)

logger = logging.getLogger(__name__)

# ── 缓存 models 根目录 ──
_MODELS_ROOT = ""


def _get_models_root() -> str:
    global _MODELS_ROOT
    if _MODELS_ROOT:
        return _MODELS_ROOT
    current = os.path.dirname(os.path.abspath(__file__))
    for _ in range(5):
        parent = os.path.dirname(current)
        if os.path.isdir(os.path.join(parent, "models")):
            _MODELS_ROOT = parent
            return parent
        current = parent
    _MODELS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return _MODELS_ROOT


# ═══════════════════════════════════════════════════════════════
#  下载 + 进度条
# ═══════════════════════════════════════════════════════════════

def _download_file(url: str, dest: str) -> None:
    """下载文件到目标路径，带控制台进度条"""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    filename = os.path.basename(dest)
    last_pct = [-1]

    def _report(block_num, block_size, total_size):
        if total_size <= 0:
            return
        pct = min(100, int(block_num * block_size * 100 / total_size))
        if pct == last_pct[0]:
            return
        last_pct[0] = pct
        bar_len = 30
        filled = int(bar_len * pct / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        size_mb = total_size / (1024 * 1024)
        downloaded_mb = (block_num * block_size) / (1024 * 1024)
        print(f"\r  │  [{bar}] {pct:3d}%  {downloaded_mb:.1f}/{size_mb:.1f} MB",
              end="", flush=True)

    print(f"  │  ⬇ 下载: {filename}")
    urllib.request.urlretrieve(url, dest, _report)
    print("")
    print(f"  │  ✅ 下载完成")


# ═══════════════════════════════════════════════════════════════
#  核心：下载 → 解压 → 转换 → 安装
# ═══════════════════════════════════════════════════════════════

def _check_paddlex() -> bool:
    try:
        subprocess.run([sys.executable, "-c", "import paddlex"], capture_output=True, timeout=10)
        return True
    except Exception:
        return False


def _check_modelscope() -> bool:
    """检查 modelscope 是否已安装且可用"""
    try:
        import modelscope  # noqa: F401
        return True
    except ImportError:
        return False


def _download_from_modelscope(paddle_name: str, dest_dir: str) -> bool:
    """从 ModelScope 直接下载已转换好的 ONNX 模型。

    复刻 PaddleX ``_ModelScopeModelHoster._download()``：通过
    ``modelscope.snapshot_download`` 下载 ``PaddlePaddle/{name}_onnx`` 仓库，
    仓库内已包含 ``inference.onnx`` 和 ``inference.yml`` 等文件，无需 paddlex 转换。

    Args:
        paddle_name: Paddle 模型名，如 ``PP-OCRv6_small_det``
        dest_dir: 安装目标目录

    Returns:
        True 表示下载并安装成功
    """
    if not is_modelscope_onnx_supported(paddle_name):
        logger.debug("ModelScope 不支持该模型的 ONNX 直下: %s", paddle_name)
        return False

    try:
        from modelscope import snapshot_download
    except ImportError:
        print(f"  │  ⚠ modelscope 未安装，无法从 ModelScope 下载。pip install modelscope")
        return False

    repo_id = get_modelscope_repo_id(paddle_name)
    os.makedirs(dest_dir, exist_ok=True)
    onnx_path = os.path.join(dest_dir, "inference.onnx")

    print(f"  │  🌐 从 ModelScope 下载 ONNX: {repo_id}")
    try:
        downloaded_dir = snapshot_download(
            repo_id=repo_id,
            local_dir=dest_dir,
        )
    except Exception as e:
        print(f"  │  ❌ ModelScope 下载失败: {e}")
        logger.debug("ModelScope 下载异常", exc_info=True)
        return False

    # snapshot_download 下载到 dest_dir，文件应已就位
    if not os.path.isfile(onnx_path):
        # 少数情况下 local_dir 行为差异，从返回路径兜底复制
        if downloaded_dir and os.path.isdir(downloaded_dir) and downloaded_dir != dest_dir:
            for item in os.listdir(downloaded_dir):
                src = os.path.join(downloaded_dir, item)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(dest_dir, item))

    if not os.path.isfile(onnx_path):
        print(f"  │  ❌ ModelScope 下载后未找到 inference.onnx")
        return False

    onnx_size = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"  │  ✅ ModelScope 下载完成 (onnx: {onnx_size:.1f} MB)")
    return True


def download_and_install(paddle_name: str, target_dir: str,
                         subdir: str = "") -> bool:
    """下载 Paddle 模型并转换为 ONNX，安装到目标目录。

    Args:
        paddle_name: Paddle 模型名，如 ``PP-OCRv6_small_det``
        target_dir: 安装目标目录，如 ``models/PP-OCRv6_small``
        subdir: 子目录，如 ``det`` 或 ``rec``，空字符串表示单文件模型

    Returns:
        True 表示安装成功
    """
    url = get_model_url(paddle_name)
    if not url:
        logger.error("无法生成下载 URL: %s", paddle_name)
        return False

    target_name = os.path.basename(target_dir)
    dest_dir = os.path.join(target_dir, subdir) if subdir else target_dir
    onnx_path = os.path.join(dest_dir, "inference.onnx")

    if os.path.isfile(onnx_path):
        return True

    # ── 优先：ModelScope 直下 ONNX（无需 paddlex 转换）──
    if is_modelscope_onnx_supported(paddle_name) and _check_modelscope():
        print(f"")
        print(f"  ┌{'─'*50}┐")
        print(f"  │  🔧 自动安装模型: {paddle_name}")
        print(f"  │     目标位置: models/{target_name}/{subdir or ''}")
        print(f"  └{'─'*50}┘")
        if _download_from_modelscope(paddle_name, dest_dir):
            print(f"  └{'─'*50}┘\n")
            return True
        print(f"  │  ↩ ModelScope 下载失败，回退到 BOS + paddlex 转换流程")

    # ── 回退：BOS 下载 Paddle 模型 + paddlex 转换 ONNX ──
    if not _check_paddlex():
        print(f"  │  ⚠ paddlex 未安装，无法自动转换。pip install paddlex")
        return False

    print(f"")
    print(f"  ┌{'─'*50}┐")
    print(f"  │  🔧 自动安装模型: {paddle_name}")
    print(f"  │     目标位置: models/{target_name}/{subdir or ''}")
    print(f"  └{'─'*50}┘")

    with tempfile.TemporaryDirectory(prefix="paddleocr_onnx_") as tmpdir:
        # 1. 下载
        tar_name = f"{paddle_name}_infer.tar"
        tar_path = os.path.join(tmpdir, tar_name)
        try:
            _download_file(url, tar_path)
        except Exception as e:
            print(f"  │  ❌ 下载失败: {e}")
            return False

        # 2. 解压
        extract_dir = os.path.join(tmpdir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        print(f"  │  📦 解压中...")
        try:
            with tarfile.open(tar_path, "r") as tar:
                tar.extractall(extract_dir)
            print(f"  │  ✅ 解压完成")
        except Exception as e:
            print(f"  │  ❌ 解压失败: {e}")
            return False

        # 找到模型目录（通常 extracted/ 下第一层）
        paddle_model_dir = extract_dir
        entries = os.listdir(extract_dir)
        model_dirs = [e for e in entries if os.path.isdir(os.path.join(extract_dir, e))]
        if len(model_dirs) == 1:
            paddle_model_dir = os.path.join(extract_dir, model_dirs[0])

        # 3. Paddle → ONNX（SLANet 用 opset 9 避开 Loop 算子兼容性问题）
        opset = "9" if "slanet" in paddle_name.lower() or "slanext" in paddle_name.lower() else "11"
        print(f"  │  🔄 转换 Paddle → ONNX (opset={opset})...")
        convert_cmd = [
            sys.executable, "-m", "paddlex",
            "--paddle2onnx",
            "--paddle_model_dir", paddle_model_dir,
            "--onnx_model_dir", paddle_model_dir,
            "--opset_version", opset,
        ]
        try:
            result = subprocess.run(convert_cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                print(f"  │  ❌ 转换失败")
                logger.error("转换失败:\n%s", result.stderr[:1000])
                return False
            print(f"  │  ✅ ONNX 转换完成")
        except subprocess.TimeoutExpired:
            print(f"  │  ❌ 转换超时 (>10min)")
            return False
        except Exception as e:
            print(f"  │  ❌ 转换异常: {e}")
            return False

        # 4. 安装 — 复制全部文件（ONNX + 配置 + 字典）
        onnx_src = os.path.join(paddle_model_dir, "inference.onnx")
        if not os.path.isfile(onnx_src):
            print(f"  │  ❌ 转换后未找到 inference.onnx")
            return False

        onnx_size = os.path.getsize(onnx_src) / (1024 * 1024)
        os.makedirs(dest_dir, exist_ok=True)

        copied = 0
        for item in os.listdir(paddle_model_dir):
            src = os.path.join(paddle_model_dir, item)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(dest_dir, item))
                copied += 1

        path_display = f"models/{target_name}/{subdir}/" if subdir else f"models/{target_name}/"
        print(f"  │  ✅ 已安装 {copied} 个文件到 {path_display} (onnx: {onnx_size:.1f} MB)")
    print(f"  └{'─'*50}┘\n")
    return True


# ═══════════════════════════════════════════════════════════════
#  对外入口
# ═══════════════════════════════════════════════════════════════

def auto_download_model(hint: str, onnx_file: str = "") -> bool:
    """智能自动下载：给定本地目录名或 ONNX 路径，自动下载缺失模型。

    OCR 模型遵循 ``模型名/det/`` + ``模型名/rec/`` 目录结构。
    例如 ``PP-OCRv6_small_det`` → 安装到 ``models/PP-OCRv6_small/det/``

    Args:
        hint: 本地目录名（如 ``PP-OCRv6_small_det``）或路径（如 ``PP-OCRv6_small/det``）
        onnx_file: 期待的 ONNX 文件路径（如已存在则跳过）

    Returns:
        True 表示模型就绪
    """
    if onnx_file and os.path.isfile(onnx_file):
        return True

    # 提取关键路径信息
    hint_norm = hint.replace("\\", "/").rstrip("/")
    parts = hint_norm.split("/")

    # 解析 subdir：路径中包含 det/ 或 rec/
    subdir = ""
    if "det" in parts[-2:]:
        subdir = "det"
    elif "rec" in parts[-2:]:
        subdir = "rec"

    # 解析 Paddle 模型名
    # 情况1: hint = "PP-OCRv6_small_det" → paddle_name = "PP-OCRv6_small_det"
    # 情况2: hint = "PP-OCRv6_small/det" → paddle_name = "PP-OCRv6_small_det"
    name = parts[-1]
    if subdir and name == subdir:
        # 路径模式: parts[-2] = "PP-OCRv6_small", parts[-1] = "det"
        name = f"{parts[-2]}_{subdir}"
    paddle_name = find_paddle_name(name)
    if not paddle_name:
        logger.debug("未在注册表中找到模型: %s", hint)
        return False

    # 确定目标目录
    # OCR 模型: paddle_name = "PP-OCRv6_small_det" → dir="PP-OCRv6_small", subdir="det"
    model_dirname = paddle_name
    if paddle_name.endswith("_det"):
        model_dirname = paddle_name[:-4]
        subdir = "det"
    elif paddle_name.endswith("_rec"):
        model_dirname = paddle_name[:-4]
        subdir = "rec"

    target_dir = os.path.join(_get_models_root(), "models", model_dirname)
    return download_and_install(paddle_name, target_dir, subdir)


def ensure_models(*hints: str) -> dict:
    """批量确保模型可用。

    Returns:
        {hint: "ready"/"installed"/"failed"}
    """
    results = {}
    for h in hints:
        ok = auto_download_model(h)
        results[h] = "ready" if ok else "failed"
    return results
