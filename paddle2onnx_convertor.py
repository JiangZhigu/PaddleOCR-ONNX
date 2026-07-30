"""
Paddle → ONNX 模型转换脚本

用法:
    python convert_to_onnx.py <paddle_model_dir> [--opset_version <N>]

示例:
    python convert_to_onnx.py models/UVDoc
    python convert_to_onnx.py models/UVDoc --opset_version 10
"""

import subprocess
import sys
import argparse


PADDLE_VERSION = "3.0.0.dev20250426"
PADDLE_INSTALL_CMD = [
    sys.executable, "-m", "pip", "install", "--pre",
    f"paddlepaddle=={PADDLE_VERSION}",
    "-i", "https://www.paddlepaddle.org.cn/packages/nightly/cpu/",
]

DEFAULT_OPSET = 11


def get_installed_paddle_version() -> str | None:
    """从 pip list 中提取当前已安装的 paddlepaddle 版本号，未安装返回 None"""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "list"],
        capture_output=True, text=True
    )
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "paddlepaddle":
            return parts[1]
    return None


def ensure_paddlepaddle():
    """确保安装了正确版本的 paddlepaddle，版本不对则先卸载再重装"""
    installed_ver = get_installed_paddle_version()

    if installed_ver == PADDLE_VERSION:
        print(f"[OK] paddlepaddle {PADDLE_VERSION} 已安装")
        return

    # 有旧版本 → 先卸载
    if installed_ver is not None:
        print(f"[INFO] 检测到 paddlepaddle {installed_ver}，与目标版本 {PADDLE_VERSION} 不符，卸载中...")
        uninstall_result = subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "paddlepaddle", "-y"],
            capture_output=True, text=True,
        )
        if uninstall_result.returncode != 0:
            print(f"[WARN] 卸载失败: {uninstall_result.stderr.strip()}")
            print(f"[WARN] 请手动执行: pip uninstall paddlepaddle -y")
        else:
            print("[OK] 旧版本已卸载")

    # 安装目标版本
    print(f"[INFO] 正在安装 paddlepaddle {PADDLE_VERSION} ...")
    result = subprocess.run(PADDLE_INSTALL_CMD)
    if result.returncode != 0:
        print("[ERROR] paddlepaddle 安装失败，请检查网络或手动安装")
        print(f"  手动命令: {' '.join(PADDLE_INSTALL_CMD)}")
        sys.exit(1)
    print(f"[OK] paddlepaddle {PADDLE_VERSION} 安装完成")


def convert_paddle_to_onnx(model_dir: str, opset_version: int = DEFAULT_OPSET):
    """执行 paddlex 转换命令"""
    cmd = [
        "paddlex",
        "--paddle2onnx",
        "--paddle_model_dir", model_dir,
        "--onnx_model_dir", model_dir,
        "--opset_version", str(opset_version),
    ]

    print(f"[INFO] 执行: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"[OK] 转换成功！ONNX 模型已输出到: {model_dir}")
    else:
        print(f"[ERROR] 转换失败，返回码: {result.returncode}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="Paddle → ONNX 模型转换工具"
    )
    parser.add_argument(
        "model_dir",
        help="Paddle 模型所在目录（ONNX 也会输出到此目录）",
    )
    parser.add_argument(
        "--opset_version", "-o",
        type=int,
        default=DEFAULT_OPSET,
        help=f"ONNX opset 版本 (默认: {DEFAULT_OPSET})",
    )

    args = parser.parse_args()

    # 1. 确保 paddlepaddle 已安装
    ensure_paddlepaddle()

    # 2. 执行转换
    convert_paddle_to_onnx(args.model_dir, args.opset_version)


if __name__ == "__main__":
    main()
