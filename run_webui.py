"""PaddleOCR-ONNX WebUI 快速启动入口。

双击或命令行运行即可启动 WebUI，并在服务就绪后自动打开浏览器。

用法:
    python run_webui.py                  # 默认 0.0.0.0:7788
    python run_webui.py --port 8080      # 指定端口
    python run_webui.py --host 127.0.0.1 --port 8080
    python run_webui.py --no-browser     # 不自动打开浏览器
"""

import argparse
import os
import sys
import threading
import time
import webbrowser

# 确保能导入项目内的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def open_browser_later(url: str, delay: float = 2.0) -> None:
    """延迟打开浏览器，给服务一点启动时间。"""
    def _open() -> None:
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open, daemon=True).start()


def wait_if_double_clicked() -> None:
    """双击运行时窗口会闪退，这里等待用户按键后再关闭。"""
    try:
        input("\n按回车键关闭窗口...")
    except EOFError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="PaddleOCR-ONNX WebUI 快速启动")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址 (默认 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7788, help="端口号 (默认 7788)")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    print("=" * 50)
    print("   PaddleOCR-ONNX  WebUI 快速启动")
    print("=" * 50)

    url = f"http://localhost:{args.port}"
    if not args.no_browser:
        print(f"  将在 2 秒后自动打开浏览器: {url}")
        open_browser_later(url, delay=2.0)

    # 导入并启动 WebUI 服务
    try:
        from webui import webui
    except ImportError as exc:
        print(f"\n[错误] 导入 webui 模块失败: {exc}")
        print("请先安装依赖:  pip install -r requirements.txt")
        wait_if_double_clicked()
        sys.exit(1)

    print("  正在启动服务（首次启动需加载模型，请稍候）...\n")
    try:
        webui.main(host=args.host, port=args.port)
    except KeyboardInterrupt:
        print("\n服务已停止。")
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"\n[错误] 服务启动失败: {exc}")
        traceback.print_exc()
        wait_if_double_clicked()
        sys.exit(1)


if __name__ == "__main__":
    main()
