"""极简 Web 框架 + OCR Web Demo"""

import json
import io
import os
import re
import sys
import tempfile
import time
import base64
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, quote
from xml.sax.saxutils import escape as _xml_escape

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from inference import PaddleOCR_ONNX, PPStructureV3
from inference.pp_structurev3 import _html_table_to_docx

# ── 全局 OCR 引擎（惰性初始化，支持模型/功能选项切换） ──
_engine: PaddleOCR_ONNX | None = None
_current_model: str = ""
_current_options: dict = {}

# ── 全局版面解析引擎 ──
_layout_engine: PPStructureV3 | None = None
_layout_current_opts: dict = {}


def get_engine(model: str = "", auto_orient: bool = False,
               auto_unwarp: bool = False, use_gpu: bool = True) -> PaddleOCR_ONNX:
    """获取 OCR 引擎，选项变化时自动重建"""
    global _engine, _current_model, _current_options
    target = model.strip() if model else ""
    opts = {"model": target, "auto_orient": auto_orient, "auto_unwarp": auto_unwarp, "use_gpu": use_gpu}
    if _engine is not None and target == _current_model and opts == _current_options:
        return _engine
    model_dir = os.path.join(ROOT, "models", target) if target else ""
    _engine = PaddleOCR_ONNX(model_dir=model_dir,
                        auto_orient=auto_orient,
                        auto_unwarp=auto_unwarp,
                        use_gpu=use_gpu)
    _current_model = target
    _current_options = opts
    return _engine


def get_layout_engine(layout_model: str = "PP-DocLayout_plus-L",
                      det_model: str = "", rec_model: str = "",
                      cls_model: str = "", unwarp_model: str = "",
                      table_model: str = "", seal_det_model: str = "",
                      use_table_recognition: bool = True,
                      use_seal_recognition: bool = False,
                      use_orient: bool = True,
                      use_unwarp: bool = True,
                      use_gpu: bool = True) -> PPStructureV3:
    """获取版面解析引擎（PPStructureV3），选项变化时自动重建"""
    global _layout_engine, _layout_current_opts
    opts = {"layout": layout_model, "det": det_model, "rec": rec_model,
            "cls": cls_model, "unwarp": unwarp_model, "table_m": table_model,
            "seal_det": seal_det_model, "table": use_table_recognition,
            "seal": use_seal_recognition, "orient": use_orient,
            "unwarp_b": use_unwarp, "gpu": use_gpu}
    if _layout_engine is not None and opts == _layout_current_opts:
        return _layout_engine
    _layout_engine = PPStructureV3(
        layout_detection_model_dir=os.path.join(ROOT, "models", layout_model) if layout_model else "",
        text_detection_model_dir=os.path.join(ROOT, "models", det_model) if det_model else "",
        text_recognition_model_dir=os.path.join(ROOT, "models", rec_model) if rec_model else "",
        doc_orientation_classify_model_dir=os.path.join(ROOT, "models", cls_model) if cls_model else "",
        doc_unwarping_model_dir=os.path.join(ROOT, "models", unwarp_model) if unwarp_model else "",
        table_structure_recognition_model_dir=os.path.join(ROOT, "models", table_model) if table_model else "",
        seal_text_detection_model_dir=os.path.join(ROOT, "models", seal_det_model) if seal_det_model else "",
        use_doc_orientation_classify=use_orient,
        use_doc_unwarping=use_unwarp,
        use_table_recognition=use_table_recognition,
        use_seal_recognition=use_seal_recognition,
        use_formula_recognition=False,
        use_gpu=use_gpu,
        verbose=False,
    )
    _layout_current_opts = opts
    return _layout_engine


# ── 路由表 ──
_routes = {}


def route(path: str, methods: list = None):
    """路由装饰器"""
    methods = methods or ["GET"]

    def deco(fn):
        for m in methods:
            _routes.setdefault(m, {})[path] = fn
        return fn

    return deco


# ── 请求 / 响应 ──

class Request:
    def __init__(self, handler: BaseHTTPRequestHandler):
        parsed = urlparse(handler.path)
        self.path = parsed.path
        self.query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        self.method = handler.command
        self.headers = {k.lower(): v for k, v in handler.headers.items()}
        length = int(self.headers.get("content-length", 0))
        self.body = handler.rfile.read(length) if length else b""


class Response:
    def __init__(self, handler: BaseHTTPRequestHandler):
        self._handler = handler
        self._sent = False

    def _send(self, status: int, content_type: str, data: bytes,
              headers: dict | None = None):
        if self._sent:
            return
        self._sent = True
        self._handler.send_response(status)
        self._handler.send_header("Content-Type", content_type)
        self._handler.send_header("Content-Length", len(data))
        self._handler.send_header("Access-Control-Allow-Origin", "*")
        for name, value in (headers or {}).items():
            if "\r" in name or "\n" in name or "\r" in str(value) or "\n" in str(value):
                continue
            self._handler.send_header(name, str(value))
        self._handler.end_headers()
        self._handler.wfile.write(data)

    def html(self, body: str, status: int = 200):
        self._send(status, "text/html; charset=utf-8", body.encode("utf-8"))

    def json(self, obj, status: int = 200):
        self._send(status, "application/json; charset=utf-8",
                   json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def error(self, status: int, msg: str):
        self.json({"error": msg}, status)

    def download(self, data: bytes, filename: str,
                 content_type: str = "application/octet-stream",
                 headers: dict | None = None):
        """返回浏览器附件下载响应，兼容中文文件名。"""
        filename = os.path.basename(str(filename)).replace('"', "_")
        ascii_name = re.sub(r"[^\x20-\x7e]", "_", filename) or "download"
        disposition = (
            f'attachment; filename="{ascii_name}"; '
            f"filename*=UTF-8''{quote(filename, safe='')}"
        )
        extra_headers = {
            "Content-Disposition": disposition,
            "Access-Control-Expose-Headers": (
                "Content-Disposition, X-Elapsed-Ms, X-Page-Count"
            ),
            "Cache-Control": "no-store",
        }
        extra_headers.update(headers or {})
        self._send(200, content_type, data, extra_headers)


# ── HTTP 请求处理器 ──

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css",
    ".js": "application/javascript",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown; charset=utf-8",
}


class Handler(BaseHTTPRequestHandler):
    """统一请求入口"""

    def do_GET(self):
        self._dispatch()

    def do_POST(self):
        self._dispatch()

    def log_message(self, fmt, *args):
        pass  # 静默日志

    def _dispatch(self):
        req = Request(self)
        resp = Response(self)

        try:
            # 静态资源
            if req.path.startswith("/static/"):
                return self._serve_static(req, resp)

            # 路由匹配
            table = _routes.get(req.method, {})
            for route_path, fn in table.items():
                if route_path == req.path:
                    return fn(req, resp)

            # API 未匹配
            if req.path.startswith("/api/"):
                return resp.error(404, f"Not Found: {req.path}")

            # 默认返回首页
            return self._serve_index(resp)

        except Exception:
            traceback.print_exc()
            resp.error(500, traceback.format_exc())

    def _serve_index(self, resp: Response):
        """返回首页 HTML"""
        index_path = os.path.join(STATIC_DIR, "index.html")
        if not os.path.isfile(index_path):
            return resp.error(404, "index.html not found")
        with open(index_path, "rb") as f:
            resp._send(200, MIME[".html"], f.read())

    def _serve_static(self, req: Request, resp: Response):
        """静态文件服务，从 web_demo/static/ 目录读取"""
        rel = req.path[len("/static/"):]  # 去掉 /static/ 前缀
        safe = rel.replace("\\", "/").split("?")[0]  # 去掉 query string
        filepath = os.path.normpath(os.path.join(STATIC_DIR, safe))
        # 安全检查：确保文件在 STATIC_DIR 内
        if os.path.commonprefix([os.path.abspath(filepath), STATIC_DIR]) != STATIC_DIR:
            return resp.error(403, "Forbidden")
        if not os.path.isfile(filepath):
            return resp.error(404, f"File not found: /static/{safe}")
        ext = os.path.splitext(filepath)[1].lower()
        with open(filepath, "rb") as f:
            data = f.read()
        resp._send(200, MIME.get(ext, "application/octet-stream"), data)

# ── 异步绘图辅助 ──

def _draw_and_encode(processed_img: np.ndarray, results: list,
                     show_text: bool = True) -> tuple:
    """在后台线程中执行绘图 + PNG 编码，返回 (annotated_b64, structure_b64)"""
    from inference import draw_results, draw_structure
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_anno = ex.submit(_encode_one, draw_results, processed_img, results, show_text)
        f_struct = ex.submit(_encode_one, draw_structure, processed_img, results)
        return f_anno.result(), f_struct.result()


def _encode_one(draw_fn, img: np.ndarray, results: list, *args) -> str:
    """调用绘图函数并编码为 base64 字符串"""
    rendered = draw_fn(img, results, *args)
    _, buf = cv2.imencode(".png", rendered)
    return base64.b64encode(buf).decode()


# ── API 路由 ──

@route("/api/ocr", methods=["POST"])
def api_ocr(req: Request, resp: Response):
    """OCR 识别接口"""
    try:
        body = json.loads(req.body) if req.body else {}
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")

    image_b64 = body.get("image", "")
    if not image_b64:
        return resp.error(400, "缺少 image 参数")

    # 模型选择：前端传 "auto" 或不传则用默认模型
    model_name = body.get("model", "")
    if model_name == "auto":
        model_name = ""

    auto_orient = body.get("auto_orient", False)
    auto_unwarp = body.get("auto_unwarp", False)
    use_gpu = body.get("use_gpu", True)

    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(image_b64)
    except Exception:
        return resp.error(400, "Base64 解码失败")

    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return resp.error(400, "无法解码图片")

    # 计时覆盖全流程：引擎获取 + OCR + 绘图 + 编码
    t0 = time.time()
    engine = get_engine(model_name, auto_orient=auto_orient, auto_unwarp=auto_unwarp,
                        use_gpu=use_gpu)
    results = engine.ocr(img)

    # 异步并行绘制标注图与结构图
    annotated_b64 = ""
    structure_b64 = ""
    if results:
        processed = engine.processed_image if engine.processed_image is not None else img
        annotated_b64, structure_b64 = _draw_and_encode(processed, results,
                                                        show_text=False)

    elapsed = round((time.time() - t0) * 1000)

    resp.json({
        "success": True,
        "results": results,
        "count": len(results),
        "elapsed_ms": elapsed,
        "model": engine.model_info["model_name"],
        "annotated_image": annotated_b64,
        "structure_image": structure_b64,
    })


@route("/api/gpu_info", methods=["GET"])
def api_gpu_info(req: Request, resp: Response):
    """返回 GPU 可用性信息"""
    from inference import get_available_providers
    providers = get_available_providers()
    gpu_providers = ["CUDAExecutionProvider", "TensorrtExecutionProvider", "DmlExecutionProvider"]
    has_gpu = any(p in providers for p in gpu_providers)
    resp.json({"has_gpu": has_gpu, "providers": providers})


@route("/api/models", methods=["GET"])
def api_models(req: Request, resp: Response):
    """获取可用模型列表"""
    models_dir = os.path.join(ROOT, "models")
    models = []
    if os.path.isdir(models_dir):
        for name in sorted(os.listdir(models_dir)):
            det = os.path.join(models_dir, name, "det", "inference.onnx")
            rec = os.path.join(models_dir, name, "rec", "inference.onnx")
            if os.path.isfile(det) and os.path.isfile(rec):
                models.append(name)
    resp.json({"models": models, "current": get_engine().model_info["model_name"]})


# ── 配置持久化 ──

_CONFIG_PATH = os.path.join(ROOT, "webui_config.json")

DEFAULT_PIPELINE_CONFIG = {
    "ocr": {
        "det_model": "PP-OCRv6_small",
        "rec_model": "PP-OCRv6_small",
        "cls_model": "PP-LCNet_x1_0_doc_ori",
        "textline_model": "PP-LCNet_x1_0_textline_ori",
        "unwarp_model": "UVDoc",
        "use_gpu": True,
        "use_orient": False,
        "use_unwarp": False,
        "use_textline_orient": False,
    },
    "layout": {
        "layout_model": "PP-DocLayout_plus-L",
        "det_model": "PP-OCRv6_small",
        "rec_model": "PP-OCRv6_small",
        "cls_model": "PP-LCNet_x1_0_doc_ori",
        "unwarp_model": "UVDoc",
        "table_model": "SLANeXt_wired",
        "seal_det_model": "PP-OCRv4_server_seal_det",
        "use_table": True,
        "use_seal": False,
        "use_orient": True,
        "use_unwarp": True,
        "use_gpu": True,
    },
}

def _load_config() -> dict:
    if os.path.isfile(_CONFIG_PATH):
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return dict(DEFAULT_PIPELINE_CONFIG)

def _save_config(cfg: dict) -> None:
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


@route("/api/pipeline_config", methods=["GET", "POST"])
def api_pipeline_config(req: Request, resp: Response):
    if req.method == "GET":
        return resp.json(_load_config())
    # POST: 保存配置
    try:
        cfg = json.loads(req.body) if req.body else {}
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")
    _save_config(cfg)
    resp.json({"success": True, "saved": cfg})


@route("/api/registry_models", methods=["GET"])
def api_registry_models(req: Request, resp: Response):
    """返回注册表中所有模型及其安装状态"""
    from inference.model_registry import ONNX_MODELS
    models_dir = os.path.join(ROOT, "models")

    result = []
    for name in sorted(ONNX_MODELS):
        # 解析目录结构：_det/_rec 后缀 → 父目录 + 子目录
        model_dirname = name
        sub = ""
        if name.endswith("_det"):
            model_dirname = name[:-4]; sub = "det"
        elif name.endswith("_rec"):
            model_dirname = name[:-4]; sub = "rec"

        # 检测安装状态
        installed = False
        checks = [os.path.join(models_dir, model_dirname, "inference.onnx")]
        if sub:
            checks.insert(0, os.path.join(models_dir, model_dirname, sub, "inference.onnx"))
        for c in checks:
            if os.path.isfile(c):
                installed = True
                break

        # 分类
        tag = "other"
        if any(k in name.lower() for k in ("ocrv", "_rec", "_det")):
            tag = "ocr"
        elif any(k in name.lower() for k in ("lcnet",)):
            tag = "classifier"
        elif any(k in name.lower() for k in ("uvdoc",)):
            tag = "unwarp"
        elif any(k in name.lower() for k in ("layout", "picodet", "rt-detr", "doclayout")):
            tag = "layout"
        elif any(k in name.lower() for k in ("slanet", "slanext")):
            tag = "table"
        elif any(k in name.lower() for k in ("seal",)):
            tag = "seal"
        elif any(k in name.lower() for k in ("formula",)):
            tag = "formula"

        result.append({
            "name": name,
            "installed": installed,
            "tag": tag,
        })
    resp.json({"models": result, "total": len(result)})


def _check_model_installed(name: str, models_dir: str) -> bool:
    """检查模型是否已安装（存在 ONNX 文件）"""
    model_dirname = name
    sub = ""
    if name.endswith("_det"):
        model_dirname = name[:-4]; sub = "det"
    elif name.endswith("_rec"):
        model_dirname = name[:-4]; sub = "rec"
    checks = [os.path.join(models_dir, model_dirname, "inference.onnx")]
    if sub:
        checks.insert(0, os.path.join(models_dir, model_dirname, sub, "inference.onnx"))
    return any(os.path.isfile(c) for c in checks)


def _classify_model(name: str) -> str:
    """根据命名规则归类模型"""
    nl = name.lower()
    if any(k in nl for k in ("ocrv",)):
        if nl.endswith("_det"): return "det"
        if nl.endswith("_rec"): return "rec"
        return "ocr"
    if any(k in nl for k in ("lcnet",)): return "classifier"
    if any(k in nl for k in ("uvdoc",)): return "unwarp"
    if any(k in nl for k in ("layout", "picodet", "rt-detr", "doclayout", "docblock")): return "layout"
    if any(k in nl for k in ("slanet", "slanext")): return "table"
    if any(k in nl for k in ("seal",)): return "seal"
    if any(k in nl for k in ("formula",)): return "formula"
    return "other"


@route("/api/model_groups", methods=["GET"])
def api_model_groups(req: Request, resp: Response):
    """返回按功能分类的已安装模型列表，供前端下拉框动态填充"""
    from inference.model_registry import ONNX_MODELS
    models_dir = os.path.join(ROOT, "models")

    groups = {
        "layout": [],       # 版面检测
        "det": [],          # 文本检测 (OCR)
        "rec": [],          # 文本识别 (OCR)
        "classifier": [],   # 方向分类
        "unwarp": [],       # 文档矫正
        "table": [],        # 表格结构识别
        "seal": [],         # 印章检测
        "formula": [],      # 公式识别
    }

    for name in sorted(ONNX_MODELS):
        cat = _classify_model(name)
        if cat not in groups:
            continue
        installed = _check_model_installed(name, models_dir)
        groups[cat].append({"name": name, "installed": installed})

    resp.json(groups)


@route("/manage", methods=["GET"])
def page_manage(req: Request, resp: Response):
    """模型管理页面"""
    path = os.path.join(STATIC_DIR, "manage.html")
    if not os.path.isfile(path):
        return resp.error(404, "manage.html not found")
    with open(path, "rb") as f:
        resp._send(200, MIME[".html"], f.read())


@route("/api/download_model", methods=["POST"])
def api_download_model(req: Request, resp: Response):
    """手动触发模型下载"""
    try:
        body = json.loads(req.body) if req.body else {}
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")
    model = body.get("model", "")
    if not model:
        return resp.error(400, "缺少 model 参数")

    from inference.model_auto_download import auto_download_model
    ok = auto_download_model(model)
    if ok:
        resp.json({"success": True, "message": f"{model} 安装完成"})
    else:
        resp.json({"success": False, "error": f"{model} 安装失败，请检查 paddlex 是否已安装"})

# ── PPStructureV3 结果转换辅助 ──

def _structure_to_layout_response(engine, img: np.ndarray, t0: float):
    """将 PPStructureV3 的 predict 结果转换为旧版 response 格式（兼容前端）"""
    results = engine.predict(img)
    if not results:
        return {
            "layout_image": "",
            "parsing_res_list": [],
            "table_html_list": [],
            "table_text_list": [],
            "seal_res_list": [],
            "normal_text_dict": {},
        }

    res = results[0]
    # 版面检测原始结果（用于可视化）
    raw_layouts = engine._layout_detector.detect(img) if engine._layout_detector else []
    layout_image_b64 = ""
    if raw_layouts:
        annotated = _draw_layout_boxes(img, raw_layouts)
        _, buf = cv2.imencode(".png", annotated)
        layout_image_b64 = base64.b64encode(buf).decode()

    # parsing_res_list：转 dict 格式
    parsing_res_list = [b.to_dict() for b in res.parsing_res_list]

    # 图片块：编码裁剪图为 base64 data URI
    doc_img = res._data.get("doc_preprocessor_image")
    for item in parsing_res_list:
        if item["block_label"] in ("image", "figure") and doc_img is not None:
            x1, y1, x2, y2 = item["block_bbox"]
            crop = doc_img[y1:y2, x1:x2]
            if crop.size > 0:
                _, buf = cv2.imencode(
                    ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                item["image_src"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    # table_html_list：从 table_res_list 提取 pred_html
    table_res_list = res._data.get("table_res_list", [])
    table_html_list = [t.get("pred_html", "") for t in table_res_list]
    table_text_list = [t.get("pred_text", "") for t in table_res_list]

    # seal_res_list
    seal_res_list = res._data.get("seal_res_list", [])

    # normal_text_dict：按 label 分组文本（对齐旧 decode_visual_result）
    normal_text_dict = {}
    for item in parsing_res_list:
        label = item["block_label"]
        content = item.get("block_content", "")
        if label in ("table", "formula", "image", "figure", "chart"):
            continue
        if content:
            key = f"words in {label}"
            normal_text_dict[key] = normal_text_dict.get(key, "") + "\n" + content
    normal_text_dict = {k: v.strip() for k, v in normal_text_dict.items()}

    return {
        "layout_image": layout_image_b64,
        "parsing_res_list": parsing_res_list,
        "table_html_list": table_html_list,
        "table_text_list": table_text_list,
        "seal_res_list": seal_res_list,
        "normal_text_dict": normal_text_dict,
    }


def _draw_layout_boxes(img: np.ndarray, layouts: list) -> np.ndarray:
    """在图片上绘制版面检测框（含类别标签）"""
    from PIL import Image, ImageDraw
    from platform_utils.fonts import get_chinese_font

    COLOR_MAP = {
        # 文本类 — 蓝
        "text": (66, 133, 244), "content": (66, 133, 244),
        "number": (66, 133, 244), "code": (66, 133, 244),
        "date": (66, 133, 244), "list": (66, 133, 244),
        # 标题类 — 红
        "title": (234, 67, 53), "paragraph_title": (234, 67, 53),
        "doc_title": (234, 67, 53), "abstract": (234, 67, 53),
        # 表格类 — 绿
        "table": (52, 168, 83), "table_title": (52, 168, 83),
        # 图片类 — 紫
        "figure": (153, 51, 255), "figure_title": (153, 51, 255),
        "figure_caption": (153, 51, 255), "image": (153, 51, 255),
        # 公式 — 橙
        "formula": (255, 152, 0), "equation": (255, 152, 0),
        "equation_caption": (255, 152, 0), "algorithm": (255, 152, 0),
        # 页眉页脚 — 灰
        "header": (150, 150, 150), "footer": (150, 150, 150),
        "footnote": (150, 150, 150), "reference": (150, 150, 150),
        "page_number": (150, 150, 150),
        # 印章 — 黄
        "stamp": (251, 188, 4), "seal": (251, 188, 4),
    }
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = get_chinese_font(14)

    for lo in layouts:
        bbox = lo["bbox"]
        label = lo.get("label", "")
        score = lo.get("score", 0)
        pts = [(int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3]))]
        color = COLOR_MAP.get(label, (150, 150, 150))

        draw.rectangle(pts, outline=color, width=3)
        tag = f"{label} {score:.2f}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = int(bbox[0]) + 3
        ty = max(0, int(bbox[1]) - th - 4)
        draw.rectangle((tx - 2, ty - 2, tx + tw + 4, ty + th + 4), fill=(*color, 200))
        draw.text((tx, ty), tag, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


@route("/api/layout_parse", methods=["POST"])
def api_layout_parse(req: Request, resp: Response):
    """版面解析接口 — PPStructureV3 纯 ONNX 产线"""
    try:
        body = json.loads(req.body) if req.body else {}
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")

    image_b64 = body.get("image", "")
    if not image_b64:
        return resp.error(400, "缺少 image 参数")

    use_table = body.get("use_table", True)
    use_seal = body.get("use_seal", False)
    layout_model = body.get("layout_model", "PP-DocLayout_plus-L")
    use_gpu = body.get("use_gpu", True)

    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(image_b64)
    except Exception:
        return resp.error(400, "Base64 解码失败")

    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return resp.error(400, "无法解码图片")

    t0 = time.time()
    engine = get_layout_engine(layout_model=layout_model,
                               use_table_recognition=use_table,
                               use_seal_recognition=use_seal,
                               use_gpu=use_gpu)

    r = _structure_to_layout_response(engine, img, t0)
    elapsed = round((time.time() - t0) * 1000)

    resp.json({
        "success": True,
        "layout_image": r["layout_image"],
        "parsing_res_list": r["parsing_res_list"],
        "table_html_list": r["table_html_list"],
        "table_text_list": r["table_text_list"],
        "seal_res_list": r["seal_res_list"],
        "normal_text_dict": r["normal_text_dict"],
        "elapsed_ms": elapsed,
    })


@route("/api/layout_parse_pdf", methods=["POST"])
def api_layout_parse_pdf(req: Request, resp: Response):
    """PDF 版面解析接口 — PPStructureV3 逐页解析"""
    try:
        import fitz
    except ImportError:
        return resp.error(500, "请安装 PyMuPDF: pip install PyMuPDF")

    try:
        body = json.loads(req.body) if req.body else {}
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")

    pdf_b64 = body.get("pdf", "")
    if not pdf_b64:
        return resp.error(400, "缺少 pdf 参数")

    use_table = body.get("use_table", True)
    use_seal = body.get("use_seal", False)
    layout_model = body.get("layout_model", "PP-DocLayout_plus-L")
    use_gpu = body.get("use_gpu", True)

    if "," in pdf_b64:
        pdf_b64 = pdf_b64.split(",", 1)[1]

    try:
        pdf_bytes = base64.b64decode(pdf_b64)
        doc = fitz.open("pdf", pdf_bytes)
    except Exception as e:
        return resp.error(400, f"无法打开 PDF: {e}")

    t_total = time.time()
    engine = get_layout_engine(layout_model=layout_model,
                               use_table_recognition=use_table,
                               use_seal_recognition=use_seal,
                               use_gpu=use_gpu)
    pages_result = []

    for page_num in range(doc.page_count):
        page = doc[page_num]
        mat = fitz.Matrix(150 / 72, 150 / 72)
        pix = page.get_pixmap(matrix=mat)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img = img_array

        t0 = time.time()
        r = _structure_to_layout_response(engine, img, t0)
        elapsed = round((time.time() - t0) * 1000)

        pages_result.append({
            "page": page_num + 1,
            "layout_image": r["layout_image"],
            "parsing_res_list": r["parsing_res_list"],
            "table_html_list": r["table_html_list"],
            "table_text_list": r["table_text_list"],
            "seal_res_list": r["seal_res_list"],
            "elapsed_ms": elapsed,
        })

    doc.close()
    total_elapsed = round((time.time() - t_total) * 1000)

    resp.json({
        "success": True,
        "total_pages": len(pages_result),
        "total_elapsed_ms": total_elapsed,
        "pages": pages_result,
    })


@route("/api/ocr_pdf", methods=["POST"])
def api_ocr_pdf(req: Request, resp: Response):
    """PDF OCR 识别接口 — 逐页转换并识别"""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return resp.error(500, "请安装 PyMuPDF: pip install PyMuPDF")

    try:
        body = json.loads(req.body) if req.body else {}
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")

    pdf_b64 = body.get("pdf", "")
    if not pdf_b64:
        return resp.error(400, "缺少 pdf 参数")

    model_name = body.get("model", "")
    if model_name == "auto":
        model_name = ""
    auto_orient = body.get("auto_orient", False)
    auto_unwarp = body.get("auto_unwarp", False)
    use_gpu = body.get("use_gpu", True)
    # 可选：只识别指定页码范围
    start_page = int(body.get("start_page", 1))
    end_page = int(body.get("end_page", 0))  # 0 表示到最后一页

    if "," in pdf_b64:
        pdf_b64 = pdf_b64.split(",", 1)[1]

    try:
        pdf_bytes = base64.b64decode(pdf_b64)
    except Exception:
        return resp.error(400, "Base64 解码失败")

    try:
        doc = fitz.open("pdf", pdf_bytes)
    except Exception as e:
        return resp.error(400, f"无法打开 PDF: {e}")

    total_pages = doc.page_count
    if end_page <= 0 or end_page > total_pages:
        end_page = total_pages
    if start_page < 1:
        start_page = 1
    if start_page > total_pages:
        start_page = total_pages

    engine = get_engine(model_name, auto_orient=auto_orient, auto_unwarp=auto_unwarp,
                        use_gpu=use_gpu)
    t_total = time.time()

    # 流水线：OCR（主线程） ↔ 绘图 + 编码（后台线程池）
    #  主线程: OCR[0]          OCR[1]          OCR[2] ...
    #  后台:          draw[0]+enc   draw[1]+enc   draw[2]+enc ...
    page_tasks = []  # (page_num, results, count, per_page_elapsed, anno, stru)

    with ThreadPoolExecutor(max_workers=2) as draw_exec:
        drawing_futures = {}

        for page_num in range(start_page - 1, end_page):
            page = doc[page_num]
            # 渲染页面为图片 (200 DPI)
            mat = fitz.Matrix(200 / 72, 200 / 72)
            pix = page.get_pixmap(matrix=mat)
            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n)

            if pix.n == 4:
                img = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            elif pix.n == 1:
                img = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
            else:
                img = img_array

            t0 = time.time()
            results = engine.ocr(img)

            # 提交绘图任务到后台线程池（绘制 + 编码并行）
            if results:
                processed = engine.processed_image if engine.processed_image is not None else img
                future = draw_exec.submit(_draw_and_encode, processed, results, False)
                drawing_futures[page_num] = (future, results, t0)
            else:
                elapsed = round((time.time() - t0) * 1000)
                page_tasks.append((page_num + 1, [], 0, elapsed, "", ""))

        # 收集后台绘图结果
        for page_num in sorted(drawing_futures.keys()):
            future, results, t0 = drawing_futures[page_num]
            annotated_b64, structure_b64 = future.result()
            elapsed = round((time.time() - t0) * 1000)
            page_tasks.append((page_num + 1, results, len(results), elapsed,
                               annotated_b64, structure_b64))

    total_elapsed = round((time.time() - t_total) * 1000)

    # 按页码排序输出
    pages_result = []
    for pg, res, cnt, ela, anno, stru in sorted(page_tasks, key=lambda x: x[0]):
        pages_result.append({
            "page": pg,
            "results": res,
            "count": cnt,
            "elapsed_ms": ela,
            "annotated_image": anno,
            "structure_image": stru,
        })

    doc.close()

    resp.json({
        "success": True,
        "total_pages": len(pages_result),
        "model": engine.model_info["model_name"],
        "total_elapsed_ms": total_elapsed,  # 墙钟总耗时
        "pages": pages_result,
    })


# ── PDF 浏览器导出辅助 ──

_DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def _safe_export_stem(value: str, default: str = "ppstructure_result") -> str:
    """清理用户提供的下载文件名，始终只返回安全的文件主体名。"""
    name = os.path.basename(str(value or "").strip())
    stem = os.path.splitext(name)[0]
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
    return (stem or default)[:120]


def _pdf_to_structured(pdf_b64: str, use_table: bool, use_seal: bool,
                       use_gpu: bool,
                       layout_model: str = "PP-DocLayout_plus-L") -> list:
    """将 PDF 逐页解析为 StructureResult 列表。"""
    import fitz

    if "," in pdf_b64:
        pdf_b64 = pdf_b64.split(",", 1)[1]
    pdf_bytes = base64.b64decode(pdf_b64, validate=True)
    doc = fitz.open("pdf", pdf_bytes)
    try:
        engine = get_layout_engine(
            layout_model=layout_model,
            use_table_recognition=use_table,
            use_seal_recognition=use_seal,
            use_gpu=use_gpu,
        )
        results_list = []
        for page_num in range(doc.page_count):
            page = doc[page_num]
            mat = fitz.Matrix(200 / 72, 200 / 72)
            pix = page.get_pixmap(matrix=mat)
            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:
                img = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img = img_array
            page_results = engine.predict(img)
            results_list.append(page_results[0] if page_results else None)
        return results_list
    finally:
        doc.close()


def _save_export_images(res, temp_dir: str, page_number: int):
    """将当前页的图片块写入请求级临时目录。"""
    source = res._data.get("doc_preprocessor_image")
    if source is None:
        return {}, []

    img_dir = os.path.join(temp_dir, "imgs")
    os.makedirs(img_dir, exist_ok=True)
    height, width = source.shape[:2]
    image_paths = {}
    assets = []

    for block_index, block in enumerate(res.parsing_res_list):
        if block.label not in ("image", "figure", "seal"):
            continue
        x1, y1, x2, y2 = [int(v) for v in block.bbox]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = source[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        asset_name = (
            f"page_{page_number:04d}_block_{block_index:04d}_"
            f"{x1}_{y1}_{x2}_{y2}.jpg"
        )
        relative_path = f"imgs/{asset_name}"
        absolute_path = os.path.join(img_dir, asset_name)
        if cv2.imwrite(absolute_path, crop):
            image_paths[block_index] = relative_path
            assets.append((absolute_path, relative_path))

    return image_paths, assets


def _build_word_bytes(results: list, temp_dir: str) -> bytes:
    """在内存中生成合并后的 Word 文档。"""
    from docx import Document
    from docx.shared import Pt, Inches

    document = Document()
    document.styles["Normal"].font.size = Pt(11)
    valid_pages = [(index, res) for index, res in enumerate(results) if res]

    for valid_index, (page_index, res) in enumerate(valid_pages):
        image_paths, _ = _save_export_images(res, temp_dir, page_index + 1)
        document.add_heading(f"第 {page_index + 1} 页", level=1)

        for block_index, block in enumerate(res.parsing_res_list):
            label = block.label
            content = block.content or ""
            if label in ("image", "figure", "seal"):
                relative_path = image_paths.get(block_index)
                if relative_path:
                    document.add_picture(
                        os.path.join(temp_dir, *relative_path.split("/")),
                        width=Inches(4.5),
                    )
            elif not content:
                continue
            elif label == "table":
                try:
                    _html_table_to_docx(document, content, font_size=9)
                except Exception:
                    run = document.add_paragraph().add_run("[表格]")
                    run.font.size = Pt(9)
            elif label == "formula":
                document.add_paragraph(f"$${content}$$")
            elif label == "doc_title":
                document.add_heading(content.strip(), level=2)
            elif label in ("paragraph_title", "abstract_title"):
                document.add_heading(content.strip(), level=3)
            else:
                document.add_paragraph(content.strip())

        if valid_index < len(valid_pages) - 1:
            document.add_page_break()

    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def _build_markdown_bundle(results: list, temp_dir: str):
    """生成跨页 Markdown，以及它引用的图片资源清单。"""
    markdown_pages = []
    assets = []
    for page_index, res in enumerate(results):
        if res is None:
            continue
        image_paths, page_assets = _save_export_images(
            res, temp_dir, page_index + 1
        )
        markdown_pages.append(res.to_markdown(img_paths=image_paths))
        assets.extend(page_assets)
    return PPStructureV3.concatenate_markdown_pages(markdown_pages), assets


def _build_export_zip(stem: str, markdown: str, assets: list,
                      word_bytes: bytes | None = None) -> bytes:
    """生成包含 Markdown/图片以及可选 Word 的内存 ZIP。"""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{stem}.md", markdown.encode("utf-8"))
        if word_bytes is not None:
            archive.writestr(f"{stem}.docx", word_bytes)
        for absolute_path, relative_path in assets:
            archive.write(absolute_path, relative_path)
    return output.getvalue()


def _parse_export_request(req: Request):
    body = json.loads(req.body) if req.body else {}
    pdf_b64 = body.get("pdf", "")
    if not pdf_b64:
        raise ValueError("缺少 pdf 参数")
    return body, pdf_b64


def _run_pdf_export(body: dict, pdf_b64: str):
    return _pdf_to_structured(
        pdf_b64,
        body.get("use_table", True),
        body.get("use_seal", False),
        body.get("use_gpu", True),
        body.get("layout_model", "PP-DocLayout_plus-L"),
    )


def _export_headers(elapsed_ms: int, results: list) -> dict:
    return {
        "X-Elapsed-Ms": str(elapsed_ms),
        "X-Page-Count": str(sum(1 for result in results if result)),
    }


@route("/api/pdf_to_word", methods=["POST"])
def api_pdf_to_word(req: Request, resp: Response):
    """解析 PDF，并将 Word 作为浏览器附件直接返回。"""
    try:
        body, pdf_b64 = _parse_export_request(req)
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")
    except ValueError as exc:
        return resp.error(400, str(exc))

    started = time.time()
    try:
        results = _run_pdf_export(body, pdf_b64)
        stem = _safe_export_stem(body.get("filename", "ppstructure_result.docx"))
        with tempfile.TemporaryDirectory(prefix="ppstructure_word_") as temp_dir:
            word_bytes = _build_word_bytes(results, temp_dir)
    except ImportError:
        return resp.error(500, "请安装 python-docx: pip install python-docx")
    except Exception as exc:
        return resp.error(500, f"Word 导出失败: {exc}")

    elapsed = round((time.time() - started) * 1000)
    resp.download(
        word_bytes,
        f"{stem}.docx",
        _DOCX_MIME,
        _export_headers(elapsed, results),
    )


@route("/api/pdf_to_md", methods=["POST"])
def api_pdf_to_md(req: Request, resp: Response):
    """解析 PDF，并以 ZIP 返回 Markdown 及其图片资源。"""
    try:
        body, pdf_b64 = _parse_export_request(req)
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")
    except ValueError as exc:
        return resp.error(400, str(exc))

    started = time.time()
    try:
        results = _run_pdf_export(body, pdf_b64)
        stem = _safe_export_stem(body.get("filename", "ppstructure_result.md"))
        with tempfile.TemporaryDirectory(prefix="ppstructure_markdown_") as temp_dir:
            markdown, assets = _build_markdown_bundle(results, temp_dir)
            archive_bytes = _build_export_zip(stem, markdown, assets)
    except Exception as exc:
        return resp.error(500, f"Markdown 导出失败: {exc}")

    elapsed = round((time.time() - started) * 1000)
    resp.download(
        archive_bytes,
        f"{stem}_markdown.zip",
        "application/zip",
        _export_headers(elapsed, results),
    )


@route("/api/pdf_to_all", methods=["POST"])
def api_pdf_to_all(req: Request, resp: Response):
    """解析 PDF，并以 ZIP 返回 Word、Markdown 和图片资源。"""
    try:
        body, pdf_b64 = _parse_export_request(req)
    except json.JSONDecodeError:
        return resp.error(400, "Invalid JSON")
    except ValueError as exc:
        return resp.error(400, str(exc))

    started = time.time()
    try:
        results = _run_pdf_export(body, pdf_b64)
        stem = _safe_export_stem(body.get("filename", "ppstructure_result"))
        with tempfile.TemporaryDirectory(prefix="ppstructure_all_") as temp_dir:
            markdown, assets = _build_markdown_bundle(results, temp_dir)
            word_bytes = _build_word_bytes(results, temp_dir)
            archive_bytes = _build_export_zip(
                stem, markdown, assets, word_bytes=word_bytes
            )
    except ImportError:
        return resp.error(500, "请安装 python-docx: pip install python-docx")
    except Exception as exc:
        return resp.error(500, f"全部导出失败: {exc}")

    elapsed = round((time.time() - started) * 1000)
    resp.download(
        archive_bytes,
        f"{stem}_all.zip",
        "application/zip",
        _export_headers(elapsed, results),
    )





# ── 引擎预热 ──

def warmup_engine(use_gpu: bool = True):
    """启动时预加载 OCR 引擎并执行一次推理预热。

    将耗时的模型加载 + GPU 内存分配 + CUDA 编译等操作提前到启动阶段，
    避免首个用户请求时出现长时间等待。
    """
    import time
    from inference import get_available_providers

    providers = get_available_providers()
    gpu_info = providers[0] if providers else "CPU"

    print(f"  │  正在初始化 OCR 引擎 ({gpu_info})...")
    t0 = time.time()
    engine = get_engine(use_gpu=use_gpu)
    load_ms = (time.time() - t0) * 1000

    # 用一张微小图片做一次完整推理，预热 GPU 显存分配和 CUDA 编译
    warmup_img = np.zeros((64, 128, 3), dtype=np.uint8)
    warmup_img[:] = (255, 255, 255)  # 白色背景
    t1 = time.time()
    engine.ocr(warmup_img)
    warmup_ms = (time.time() - t1) * 1000

    print(f"  │  模型加载: {load_ms:.0f}ms  │  推理预热: {warmup_ms:.0f}ms")
    return engine


# ── 启动 Server ──

def main(host="0.0.0.0", port=7788):
    print(f"\n  ┌{'─'*48}┐")
    print(f"  │  PP-OCR ONNX Runtime Web Demo                    │")
    print(f"  │                                                  │")

    # 启动时预热引擎（GPU 内存分配 + CUDA 编译等耗时操作提前完成）
    warmup_engine(use_gpu=True)

    # 预热版面解析引擎（如果模型可用）
    try:
        print(f"  │  正在初始化版面解析引擎 (PPStructureV3)...")
        layout_eng = get_layout_engine(use_gpu=True)
        warmup_img = np.zeros((64, 128, 3), dtype=np.uint8)
        warmup_img[:] = (255, 255, 255)
        layout_eng.predict(warmup_img)
        print(f"  │  版面解析引擎就绪")
    except Exception as e:
        print(f"  │  版面解析引擎跳过: {type(e).__name__}: {e}")

    print(f"  │                                                  │")
    print(f"  │  ➜ 打开浏览器访问: http://localhost:{port}          │")
    print(f"  │                                                  │")
    print(f"  └{'─'*48}┘\n")
    server = HTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  服务器已关闭")
        server.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PP-OCR Web Demo")
    parser.add_argument("--port", type=int, default=7788, help="端口号 (默认 7788)")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址 (默认 0.0.0.0)")
    args = parser.parse_args()
    main(args.host, args.port)
