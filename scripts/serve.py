#!/usr/bin/env python3
"""moran-swipe 手机局域网原型与真手指轨迹录制服务端（纯 Python 标准库）。

功能：
1. 静态托管 web/ 网页触控键盘原型，并对 data/moran_swipe_lexicon.json 提供内存 Gzip 加速传输。
2. 提供 POST /api/recordings，将手机录制的真手指滑行轨迹以 JSONL 原子追加到 data/recordings/sessions.jsonl。
3. 提供 GET /api/status 与 POST /api/rebuild（只读重编词典并热更新内存缓存）。
"""

from __future__ import annotations

import argparse
import gzip
import http.server
import json
import mimetypes
import pathlib
import socket
import sys
import threading
import time
from typing import List

import build_lexicon as bl

ROOT = pathlib.Path(__file__).resolve().parent.parent
M2_DIR = ROOT / "m2"
if str(M2_DIR) not in sys.path:
    sys.path.insert(0, str(M2_DIR))

try:
    from neural_service import NeuralSwipeService
except Exception:  # noqa: BLE001
    NeuralSwipeService = None  # type: ignore[assignment,misc]

WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data"
LEXICON_PATH = DATA_DIR / "moran_swipe_lexicon.json"
RECORDINGS_DIR = DATA_DIR / "recordings"
RECORDINGS_FILE = RECORDINGS_DIR / "sessions.jsonl"

WRITE_LOCK = threading.Lock()
CACHE_LOCK = threading.Lock()
NEURAL_SERVICE = NeuralSwipeService(ROOT, LEXICON_PATH) if NeuralSwipeService is not None else None


class LexiconCache:
    """缓存词典原始字节与 Gzip 压缩字节，局域网手机加载仅 ~600KB。"""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.mtime: float = -1.0
        self.raw: bytes = b""
        self.gz: bytes = b""
        self.meta: dict = {}

    def ensure_loaded(self) -> None:
        with CACHE_LOCK:
            if not self.path.exists():
                raise FileNotFoundError(f"词典索引不存在：{self.path}，请先运行 scripts/build_lexicon.py")
            mt = self.path.stat().st_mtime
            if mt != self.mtime:
                raw = self.path.read_bytes()
                self.raw = raw
                self.gz = gzip.compress(raw, compresslevel=6)
                parsed = json.loads(raw.decode("utf-8"))
                self.meta = parsed.get("meta", {})
                self.mtime = mt


LEXICON_CACHE = LexiconCache(LEXICON_PATH)


def count_recordings() -> int:
    if not RECORDINGS_FILE.exists():
        return 0
    with WRITE_LOCK:
        with RECORDINGS_FILE.open("rb") as fh:
            return sum(1 for line in fh if line.strip())


def list_lan_ipv4() -> List[str]:
    ips: List[str] = []
    try:
        # 通过 UDP 探测默认出网接口 IP（不发真实数据包）
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.append(ip)
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


class MoranSwipeHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # 仅保留精简请求日志，避免轨迹录制刷屏
        if self.path.startswith("/api/"):
            super().log_message(format, *args)

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, status: int, body: bytes, content_type: str, *, gzipped: bool = False, cache: str = "no-cache") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if gzipped:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path_only = self.path.split("?", 1)[0]

        if path_only == "/api/status":
            try:
                LEXICON_CACHE.ensure_loaded()
                meta = LEXICON_CACHE.meta
            except FileNotFoundError as exc:
                self.send_json(503, {"ok": False, "error": str(exc)})
                return
            self.send_json(
                200,
                {
                    "ok": True,
                    "lexicon_meta": meta,
                    "recordings_count": count_recordings(),
                    "recordings_file": str(RECORDINGS_FILE),
                    "neural_engines": NEURAL_SERVICE.list_engines() if NEURAL_SERVICE is not None else [],
                },
            )
            return

        if path_only == "/api/models":
            engines = NEURAL_SERVICE.list_engines() if NEURAL_SERVICE is not None else []
            self.send_json(
                200,
                {
                    "ok": True,
                    "ort_available": bool(NEURAL_SERVICE is not None and NEURAL_SERVICE.ort_available),
                    "engines": engines,
                },
            )
            return

        if path_only == "/data/moran_swipe_lexicon.json":
            try:
                LEXICON_CACHE.ensure_loaded()
            except FileNotFoundError as exc:
                self.send_json(404, {"ok": False, "error": str(exc)})
                return
            accept_enc = self.headers.get("Accept-Encoding", "")
            if "gzip" in accept_enc.lower():
                self.send_bytes(
                    200,
                    LEXICON_CACHE.gz,
                    "application/json; charset=utf-8",
                    gzipped=True,
                    cache="no-cache",
                )
            else:
                self.send_bytes(
                    200,
                    LEXICON_CACHE.raw,
                    "application/json; charset=utf-8",
                    gzipped=False,
                    cache="no-cache",
                )
            return

        # 静态资源映射至 web/
        rel = "index.html" if path_only in ("/", "") else path_only.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_json(404, {"ok": False, "error": f"Not found: {path_only}"})
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js" or target.suffix == ".mjs":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"

        self.send_bytes(200, target.read_bytes(), ctype, cache="no-cache")

    def do_POST(self) -> None:
        path_only = self.path.split("?", 1)[0]
        content_len = int(self.headers.get("Content-Length", "0") or "0")
        if content_len > 2 * 1024 * 1024:
            self.send_json(413, {"ok": False, "error": "Payload too large"})
            return
        raw = self.rfile.read(content_len) if content_len > 0 else b"{}"

        if path_only == "/api/recordings":
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self.send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            if not isinstance(payload, dict) or not isinstance(payload.get("points"), list):
                self.send_json(400, {"ok": False, "error": "Missing points list"})
                return

            record = {
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "client_ip": self.client_address[0],
                **payload,
            }
            RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            with WRITE_LOCK:
                with RECORDINGS_FILE.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()

            self.send_json(200, {"ok": True, "recordings_count": count_recordings()})
            return

        if path_only == "/api/decode_neural":
            if NEURAL_SERVICE is None or not NEURAL_SERVICE.ort_available:
                self.send_json(503, {"ok": False, "error": "Neural ONNX runtime not available"})
                return
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self.send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return
            engine_id = str(payload.get("engine") or "").strip()
            points = payload.get("points")
            if not engine_id or not isinstance(points, list):
                self.send_json(400, {"ok": False, "error": "Missing engine or points"})
                return
            try:
                res = NEURAL_SERVICE.decode(
                    engine_id,
                    points,
                    payload.get("layout") or {},
                    top_k=int(payload.get("top_k", 8)),
                    beam_width=int(payload.get("beam_width", 80)),
                )
                self.send_json(200, res)
            except (KeyError, FileNotFoundError) as exc:
                self.send_json(404, {"ok": False, "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self.send_json(500, {"ok": False, "error": str(exc)})
            return

        if path_only == "/api/rebuild":
            upstream = DATA_DIR / "upstream"
            try:
                lexicon = bl.build_lexicon(upstream)
                LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
                LEXICON_PATH.write_text(
                    json.dumps(lexicon, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
                LEXICON_CACHE.ensure_loaded()
                self.send_json(200, {"ok": True, "lexicon_meta": lexicon["meta"]})
            except Exception as exc:  # noqa: BLE001
                self.send_json(500, {"ok": False, "error": str(exc)})
            return

        self.send_json(404, {"ok": False, "error": f"Unknown API: {path_only}"})


def main() -> int:
    parser = argparse.ArgumentParser(description="启动 moran-swipe 局域网触控键盘原型服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0 供局域网手机访问）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--auto-build", action="store_true", help="词典不存在时自动编译")
    args = parser.parse_args()

    if not LEXICON_PATH.exists():
        if args.auto_build:
            print("[moran-swipe] 未找到编译好的词典，正在自动只读编译...")
            bl.main([])
        else:
            print(f"[moran-swipe] 警告：未找到 {LEXICON_PATH}，正在自动编译一次...")
            bl.main([])

    LEXICON_CACHE.ensure_loaded()
    meta = LEXICON_CACHE.meta
    server = http.server.ThreadingHTTPServer((args.host, args.port), MoranSwipeHandler)

    print("=" * 62)
    print(f"[moran-swipe] 局域网原型服务已启动（端口 {args.port}）")
    print(f"  词典：{meta.get('unique_codes')} 唯一码 / 飞键 {meta.get('fly_rules')} / Gzip {len(LEXICON_CACHE.gz)/1024:.0f} KB")
    print(f"  录制存储：{RECORDINGS_FILE}（已有 {count_recordings()} 条轨迹）")
    print(f"  本机访问：http://127.0.0.1:{args.port}/")
    for ip in list_lan_ipv4():
        print(f"  手机局域网访问：http://{ip}:{args.port}/")
    print("=" * 62)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[moran-swipe] 服务已停止。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
