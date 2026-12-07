#!/usr/bin/env python3
"""局域网服务端静态资源、Gzip 词典下发与轨迹录制接口端到端测试。"""

from __future__ import annotations

import gzip
import http.server
import json
import pathlib
import sys
import tempfile
import threading
import unittest
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import serve as srv  # noqa: E402


class ServerApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.orig_rec_dir = srv.RECORDINGS_DIR
        self.orig_rec_file = srv.RECORDINGS_FILE
        srv.RECORDINGS_DIR = pathlib.Path(self.tmp_dir.name)
        srv.RECORDINGS_FILE = srv.RECORDINGS_DIR / "sessions.jsonl"

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), srv.MoranSwipeHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        srv.RECORDINGS_DIR = self.orig_rec_dir
        srv.RECORDINGS_FILE = self.orig_rec_file
        self.tmp_dir.cleanup()

    def test_static_gzip_lexicon_and_recording_roundtrip(self) -> None:
        base = f"http://127.0.0.1:{self.port}"

        # 1) 静态首页与 JS 模块
        with urllib.request.urlopen(f"{base}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("Moran Swipe", html)

        with urllib.request.urlopen(f"{base}/shark2.js") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("javascript", resp.headers.get("Content-Type", ""))

        # 2) /api/status
        with urllib.request.urlopen(f"{base}/api/status") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(st["ok"])
            self.assertEqual(st["recordings_count"], 0)
            self.assertGreater(st["lexicon_meta"]["unique_codes"], 10000)

        # 3) Gzip 压缩词典传输
        req_gz = urllib.request.Request(
            f"{base}/data/moran_swipe_lexicon.json",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req_gz) as resp:
            self.assertEqual(resp.headers.get("Content-Encoding"), "gzip")
            raw_gz = resp.read()
            self.assertLess(len(raw_gz), 1200 * 1024)
            lex = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
            self.assertIn("w", lex["singles"])
            self.assertIn("lzs", lex["fixed_tap"])
            self.assertEqual(lex["fixed_tap"]["lzs"][0], "累")
            self.assertEqual(lex["fixed_tap"]["ciy"][0], "词")
            self.assertEqual(lex["fixed_tap"]["uh"][:2], ["上", "伤害"])
            self.assertEqual(lex["fixed_tap"]["ys"][:2], ["用", "意思"])
            self.assertIn("lz", lex["tap_chars"])
            self.assertIn("ci", lex["tap_chars"])

        # 4) POST /api/recordings 落盘 JSONL 验证
        payload = json.dumps(
            {
                "mode": "eval",
                "target_word": "因为",
                "target_code": "ynwk",
                "points": [{"x": 5.5, "y": 0.5, "t": 0}, {"x": 8.0, "y": 1.8, "t": 180}],
            }
        ).encode("utf-8")
        req_post = urllib.request.Request(
            f"{base}/api/recordings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_post) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["ok"])
            self.assertEqual(res["recordings_count"], 1)

        lines = srv.RECORDINGS_FILE.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        saved = json.loads(lines[0])
        self.assertEqual(saved["target_word"], "因为")
        self.assertEqual(saved["target_code"], "ynwk")
        self.assertEqual(len(saved["points"]), 2)

    def test_eval_wordlist_100_percent_covered_by_lexicon(self) -> None:
        import re

        lex = json.loads((ROOT / "data" / "moran_swipe_lexicon.json").read_text(encoding="utf-8"))
        idx = {e[0]: [w[0] for w in e[1]] for e in lex["entries"]}
        app_js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        pairs = re.findall(r'word:\s*"([^"]+)",\s*code:\s*"([a-z]+)"', app_js)
        self.assertEqual(len(pairs), 60)
        missing = [(w, c) for w, c in pairs if w not in idx.get(c, [])]
        self.assertEqual(missing, [], f"验收词表存在未覆盖词条: {missing}")


if __name__ == "__main__":
    unittest.main()
