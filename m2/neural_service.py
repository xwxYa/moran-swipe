#!/usr/bin/env python3
"""moran-swipe 本地端侧 ONNX 神经滑行解码服务（与魔然词典 100% 热解耦）。

特性：
1. 自动发现 models/ 下所有可用 ONNX 端侧模型（支持 v3-Pro / v3-Tiny / v3-Large / v2-Personal / v1），
   新模型落盘后无需重启服务即可动态热扫描加载。
2. 根据 ONNX 输入张量最后一维自动匹配 48 维 (v3) / 42 维 (v2) / 40 维 (v1) 特征提取器。
3. 与 M1 `data/moran_swipe_lexicon.json` 共享同一词典文件，词典重编后自动热重建 Trie 前缀树。
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

M2_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = M2_DIR.parent
if str(M2_DIR) not in sys.path:
    sys.path.insert(0, str(M2_DIR))

from moran_net import LETTER_TO_IDX, SEQ_LEN, build_web_layout_centers, extract_swipe_features
from moran_v3 import DEFAULT_THUMB_FIELD_WX, DEFAULT_THUMB_FIELD_WY, extract_swipe_features_v3
from trie_ctc import MoranTrieCtcDecoder

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]


# 候选模型注册表（按推荐优先级排序，INT8 优先兼顾端侧真实速度）
MODEL_REGISTRY: List[Tuple[str, str, str, float, float]] = [
    ("v3-tiny-deploy", "M3部署 Tiny (0.7MB)", "models/v3/moran_v3_tiny_deploy_int8.onnx", 0.85, 0.05),
    ("v3-pro-deploy", "M3部署 Pro (2.9MB)", "models/v3/moran_v3_pro_deploy_int8.onnx", 0.85, 0.05),
    ("v3-pro", "神经 v3-Pro (2.9MB)", "models/v3/moran_v3_pro_int8.onnx", 0.85, 0.05),
    ("v3-tiny", "极速 v3-Tiny (0.7MB)", "models/v3/moran_v3_tiny_int8.onnx", 0.85, 0.05),
    ("v3-large", "大老师 v3-Large (7.7MB)", "models/v3/moran_v3_large_int8.onnx", 0.85, 0.05),
    ("v3-pro-fp32", "神经 v3-Pro FP32", "models/v3/moran_v3_pro_fp32.onnx", 0.85, 0.05),
    ("v2-personal", "神经 v2-Pers (2.9MB)", "models/v2/moran_v2_personal_int8.onnx", 0.95, 0.0),
    ("v1", "神经 v1 (2.9MB)", "models/v1/moran_swipe_int8.onnx", 1.05, 0.0),
]


class NeuralSwipeService:
    """线程安全的端侧 ONNX + 魔然 Trie CTC 解码管理器。"""

    def __init__(self, root_dir: pathlib.Path = ROOT_DIR, lexicon_path: Optional[pathlib.Path] = None) -> None:
        self.root_dir = root_dir
        self.lexicon_path = lexicon_path or (root_dir / "data" / "moran_swipe_lexicon.json")
        self._lock = threading.Lock()
        self._lex_mtime: float = -1.0
        self._decoder: Optional[MoranTrieCtcDecoder] = None
        # engine_id -> (mtime, ort.InferenceSession, in_dim, fw, fb, mb, label)
        self._sessions: Dict[str, Tuple[float, object, int, float, float, float, str]] = {}

    @property
    def ort_available(self) -> bool:
        return ort is not None

    def _ensure_decoder(self) -> MoranTrieCtcDecoder:
        mt = self.lexicon_path.stat().st_mtime
        if self._decoder is None or mt != self._lex_mtime:
            lex = json.loads(self.lexicon_path.read_text(encoding="utf-8"))
            self._decoder = MoranTrieCtcDecoder(lex)
            self._lex_mtime = mt
        return self._decoder

    def list_engines(self) -> List[dict]:
        """动态扫描本机 models/ 下已落盘的 ONNX 端侧模型列表。"""
        if not self.ort_available:
            return []
        found: List[dict] = []
        for eid, label, rel_path, _fw, _fb in MODEL_REGISTRY:
            p = self.root_dir / rel_path
            if p.is_file() and p.stat().st_size > 100_000:
                found.append(
                    {
                        "id": eid,
                        "label": label,
                        "path": rel_path,
                        "mb": round(p.stat().st_size / (1024 * 1024), 2),
                    }
                )
        return found

    def _get_session(self, engine_id: str) -> Tuple[object, int, float, float, float, str]:
        if not self.ort_available:
            raise RuntimeError("本机未安装 onnxruntime，无法运行神经解码")

        spec = next((item for item in MODEL_REGISTRY if item[0] == engine_id), None)
        if spec is None:
            raise KeyError(f"未知神经引擎: {engine_id}")
        eid, label, rel_path, fw, fb = spec
        p = self.root_dir / rel_path
        if not p.is_file():
            raise FileNotFoundError(f"模型文件尚未落盘: {rel_path}")
        mt = p.stat().st_mtime

        cached = self._sessions.get(eid)
        if cached is not None and cached[0] == mt:
            return cached[1], cached[2], cached[3], cached[4], cached[5], cached[6]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
        in_shape = sess.get_inputs()[0].shape
        in_dim = int(in_shape[-1]) if isinstance(in_shape[-1], int) else 48
        mb = round(p.stat().st_size / (1024 * 1024), 2)
        self._sessions[eid] = (mt, sess, in_dim, fw, fb, mb, label)
        return sess, in_dim, fw, fb, mb, label

    def decode(
        self,
        engine_id: str,
        points: List[dict],
        layout: Optional[dict] = None,
        *,
        top_k: int = 8,
        beam_width: int = 80,
    ) -> dict:
        """执行完整端侧神经滑行解码：特征提取 → ONNX 推理 → 魔然 Trie 前缀掩码 CTC 束搜索。"""
        if len(points) < 2:
            return {"ok": True, "engine": engine_id, "candidates": [], "infer_ms": 0.0, "decode_ms": 0.0, "total_ms": 0.0}

        t_start = time.perf_counter()
        with self._lock:
            decoder = self._ensure_decoder()
            sess, in_dim, fw, fb, mb, label = self._get_session(engine_id)

        centers, kb_w, kb_h = build_web_layout_centers(layout or {})
        xs = np.array([float(p["x"]) / kb_w for p in points], dtype=np.float64)
        ys = np.array([float(p["y"]) / kb_h for p in points], dtype=np.float64)
        ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(points)], dtype=np.float64)

        if in_dim == 48:
            feat = extract_swipe_features_v3(xs, ys, ts, centers, T=SEQ_LEN)
        elif in_dim == 42:
            feat = extract_swipe_features(xs, ys, ts, centers, T=SEQ_LEN)
        elif in_dim == 40:
            feat = extract_swipe_features(xs, ys, ts, centers, T=SEQ_LEN)[:, :40]
        else:
            raise ValueError(f"不支持的模型特征维度: {in_dim}")

        t_inf0 = time.perf_counter()
        log_emits = sess.run(None, {"features": feat[None, :, :]})[0][0]
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        t_dec0 = time.perf_counter()
        cands = decoder.decode(
            log_emits,
            beam_width=beam_width,
            top_k=max(top_k, 16),
            freq_weight=fw,
            fixed_bonus=fb,
        )
        # 2D 拇指空间畸变场起终点软几何重排（实测 <0.05ms 白嫖 +1.7%~+2.9% 码 T1）
        ep_w = 0.35 if in_dim == 48 else 0.65
        if ep_w > 0.0 and cands:
            sx, sy = float(xs[0]), float(ys[0])
            ex, ey = float(xs[-1]), float(ys[-1])
            wx0, wx1, wx2 = DEFAULT_THUMB_FIELD_WX
            wy0, wy1, wy2 = DEFAULT_THUMB_FIELD_WY
            for c in cands:
                code = c["code"]
                c0 = centers[LETTER_TO_IDX[code[0]]]
                c1 = centers[LETTER_TO_IDX[code[-1]]]
                p0x = float(c0[0]) + (wx0 + wx1 * float(c0[0]) + wx2 * float(c0[1]))
                p0y = float(c0[1]) + (wy0 + wy1 * float(c0[0]) + wy2 * float(c0[1]))
                p1x = float(c1[0]) + (wx0 + wx1 * float(c1[0]) + wx2 * float(c1[1]))
                p1y = float(c1[1]) + (wy0 + wy1 * float(c1[0]) + wy2 * float(c1[1]))
                d0 = math.hypot((sx - p0x) / 0.09, (sy - p0y) / 0.17)
                d1 = math.hypot((ex - p1x) / 0.09, (ey - p1y) / 0.17)
                c["score"] = float(c["score"] - ep_w * (d0 + d1))
            cands.sort(key=lambda x: x["score"], reverse=True)
        cands = cands[:top_k]
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        for c in cands:
            c["source"] = f"neural:{engine_id}"
            c["dLoc"] = 0.0
            c["dShape"] = 0.0

        return {
            "ok": True,
            "engine": engine_id,
            "label": label,
            "in_dim": in_dim,
            "model_mb": mb,
            "candidates": cands,
            "infer_ms": round(infer_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "total_ms": round(total_ms, 2),
        }
