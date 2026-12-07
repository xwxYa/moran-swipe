#!/usr/bin/env python3
"""M3 全量二进制 Trie 真手准确率体检 & Android Kotlin 比特级黄金测试向量导出器。"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import List, Tuple

import numpy as np
import onnxruntime as ort

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "m2"))
sys.path.insert(0, str(ROOT_DIR / "m3"))

from compare_models import load_splits
from moran_net import SEQ_LEN, build_web_layout_centers
from moran_v3 import extract_swipe_features_v3
from build_trie_v3 import BinaryMoranTrieDecoder


def eval_model_on_trie(
    model_path: pathlib.Path,
    decoder: BinaryMoranTrieDecoder,
    records: List[dict],
    *,
    code_key: str = "target_code",
    word_key: str = "target_word",
    short4_penalty: float = 0.55,
) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    t1 = 0
    t3 = 0
    t5 = 0
    infer_ms_list = []
    dec_ms_list = []
    misses = []
    valid_n = 0

    for r in records:
        pts = r.get("points") or []
        code = (r.get(code_key) or "").strip().lower()
        if len(pts) < 2 or not code or not code.isalpha():
            continue
        valid_n += 1
        centers, kb_w, kb_h = build_web_layout_centers(r.get("layout") or {})
        xs = np.array([float(p["x"]) / kb_w for p in pts], dtype=np.float64)
        ys = np.array([float(p["y"]) / kb_h for p in pts], dtype=np.float64)
        ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(pts)], dtype=np.float64)
        feat = extract_swipe_features_v3(xs, ys, ts, centers, T=SEQ_LEN)

        t0 = time.perf_counter()
        log_emits = sess.run(None, {"features": feat[None, :, :]})[0][0]
        infer_ms_list.append((time.perf_counter() - t0) * 1000.0)

        t1_s = time.perf_counter()
        cands = decoder.decode(
            log_emits,
            start_xy=(float(xs[0]), float(ys[0])),
            end_xy=(float(xs[-1]), float(ys[-1])),
            key_centers=centers,
            short4_penalty=short4_penalty,
            top_k=6,
        )
        dec_ms_list.append((time.perf_counter() - t1_s) * 1000.0)

        codes = [c["code"] for c in cands]
        if codes and codes[0] == code:
            t1 += 1
        if code in codes[:3]:
            t3 += 1
        if code in codes[:5]:
            t5 += 1
        else:
            misses.append({"target": code, "word": r.get(word_key), "got": codes[:3]})

    return {
        "n": valid_n,
        "code_t1": round(t1 / max(1, valid_n) * 100.0, 1),
        "code_t3": round(t3 / max(1, valid_n) * 100.0, 1),
        "code_t5": round(t5 / max(1, valid_n) * 100.0, 1),
        "infer_p50_ms": round(float(np.median(infer_ms_list)), 2) if infer_ms_list else 0.0,
        "decode_p50_ms": round(float(np.median(dec_ms_list)), 2) if dec_ms_list else 0.0,
        "misses_sample": misses[:6],
    }


def export_golden_vectors(
    model_path: pathlib.Path,
    decoder: BinaryMoranTrieDecoder,
    records: List[dict],
    out_path: pathlib.Path,
    *,
    short4_penalty: float = 0.55,
) -> int:
    """挑选 10 条代表性真手轨迹导出逐帧特征与解码金标，用于 Android Kotlin 端比特级单元测试。"""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    wanted_codes = ["aj", "yxx", "uizl", "ynwk", "wkll", "qoui", "je", "du", "uijm", "bkke"]
    by_code = {(r.get("target_code") or "").lower(): r for r in records}
    selected = []
    for wc in wanted_codes:
        if wc in by_code:
            selected.append(by_code[wc])
    for r in records:
        if len(selected) >= 10:
            break
        if r not in selected:
            selected.append(r)

    vectors = []
    for r in selected[:10]:
        pts = r["points"]
        centers, kb_w, kb_h = build_web_layout_centers(r.get("layout") or {})
        xs = np.array([float(p["x"]) / kb_w for p in pts], dtype=np.float64)
        ys = np.array([float(p["y"]) / kb_h for p in pts], dtype=np.float64)
        ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(pts)], dtype=np.float64)
        feat = extract_swipe_features_v3(xs, ys, ts, centers, T=SEQ_LEN)
        log_emits = sess.run(None, {"features": feat[None, :, :]})[0][0]
        cands = decoder.decode(
            log_emits,
            start_xy=(float(xs[0]), float(ys[0])),
            end_xy=(float(xs[-1]), float(ys[-1])),
            key_centers=centers,
            short4_penalty=short4_penalty,
            top_k=5,
        )
        sample_frames = [0, 1, 15, 31, 47, 63]
        vectors.append(
            {
                "target_code": r.get("target_code"),
                "target_word": r.get("target_word"),
                "xs": [round(float(v), 6) for v in xs],
                "ys": [round(float(v), 6) for v in ys],
                "ts_ms": [round(float(v), 3) for v in ts],
                "key_centers": [[round(float(c[0]), 6), round(float(c[1]), 6)] for c in centers],
                "feat_sample_frames": {str(fi): [round(float(v), 5) for v in feat[fi]] for fi in sample_frames},
                "feat_checksum": round(float(np.sum(feat, dtype=np.float64)), 4),
                "feat_abs_sum": round(float(np.sum(np.abs(feat), dtype=np.float64)), 4),
                "expected_top5": [
                    {"code": c["code"], "preview": c["preview"], "score": round(c["score"], 4)}
                    for c in cands
                ],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"short4_penalty": short4_penalty, "vectors": vectors}, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(vectors)


def main() -> None:
    trie_path = ROOT_DIR / "m3" / "assets" / "moran_trie.bin"
    tiny_base = ROOT_DIR / "models" / "v3" / "moran_v3_tiny_int8.onnx"
    tiny_deploy = ROOT_DIR / "models" / "v3" / "moran_v3_tiny_deploy_int8.onnx"

    t0 = time.perf_counter()
    dec = BinaryMoranTrieDecoder(trie_path)
    load_ms = (time.perf_counter() - t0) * 1000.0

    eval60, free_all = load_splits()
    report = {
        "trie_nodes": dec.num_nodes,
        "trie_codes": dec.num_codes,
        "py_load_ms": round(load_ms, 1),
        "strict_eval60_tiny_base": {},
        "deploy_eval60_tiny_deploy": {},
        "deploy_free_tiny_deploy": {},
    }

    for pen in (0.35, 0.55, 0.75):
        report["strict_eval60_tiny_base"][f"s4={pen}"] = eval_model_on_trie(tiny_base, dec, eval60, short4_penalty=pen)

    report["deploy_eval60_tiny_deploy"] = eval_model_on_trie(tiny_deploy, dec, eval60, short4_penalty=0.55)
    report["deploy_free_tiny_deploy"] = eval_model_on_trie(
        tiny_deploy, dec, free_all, code_key="selected_code", word_key="selected_word", short4_penalty=0.55
    )
    n_vec = export_golden_vectors(tiny_deploy, dec, eval60, ROOT_DIR / "m3" / "golden_vectors.json", short4_penalty=0.55)
    report["golden_vectors_exported"] = n_vec
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
