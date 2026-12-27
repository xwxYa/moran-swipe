#!/usr/bin/env python3
"""M4-B 五道门神数据清洗管线（离线清洗主力机采样 + 合并旧真手 + 防泄露 20% 盲测切分）。

核心门神：
1. 结构与时长门神：剔除 pts < 3、总时长 < 40ms（误触抖动）或 > 2500ms（停留发呆）、非法码长/非纯字母及词典外码。
2. accepted 交叉验真门神：用分宽度 2D 拇指畸变场检查起终点残差，并用冻结的 7.69M 大老师
   (`moran_v3_large_int8.onnx`) 计算 CTC 强制对齐每字对数似然，过滤切窗放弃未退格的假正样本。
3. rejected_retyped / 短时重划链条防张冠李戴门神：
   - 支持在线 `rejected_retyped` 与离线时间戳链条抢救（退格后 <=8s 连续手敲单点、或 <=5s 连续重划链条直至成功终点）；
   - 三重验真锁（魔然合法码 + 几何起终残差与路径长度比 + 大老师 CTC 对齐得分），杜绝退格后临时改词错标。
4. accepted_with_aux 黄金正样本提取门神：锁死纯滑行码 `label_code` 为滑行高置信正样本，
   同时提取 `aux_suffix` 与对应补点坐标至独立评估集供 M4-A 辅码零误杀校验。
5. tap 分桶去极值门神：按 `(mode, wp)` 与 26 键分桶剔除 3σ 极值点，输出脱敏单点回放池与各宽桶几何统计。

严格脱敏契约：控制台与报告 JSON 仅输出统计计数、分桶均值方差、畸变场参数与基线评测分数，
绝不打印或落盘任何用户聊天明文或具体编码明细。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
M2_DIR = ROOT_DIR / "m2"
M3_DIR = ROOT_DIR / "m3"
for _d in (str(M2_DIR), str(M3_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from build_trie_v3 import (
    BinaryMoranTrieDecoder,
    DEFAULT_DEPLOY_THUMB_WX,
    DEFAULT_DEPLOY_THUMB_WY,
)
from moran_net import BLANK_IDX, LETTER_TO_IDX, build_web_layout_centers
from moran_v3 import extract_swipe_features_v3

NEG_INF = -1e30


def ctc_forced_log_prob(log_emissions: np.ndarray, target_indices: Sequence[int], blank_idx: int = BLANK_IDX) -> float:
    """精确计算单条序列在 CTC 发射对数概率矩阵下的总前向对数似然 log P(target | x)。"""
    T, _ = log_emissions.shape
    L = len(target_indices)
    if L == 0 or T == 0:
        return NEG_INF

    # 扩展序列: [b, y0, b, y1, b, ..., y_{L-1}, b]，长度 S = 2L + 1
    S = 2 * L + 1
    ext = np.full(S, blank_idx, dtype=np.int32)
    ext[1::2] = np.asarray(target_indices, dtype=np.int32)

    alpha = np.full(S, NEG_INF, dtype=np.float64)
    alpha[0] = float(log_emissions[0, blank_idx])
    if S > 1:
        alpha[1] = float(log_emissions[0, ext[1]])

    same_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if ext[s] != blank_idx and ext[s] != ext[s - 2]:
            same_skip[s] = True

    for t in range(1, T):
        emit = log_emissions[t, ext].astype(np.float64)
        prev = alpha
        new_alpha = prev.copy()

        # s - 1 转移
        p1 = prev[:-1]
        a1 = new_alpha[1:]
        m1 = np.maximum(a1, p1)
        new_alpha[1:] = np.where(m1 > NEG_INF * 0.5, m1 + np.log(np.exp(a1 - m1) + np.exp(p1 - m1)), NEG_INF)

        # s - 2 跳越转移（仅当 ext[s] != blank 且 ext[s] != ext[s - 2]）
        p2 = prev[:-2]
        a2 = new_alpha[2:]
        m2 = np.maximum(a2, p2)
        merged2 = np.where(m2 > NEG_INF * 0.5, m2 + np.log(np.exp(a2 - m2) + np.exp(p2 - m2)), NEG_INF)
        new_alpha[2:] = np.where(same_skip[2:], merged2, a2)

        alpha = new_alpha + emit

    a_end = alpha[S - 1]
    b_end = alpha[S - 2] if S >= 2 else NEG_INF
    m = max(a_end, b_end)
    if m <= NEG_INF * 0.5:
        return NEG_INF
    return float(m + math.log(math.exp(a_end - m) + math.exp(b_end - m)))


def fit_thumb_field_from_samples(
    samples: Sequence[dict],
    fallback_wx: Tuple[float, float, float] = DEFAULT_DEPLOY_THUMB_WX,
    fallback_wy: Tuple[float, float, float] = DEFAULT_DEPLOY_THUMB_WY,
    min_endpoints: int = 40,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], int]:
    """用样本起终点最小二乘拟合 6 参数 2D 拇指畸变场，返回 (wx, wy, endpoint_count)。"""
    xs_k: List[float] = []
    ys_k: List[float] = []
    dxs: List[float] = []
    dys: List[float] = []

    for s in samples:
        code = s["code"]
        pts = s["points"]
        kc = s["key_centers"]
        if len(code) < 2 or len(pts) < 2 or len(kc) != 26:
            continue
        for p, ch in ((pts[0], code[0]), (pts[-1], code[-1])):
            idx = LETTER_TO_IDX.get(ch)
            if idx is None:
                continue
            kx, ky = float(kc[idx][0]), float(kc[idx][1])
            dx = float(p[0]) - kx
            dy = float(p[1]) - ky
            if abs(dx) < 0.25 and abs(dy) < 0.35:
                xs_k.append(kx)
                ys_k.append(ky)
                dxs.append(dx)
                dys.append(dy)

    if len(xs_k) < min_endpoints:
        return fallback_wx, fallback_wy, len(xs_k)

    A = np.column_stack([np.ones(len(xs_k)), np.asarray(xs_k), np.asarray(ys_k)])
    wx, _, _, _ = np.linalg.lstsq(A, np.asarray(dxs), rcond=None)
    wy, _, _, _ = np.linalg.lstsq(A, np.asarray(dys), rcond=None)
    return (float(wx[0]), float(wx[1]), float(wx[2])), (float(wy[0]), float(wy[1]), float(wy[2])), len(xs_k)


def endpoint_errors(
    code: str,
    pts: Sequence[Sequence[float]],
    kc: Sequence[Sequence[float]],
    wx: Tuple[float, float, float],
    wy: Tuple[float, float, float],
) -> Tuple[float, float]:
    """计算经 2D 畸变场补偿后的起点与终点几何残差（与 finetune_deploy_v3.py 同口径）。"""
    c0 = kc[LETTER_TO_IDX[code[0]]]
    c1 = kc[LETTER_TO_IDX[code[-1]]]
    p0x = float(c0[0]) + (wx[0] + wx[1] * float(c0[0]) + wx[2] * float(c0[1]))
    p0y = float(c0[1]) + (wy[0] + wy[1] * float(c0[0]) + wy[2] * float(c0[1]))
    p1x = float(c1[0]) + (wx[0] + wx[1] * float(c1[0]) + wx[2] * float(c1[1]))
    p1y = float(c1[1]) + (wy[0] + wy[1] * float(c1[0]) + wy[2] * float(c1[1]))
    d0 = math.hypot(float(pts[0][0]) - p0x, (float(pts[0][1]) - p0y) * 0.45)
    d1 = math.hypot(float(pts[-1][0]) - p1x, (float(pts[-1][1]) - p1y) * 0.45)
    return d0, d1


def path_length_ratio(code: str, pts: Sequence[Sequence[float]], kc: Sequence[Sequence[float]]) -> float:
    """计算实际轨迹弧长与目标码理想键心折线弧长之比，防止短码/长码张冠李戴。"""
    if len(pts) < 2 or len(code) < 2:
        return 1.0
    actual = 0.0
    for i in range(1, len(pts)):
        actual += math.hypot(float(pts[i][0]) - float(pts[i - 1][0]), (float(pts[i][1]) - float(pts[i - 1][1])) * 0.42)
    ideal = 0.0
    for i in range(1, len(code)):
        a = kc[LETTER_TO_IDX[code[i - 1]]]
        b = kc[LETTER_TO_IDX[code[i]]]
        ideal += math.hypot(float(b[0]) - float(a[0]), (float(b[1]) - float(a[1])) * 0.42)
    if ideal < 0.04:
        return 1.0
    return actual / ideal


def is_valid_code(code: Optional[str], trie: BinaryMoranTrieDecoder) -> bool:
    if not isinstance(code, str):
        return False
    if not (2 <= len(code) <= 12) or not (code.isascii() and code.isalpha() and code.islower()):
        return False
    if trie.lookup_code(code) is not None:
        return True
    # 放行合法自然码开放双拼音节组合（4~8 键偶数长），由后续几何残差与 7.69M 大老师对齐双重验真
    if getattr(trie, "num_syllables", 0) > 0 and 4 <= len(code) <= 8 and (len(code) & 1) == 0:
        for i in range(0, len(code), 2):
            c1 = LETTER_TO_IDX[code[i]]
            c2 = LETTER_TO_IDX[code[i + 1]]
            if c2 not in trie.syl_next[c1]:
                return False
        return True
    return False


def batch_run_onnx(
    session: ort.InferenceSession,
    features_list: Sequence[np.ndarray],
    batch_size: int = 128,
) -> np.ndarray:
    """批量运行 ONNX 模型，返回 [N, 64, 27] 对数发射概率数组。"""
    if not features_list:
        return np.zeros((0, 64, 27), dtype=np.float32)
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    chunks: List[np.ndarray] = []
    for i in range(0, len(features_list), batch_size):
        batch = np.stack(features_list[i : i + batch_size], axis=0).astype(np.float32)
        out = session.run([out_name], {in_name: batch})[0]
        chunks.append(out)
    return np.concatenate(chunks, axis=0)


def extract_features_for_record(pts: Sequence[Sequence[float]], kc: Sequence[Sequence[float]]) -> np.ndarray:
    xs = np.array([float(p[0]) for p in pts], dtype=np.float64)
    ys = np.array([float(p[1]) for p in pts], dtype=np.float64)
    ts = np.array([float(p[2]) for p in pts], dtype=np.float64)
    centers = np.asarray(kc, dtype=np.float64)
    return extract_swipe_features_v3(xs, ys, ts, centers)


def load_legacy_personal(
    sessions_path: pathlib.Path,
    trie: BinaryMoranTrieDecoder,
    max_ep_err: float = 0.16,
) -> Tuple[List[dict], dict]:
    """按与 finetune_deploy_v3.py 完全一致的口径加载并清洗历史网页真手轨迹。"""
    if not sessions_path.is_file():
        return [], {"exists": False, "kept": 0}
    raw_rows = [json.loads(l) for l in sessions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    wx0, wx1, wx2 = DEFAULT_DEPLOY_THUMB_WX
    wy0, wy1, wy2 = DEFAULT_DEPLOY_THUMB_WY

    kept: List[dict] = []
    stats = collections.Counter()
    stats["total_raw"] = len(raw_rows)

    for idx, r in enumerate(raw_rows):
        if r.get("rejected_by_backspace"):
            stats["skipped_backspace"] += 1
            continue
        mode = r.get("mode")
        if mode == "free":
            if not r.get("selected_word"):
                stats["skipped_unselected"] += 1
                continue
            code = (r.get("selected_code") or "").strip().lower()
        elif mode == "eval":
            code = (r.get("target_code") or "").strip().lower()
        else:
            stats["skipped_other_mode"] += 1
            continue
        if not (2 <= len(code) <= 12) or not (code.isascii() and code.isalpha()):
            stats["skipped_bad_code"] += 1
            continue
        pts = r.get("points") or []
        if len(pts) < 3:
            stats["skipped_short"] += 1
            continue

        centers, kb_w, kb_h = build_web_layout_centers(r.get("layout") or {})
        norm_pts = [
            [
                round(float(p["x"]) / kb_w, 4),
                round(float(p["y"]) / kb_h, 4),
                round(float(p.get("t", i * 16.0)) - float(pts[0].get("t", 0.0)), 1),
            ]
            for i, p in enumerate(pts)
        ]
        kc_list = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in centers]
        d0, d1 = endpoint_errors(code, norm_pts, kc_list, (wx0, wx1, wx2), (wy0, wy1, wy2))
        if d0 > max_ep_err or d1 > max_ep_err:
            stats["dropped_ep_outlier"] += 1
            continue
        if not is_valid_code(code, trie):
            stats["dropped_oov"] += 1
            continue

        kept.append(
            {
                "source": f"legacy_web_{mode}",
                "group_id": f"legacy_{idx}",
                "code": code,
                "outcome": f"legacy_{mode}",
                "sample_weight": 1.0,
                "layout": {"mode": "Right", "wp": 83, "hp": 30, "hb": 100, "bp": 0, "legacy": True},
                "key_centers": kc_list,
                "points": norm_pts,
                "ep_err": [round(d0, 4), round(d1, 4)],
            }
        )
    stats["kept"] = len(kept)
    return kept, dict(stats)


def clean_taps_gate5(raw_rows: Sequence[dict]) -> Tuple[List[dict], dict]:
    """门神 5：按 (mode, wp) 与按键分桶剔除 3σ 极值点，输出清洗后单点池与分桶几何统计。"""
    valid_raw: List[dict] = []
    dropped_invalid = 0
    for r in raw_rows:
        if r.get("type") != "tap":
            continue
        ch = r.get("ch")
        if not isinstance(ch, str) or len(ch) != 1 or ch not in LETTER_TO_IDX:
            dropped_invalid += 1
            continue
        dx, dy = r.get("dx"), r.get("dy")
        x, y = r.get("x"), r.get("y")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, dx, dy)):
            dropped_invalid += 1
            continue
        if abs(dx) > 0.25 or abs(dy) > 0.35:
            dropped_invalid += 1
            continue
        valid_raw.append(r)

    # 按 (mode, wp, ch) 分桶计算 3σ 边界（样本不足 8 时退回 (mode, wp) 全局边界）
    bucket_all: Dict[Tuple[str, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    bucket_key: Dict[Tuple[str, int, str], List[Tuple[float, float]]] = collections.defaultdict(list)
    for r in valid_raw:
        lay = r.get("layout") or {}
        b = (str(lay.get("mode", "Unknown")), int(lay.get("wp", 0)))
        bucket_all[b].append((float(r["dx"]), float(r["dy"])))
        bucket_key[(b[0], b[1], r["ch"])].append((float(r["dx"]), float(r["dy"])))

    def mean_std(pairs: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
        xs = np.array([p[0] for p in pairs], dtype=np.float64)
        ys = np.array([p[1] for p in pairs], dtype=np.float64)
        return float(xs.mean()), max(float(xs.std()), 0.008), float(ys.mean()), max(float(ys.std()), 0.015)

    all_stats = {b: mean_std(v) for b, v in bucket_all.items()}
    key_stats = {bk: mean_std(v) for bk, v in bucket_key.items() if len(v) >= 8}

    clean_taps: List[dict] = []
    dropped_3sigma = 0
    for r in valid_raw:
        lay = r.get("layout") or {}
        b = (str(lay.get("mode", "Unknown")), int(lay.get("wp", 0)))
        mx, sx, my, sy = key_stats.get((b[0], b[1], r["ch"]), all_stats[b])
        if abs(float(r["dx"]) - mx) > 3.0 * sx or abs(float(r["dy"]) - my) > 3.0 * sy:
            dropped_3sigma += 1
            continue
        clean_taps.append(
            {
                "ts": int(r["ts"]),
                "ch": r["ch"],
                "x": float(r["x"]),
                "y": float(r["y"]),
                "dx": float(r["dx"]),
                "dy": float(r["dy"]),
                "layout": lay,
            }
        )

    # 汇总脱敏分桶统计
    summary_buckets: Dict[str, dict] = {}
    grouped = collections.defaultdict(list)
    for t in clean_taps:
        lay = t["layout"]
        bname = f"{lay.get('mode', 'Unknown')}_wp{lay.get('wp', 0)}"
        grouped[bname].append(t)
    for bname, items in sorted(grouped.items()):
        dxs = np.array([t["dx"] for t in items], dtype=np.float64)
        dys = np.array([t["dy"] for t in items], dtype=np.float64)
        per_key = collections.defaultdict(list)
        for t in items:
            per_key[t["ch"]].append((t["dx"], t["dy"]))
        summary_buckets[bname] = {
            "count": len(items),
            "unique_keys": len(per_key),
            "dx_mean": round(float(dxs.mean()), 4),
            "dx_std": round(float(dxs.std()), 4),
            "dy_mean": round(float(dys.mean()), 4),
            "dy_std": round(float(dys.std()), 4),
            "p90_abs_dx": round(float(np.percentile(np.abs(dxs), 90)), 4),
            "p90_abs_dy": round(float(np.percentile(np.abs(dys), 90)), 4),
        }

    audit = {
        "raw_taps": len(valid_raw) + dropped_invalid,
        "dropped_invalid": dropped_invalid,
        "dropped_3sigma": dropped_3sigma,
        "clean_taps_kept": len(clean_taps),
        "buckets": summary_buckets,
    }
    return clean_taps, audit


def evaluate_baseline(
    samples: Sequence[dict],
    onnx_path: pathlib.Path,
    trie: BinaryMoranTrieDecoder,
    override_thumb_field: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
) -> dict:
    """在脱敏盲测集/子集上同口径评测 ONNX + Trie 解码的 Top-1 / Top-3 / Top-5 准确率。"""
    if not samples:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0}
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feats = [extract_features_for_record(s["points"], s["key_centers"]) for s in samples]
    emits = batch_run_onnx(sess, feats)

    old_wx, old_wy = trie.thumb_wx, trie.thumb_wy
    if override_thumb_field is not None:
        trie.thumb_wx, trie.thumb_wy = override_thumb_field

    t1 = t3 = t5 = 0
    by_wp = collections.defaultdict(lambda: [0, 0, 0, 0])  # [n, t1, t3, t5]
    by_outcome = collections.defaultdict(lambda: [0, 0, 0, 0])
    try:
        for s, em in zip(samples, emits):
            pts = s["points"]
            kc = np.asarray(s["key_centers"], dtype=np.float64)
            cands = trie.decode(
                em,
                start_xy=(float(pts[0][0]), float(pts[0][1])),
                end_xy=(float(pts[-1][0]), float(pts[-1][1])),
                key_centers=kc,
                beam_width=80,
                top_k=5,
            )
            codes = [c["code"] for c in cands]
            gt = s["code"]
            hit1 = int(len(codes) > 0 and codes[0] == gt)
            hit3 = int(gt in codes[:3])
            hit5 = int(gt in codes[:5])
            t1 += hit1
            t3 += hit3
            t5 += hit5

            wp = str((s.get("layout") or {}).get("wp", "unknown"))
            st_wp = by_wp[wp]
            st_wp[0] += 1
            st_wp[1] += hit1
            st_wp[2] += hit3
            st_wp[3] += hit5

            oc = str(s.get("outcome", "unknown"))
            st_oc = by_outcome[oc]
            st_oc[0] += 1
            st_oc[1] += hit1
            st_oc[2] += hit3
            st_oc[3] += hit5
    finally:
        trie.thumb_wx, trie.thumb_wy = old_wx, old_wy

    n = len(samples)

    def fmt(d: dict) -> dict:
        return {
            k: {
                "n": v[0],
                "top1": round(v[1] / v[0], 4),
                "top3": round(v[2] / v[0], 4),
                "top5": round(v[3] / v[0], 4),
            }
            for k, v in sorted(d.items())
            if v[0] > 0
        }

    return {
        "n": n,
        "top1": round(t1 / n, 4),
        "top3": round(t3 / n, 4),
        "top5": round(t5 / n, 4),
        "by_wp": fmt(by_wp),
        "by_outcome": fmt(by_outcome),
    }


def run_cleaning_pipeline(
    telemetry_dir: pathlib.Path,
    legacy_sessions: pathlib.Path,
    trie_path: pathlib.Path,
    teacher_onnx: pathlib.Path,
    deploy_tiny_onnx: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    min_dur_ms: float = 40.0,
    max_dur_ms: float = 2500.0,
    max_ep_err_accept: float = 0.16,
    max_ep_err_hard: float = 0.19,
    min_teacher_lp_accept: float = -3.8,
    min_teacher_lp_recover: float = -4.5,
    blind_ratio: float = 0.20,
    seed: int = 20261209,
    pin_blind_from: Optional[pathlib.Path] = None,
    skip_baselines: bool = False,
) -> dict:
    t0 = time.perf_counter()
    trie = BinaryMoranTrieDecoder(trie_path)
    teacher_sess = ort.InferenceSession(str(teacher_onnx), providers=["CPUExecutionProvider"])

    files = sorted(telemetry_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"未找到采样 JSONL 文件: {telemetry_dir}")

    raw_rows: List[dict] = []
    bad_json = 0
    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw_rows.append(json.loads(line))
                except Exception:
                    bad_json += 1

    # 按时间戳稳定排序（保留文件内原始顺序作次关键字）
    indexed_rows = list(enumerate(raw_rows))
    indexed_rows.sort(key=lambda pair: (int(pair[1].get("ts", 0)), pair[0]))
    rows = [r for _, r in indexed_rows]

    gate1 = collections.Counter()
    gate2 = collections.Counter()
    gate3 = collections.Counter()
    gate4 = collections.Counter()

    # ---------- 门神 5：单点分桶去极值 ----------
    clean_taps, tap_audit = clean_taps_gate5(rows)

    # ---------- 门神 1：滑行结构与时长初筛 + 收集候选池 ----------
    # 先对所有滑行行建立索引，方便门神 3 做跨行重划链条与补打单点抢救
    swipe_indices = [i for i, r in enumerate(rows) if r.get("type") == "swipe"]
    gate1["total_swipes"] = len(swipe_indices)

    def check_trace_structure(r: dict) -> Optional[str]:
        pts = r.get("points") or []
        kc = r.get("key_centers") or []
        if len(pts) < 3:
            return "too_few_pts"
        if len(kc) != 26:
            return "bad_key_centers"
        dur = float(pts[-1][2]) - float(pts[0][2])
        if dur < min_dur_ms:
            return "dur_too_short"
        if dur > max_dur_ms:
            return "dur_too_long"
        return None

    # 先构建初选列表：positive（accepted / accepted_next_swipe / alt_selected / accepted_with_aux）与 rejected
    positive_candidates: List[dict] = []
    rejected_candidates: List[dict] = []
    aux_eval_records: List[dict] = []

    # 预先把每个 row_idx 的成功滑行目标建好，方便门神 3 沿时间链追溯
    pos_outcomes = {"accepted", "accepted_next_swipe", "alt_selected", "accepted_with_aux"}
    success_code_by_row: Dict[int, Tuple[str, str]] = {}
    for row_idx in swipe_indices:
        r = rows[row_idx]
        oc = r.get("outcome")
        if oc in pos_outcomes:
            lc = (r.get("label_code") or "").strip().lower()
            if is_valid_code(lc, trie):
                success_code_by_row[row_idx] = (lc, oc)

    # 给同一条短时重划链条分配共享 group_id，确保盲测切分零时间泄露
    chain_group_of_row: Dict[int, str] = {}
    for pos_i, row_idx in enumerate(swipe_indices):
        r = rows[row_idx]
        oc = r.get("outcome")
        err = check_trace_structure(r)
        if err is not None:
            gate1[f"drop_{err}"] += 1
            continue

        if oc in pos_outcomes:
            lc = (r.get("label_code") or "").strip().lower()
            if not is_valid_code(lc, trie):
                gate1["drop_invalid_or_oov_code"] += 1
                continue

            gid = chain_group_of_row.get(row_idx, f"dev_g_{row_idx}")
            chain_group_of_row[row_idx] = gid
            rec_item = {
                "row_idx": row_idx,
                "ts": int(r["ts"]),
                "source": "device_telemetry",
                "group_id": gid,
                "code": lc,
                "top1": (r.get("top1") or "").strip().lower(),
                "outcome": oc,
                "reason": r.get("reason", ""),
                "alt_idx": int(r.get("alt_idx", -1)),
                "aux_suffix": (r.get("aux_suffix") or "").strip().lower(),
                "layout": r.get("layout") or {},
                "key_centers": r["key_centers"],
                "points": r["points"],
                "sample_weight": 1.6 if oc == "alt_selected" else (1.3 if oc == "accepted_with_aux" else 1.0),
            }
            positive_candidates.append(rec_item)

            # 门神 4：单独收集 accepted_with_aux 的补辅单点
            if oc == "accepted_with_aux" and rec_item["aux_suffix"]:
                gate4["raw_with_aux"] += 1
                aux_taps: List[dict] = []
                t_start = int(r["ts"])
                want_aux = rec_item["aux_suffix"]
                for j in range(row_idx + 1, min(len(rows), row_idx + 12)):
                    nxt = rows[j]
                    if nxt.get("type") == "swipe":
                        break
                    if nxt.get("type") == "tap" and 0 <= int(nxt["ts"]) - t_start <= 6000:
                        aux_taps.append(
                            {
                                "ch": nxt["ch"],
                                "x": float(nxt["x"]),
                                "y": float(nxt["y"]),
                                "dx": float(nxt["dx"]),
                                "dy": float(nxt["dy"]),
                                "dt_ms": int(nxt["ts"]) - t_start,
                                "layout": nxt.get("layout") or {},
                            }
                        )
                        if len(aux_taps) >= len(want_aux):
                            break
                aux_eval_records.append(
                    {
                        "ts": t_start,
                        "swipe_code": lc,
                        "aux_suffix": want_aux,
                        "matched_tap_count": len(aux_taps),
                        "layout": rec_item["layout"],
                        "aux_taps": aux_taps,
                    }
                )
        elif oc in {"rejected_retyped", "rejected_backspace"}:
            gate3["raw_rejected"] += 1
            recovered_code: Optional[str] = None
            recover_mode: Optional[str] = None
            target_row_for_group: Optional[int] = None

            # 通道 A：原生在线 retyped_code
            online_rt = (r.get("retyped_code") or "").strip().lower()
            if online_rt and is_valid_code(online_rt, trie):
                recovered_code = online_rt
                recover_mode = "online_retype"

            # 通道 B：离线抢救紧随其后的手敲单点流（<=8s，单点间隔 <=2.5s，且在下一条滑行前）
            if recovered_code is None:
                t0_rej = int(r["ts"])
                taps_seq: List[str] = []
                last_t = t0_rej
                for j in range(row_idx + 1, min(len(rows), row_idx + 16)):
                    nxt = rows[j]
                    dt = int(nxt["ts"]) - t0_rej
                    if dt < 0 or dt > 8000:
                        break
                    if nxt.get("type") == "swipe":
                        break
                    if nxt.get("type") == "tap":
                        if taps_seq and (int(nxt["ts"]) - last_t) > 2500:
                            break
                        ch = (nxt.get("ch") or "").strip().lower()
                        if len(ch) == 1 and ch.isalpha():
                            taps_seq.append(ch)
                            last_t = int(nxt["ts"])
                if len(taps_seq) >= 2:
                    joined = "".join(taps_seq)
                    if is_valid_code(joined, trie):
                        recovered_code = joined
                        recover_mode = "offline_retype_taps"
                    elif len(joined) in (3, 5, 7) and is_valid_code(joined[:-1], trie):
                        # 末尾多敲了一位自然码辅码，剥离后验证前段滑行词码
                        recovered_code = joined[:-1]
                        recover_mode = "offline_retype_taps_strip_aux"

            # 通道 C：离线抢救 <=5s 连续重划链条（最多向后追 4 步直至成功终点）
            if recovered_code is None:
                cur_ts = int(r["ts"])
                for step in range(1, 5):
                    nxt_pos = pos_i + step
                    if nxt_pos >= len(swipe_indices):
                        break
                    nxt_row_idx = swipe_indices[nxt_pos]
                    nxt_r = rows[nxt_row_idx]
                    gap_ms = int(nxt_r["ts"]) - cur_ts
                    if gap_ms < 0 or gap_ms > 5000:
                        break
                    cur_ts = int(nxt_r["ts"])
                    if nxt_row_idx in success_code_by_row:
                        recovered_code, _ = success_code_by_row[nxt_row_idx]
                        recover_mode = f"reswipe_chain_step{step}"
                        target_row_for_group = nxt_row_idx
                        break
                    if nxt_r.get("outcome") not in {"rejected_backspace", "rejected_retyped"}:
                        break

            if recovered_code is None:
                gate3["drop_no_target_label"] += 1
                continue

            if target_row_for_group is not None:
                gid = chain_group_of_row.get(target_row_for_group, f"dev_g_{target_row_for_group}")
                chain_group_of_row[target_row_for_group] = gid
                chain_group_of_row[row_idx] = gid
            else:
                gid = f"dev_g_{row_idx}"

            rejected_candidates.append(
                {
                    "row_idx": row_idx,
                    "ts": int(r["ts"]),
                    "source": "device_telemetry",
                    "group_id": gid,
                    "code": recovered_code,
                    "top1": (r.get("top1") or "").strip().lower(),
                    "outcome": f"recovered_{recover_mode}",
                    "recover_mode": recover_mode,
                    "same_as_top1": recovered_code == (r.get("top1") or "").strip().lower(),
                    "layout": r.get("layout") or {},
                    "key_centers": r["key_centers"],
                    "points": r["points"],
                    "sample_weight": 1.8 if recovered_code != (r.get("top1") or "").strip().lower() else 1.1,
                }
            )
            gate3[f"cand_{recover_mode}"] += 1

    # ---------- 两阶段分宽度 6 参数畸变场预拟合（用高置信初筛样本，绝不用旧 83% 偏置误杀新 77% 窄屏） ----------
    wp_buckets_pre: Dict[int, List[dict]] = collections.defaultdict(list)
    for item in positive_candidates:
        d0, d1 = endpoint_errors(item["code"], item["points"], item["key_centers"], DEFAULT_DEPLOY_THUMB_WX, DEFAULT_DEPLOY_THUMB_WY)
        if d0 <= 0.20 and d1 <= 0.20:
            wp = int((item["layout"] or {}).get("wp", 0))
            wp_buckets_pre[wp].append(item)

    pre_fields_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}
    for wp, b_items in wp_buckets_pre.items():
        wx, wy, _ = fit_thumb_field_from_samples(b_items, DEFAULT_DEPLOY_THUMB_WX, DEFAULT_DEPLOY_THUMB_WY, min_endpoints=60)
        pre_fields_by_wp[wp] = (wx, wy)

    def get_field_for_item(item: dict) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        wp = int((item["layout"] or {}).get("wp", 0))
        return pre_fields_by_wp.get(wp, (DEFAULT_DEPLOY_THUMB_WX, DEFAULT_DEPLOY_THUMB_WY))

    # ---------- 批量运行 7.69M 大老师做 CTC 强制对齐交叉验真 ----------
    all_cands = positive_candidates + rejected_candidates
    all_feats = [extract_features_for_record(it["points"], it["key_centers"]) for it in all_cands]
    all_emits = batch_run_onnx(teacher_sess, all_feats)

    clean_device_swipes: List[dict] = []

    # 门神 2 + 门神 4（正面样本交叉验真）
    for item, emit in zip(positive_candidates, all_emits[: len(positive_candidates)]):
        wx, wy = get_field_for_item(item)
        d0, d1 = endpoint_errors(item["code"], item["points"], item["key_centers"], wx, wy)
        t_idx = [LETTER_TO_IDX[ch] for ch in item["code"]]
        lp_per_char = ctc_forced_log_prob(emit, t_idx) / len(t_idx)
        plen_ratio = path_length_ratio(item["code"], item["points"], item["key_centers"])

        is_hard_human = item["outcome"] in {"alt_selected", "accepted_with_aux"}
        ep_lim = max_ep_err_hard if is_hard_human else max_ep_err_accept
        lp_lim = min_teacher_lp_recover if is_hard_human else min_teacher_lp_accept

        if d0 > ep_lim or d1 > ep_lim:
            gate2[f"drop_ep_{item['outcome']}"] += 1
            continue
        if lp_per_char < lp_lim:
            gate2[f"drop_teacher_lp_{item['outcome']}"] += 1
            continue
        if not (0.40 <= plen_ratio <= 2.10):
            gate2[f"drop_path_ratio_{item['outcome']}"] += 1
            continue

        item["ep_err"] = [round(d0, 4), round(d1, 4)]
        item["teacher_lp_per_char"] = round(lp_per_char, 4)
        item["path_ratio"] = round(plen_ratio, 4)
        clean_device_swipes.append(item)
        gate2[f"keep_{item['outcome']}"] += 1
        if item["outcome"] == "accepted_with_aux":
            gate4["kept_with_aux"] += 1

    # 门神 3（退格拒绝抢救样本的三重防张冠李戴锁）
    for item, emit in zip(rejected_candidates, all_emits[len(positive_candidates) :]):
        wx, wy = get_field_for_item(item)
        d0, d1 = endpoint_errors(item["code"], item["points"], item["key_centers"], wx, wy)
        t_idx = [LETTER_TO_IDX[ch] for ch in item["code"]]
        lp_per_char = ctc_forced_log_prob(emit, t_idx) / len(t_idx)
        plen_ratio = path_length_ratio(item["code"], item["points"], item["key_centers"])

        # 防张冠李戴三重锁：1) 起终几何强吻合 2) 轨迹弧长比合理 3) 大老师对齐验真
        if d0 > 0.17 or d1 > 0.17:
            gate3["drop_mismatch_ep"] += 1
            continue
        if not (0.45 <= plen_ratio <= 1.85):
            gate3["drop_mismatch_path_ratio"] += 1
            continue
        if lp_per_char < min_teacher_lp_recover:
            gate3["drop_mismatch_teacher_lp"] += 1
            continue

        item["ep_err"] = [round(d0, 4), round(d1, 4)]
        item["teacher_lp_per_char"] = round(lp_per_char, 4)
        item["path_ratio"] = round(plen_ratio, 4)
        clean_device_swipes.append(item)
        gate3["kept_recovered_total"] += 1
        gate3[f"kept_{item['recover_mode']}"] += 1
        if item["same_as_top1"]:
            gate3["kept_same_as_top1"] += 1
        else:
            gate3["kept_hard_diff_from_top1"] += 1

    # ---------- 按宽度分桶重拟合最终精确 6 参数畸变场 ----------
    final_fields_by_wp: Dict[str, dict] = {}
    clean_by_wp: Dict[int, List[dict]] = collections.defaultdict(list)
    for item in clean_device_swipes:
        wp = int((item["layout"] or {}).get("wp", 0))
        clean_by_wp[wp].append(item)

    fitted_tuples_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}
    for wp, b_items in sorted(clean_by_wp.items()):
        wx, wy, n_ep = fit_thumb_field_from_samples(b_items, DEFAULT_DEPLOY_THUMB_WX, DEFAULT_DEPLOY_THUMB_WY, min_endpoints=40)
        fitted_tuples_by_wp[wp] = (wx, wy)
        final_fields_by_wp[f"wp_{wp}"] = {
            "swipes": len(b_items),
            "endpoints": n_ep,
            "wx": [round(v, 6) for v in wx],
            "wy": [round(v, 6) for v in wy],
        }

    # ---------- 严格按重划会话组切分 20% 固定盲测集（零时间泄露，可选钉死旧盲测集防跨代泄露） ----------
    pinned_blind_ts: set[int] = set()
    if pin_blind_from is not None and pin_blind_from.is_file():
        for line in pin_blind_from.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                pinned_blind_ts.add(int(json.loads(line)["ts"]))
            except Exception:
                pass

    groups: Dict[str, List[dict]] = collections.defaultdict(list)
    for item in clean_device_swipes:
        groups[item["group_id"]].append(item)

    # 按组内首条稳定时间戳做确定性哈希（文件追加不漂移）；命中 pinned_blind_ts 的会话组强制归入盲测集
    def group_hash(g_items: Sequence[dict]) -> float:
        min_ts = min(int(it["ts"]) for it in g_items)
        h = hashlib.sha256(f"{seed}:ts_{min_ts}".encode("utf-8")).digest()
        return int.from_bytes(h[:8], "big") / float(1 << 64)

    device_train: List[dict] = []
    device_blind: List[dict] = []
    pinned_group_cnt = 0
    for gid, g_items in sorted(groups.items(), key=lambda kv: (int((kv[1][0]["layout"] or {}).get("wp", 0)), group_hash(kv[1]))):
        is_pinned = bool(pinned_blind_ts) and any(int(it["ts"]) in pinned_blind_ts for it in g_items)
        if is_pinned:
            pinned_group_cnt += 1
            device_blind.extend(g_items)
        elif group_hash(g_items) < blind_ratio:
            device_blind.extend(g_items)
        else:
            device_train.extend(g_items)

    # ---------- 合并历史 275 条旧真手池（全部进入训练合池，与新盲测严格零交集） ----------
    legacy_items, legacy_audit = load_legacy_personal(legacy_sessions, trie, max_ep_err=max_ep_err_accept)
    combined_train = legacy_items + device_train

    # ---------- 同口径离线基线评测（现网 Tiny + 旧 6 参数 vs 现网 Tiny + 最新主力宽度新 6 参数 vs Large 大老师） ----------
    dominant_wp = max(clean_by_wp.keys(), key=lambda k: len(clean_by_wp[k]))
    dominant_field = fitted_tuples_by_wp[dominant_wp]

    if skip_baselines:
        baseline_tiny_old_field = {"skipped": True}
        baseline_tiny_new_field = {"skipped": True}
        baseline_large_new_field = {"skipped": True}
    else:
        baseline_tiny_old_field = evaluate_baseline(device_blind, deploy_tiny_onnx, trie, override_thumb_field=None)
        baseline_tiny_new_field = evaluate_baseline(device_blind, deploy_tiny_onnx, trie, override_thumb_field=dominant_field)
        baseline_large_new_field = evaluate_baseline(device_blind, teacher_onnx, trie, override_thumb_field=dominant_field)

    # ---------- 写盘（仅落本地隔离目录 data/recordings/cleaned_v4/） ----------
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: pathlib.Path, items: Sequence[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "personal_train_v4.jsonl", combined_train)
    write_jsonl(out_dir / "personal_blind_test_v4.jsonl", device_blind)
    write_jsonl(out_dir / "aux_tap_eval_v4.jsonl", aux_eval_records)
    write_jsonl(out_dir / "taps_clean_v4.jsonl", clean_taps)

    # 脱敏分布统计（严禁包含任何明文编码或预览词）
    def summarize_split(items: Sequence[dict]) -> dict:
        by_src = collections.Counter(it.get("source") for it in items)
        by_oc = collections.Counter(it.get("outcome") for it in items)
        by_wp = collections.Counter(str((it.get("layout") or {}).get("wp", "unknown")) for it in items)
        by_len = collections.Counter(len(it["code"]) for it in items)
        return {
            "total": len(items),
            "by_source": dict(sorted(by_src.items())),
            "by_outcome": dict(sorted(by_oc.items())),
            "by_wp": dict(sorted(by_wp.items())),
            "by_code_len": dict(sorted(by_len.items())),
        }

    report = {
        "schema_version": 4,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "input_files": [f.name for f in files],
        "bad_json_lines": bad_json,
        "gate1_structure": dict(sorted(gate1.items())),
        "gate2_positive_verify": dict(sorted(gate2.items())),
        "gate3_rejected_recovery": dict(sorted(gate3.items())),
        "gate4_aux_extract": {
            **dict(sorted(gate4.items())),
            "aux_eval_records": len(aux_eval_records),
        },
        "gate5_taps": tap_audit,
        "legacy_personal": legacy_audit,
        "splits": {
            "device_clean_total": len(clean_device_swipes),
            "pinned_blind_groups": pinned_group_cnt,
            "device_train": summarize_split(device_train),
            "device_blind_20pct": summarize_split(device_blind),
            "combined_train_pool": summarize_split(combined_train),
        },
        "thumb_fields_by_wp": final_fields_by_wp,
        "dominant_wp": dominant_wp,
        "old_deploy_thumb_field": {
            "wx": [round(v, 6) for v in DEFAULT_DEPLOY_THUMB_WX],
            "wy": [round(v, 6) for v in DEFAULT_DEPLOY_THUMB_WY],
        },
        "blind_test_baselines": {
            "deploy_tiny_with_old_83_field": baseline_tiny_old_field,
            "deploy_tiny_with_new_dominant_field": baseline_tiny_new_field,
            "teacher_large_with_new_dominant_field": baseline_large_new_field,
        },
    }
    (out_dir / "clean_report_v4.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="M4-B 五道门神数据清洗与 20% 防泄露盲测切分管线")
    parser.add_argument("--telemetry-dir", type=pathlib.Path, default=ROOT_DIR / "data" / "recordings" / "telemetry_device")
    parser.add_argument("--legacy-sessions", type=pathlib.Path, default=ROOT_DIR / "data" / "recordings" / "sessions.jsonl")
    parser.add_argument("--trie", type=pathlib.Path, default=ROOT_DIR / "m3" / "assets" / "moran_trie.bin")
    parser.add_argument("--teacher-onnx", type=pathlib.Path, default=ROOT_DIR / "models" / "v3" / "moran_v3_large_int8.onnx")
    parser.add_argument("--deploy-tiny-onnx", type=pathlib.Path, default=ROOT_DIR / "models" / "v3" / "moran_v3_tiny_deploy_int8.onnx")
    parser.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "data" / "recordings" / "cleaned_v4")
    parser.add_argument("--blind-ratio", type=float, default=0.20)
    parser.add_argument(
        "--pin-blind-from",
        type=pathlib.Path,
        default=None,
        help="可选：将旧盲测集 JSONL 涉及的会话组全部钉死在验证集，确保跨代同口径评测绝对零泄露",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="跳过末尾三组旧版模型全量束搜索基线评测以加快清洗（供云端独立 PK 管线使用）",
    )
    args = parser.parse_args()

    report = run_cleaning_pipeline(
        telemetry_dir=args.telemetry_dir,
        legacy_sessions=args.legacy_sessions,
        trie_path=args.trie,
        teacher_onnx=args.teacher_onnx,
        deploy_tiny_onnx=args.deploy_tiny_onnx,
        out_dir=args.out_dir,
        blind_ratio=args.blind_ratio,
        pin_blind_from=args.pin_blind_from,
        skip_baselines=args.skip_baselines,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
