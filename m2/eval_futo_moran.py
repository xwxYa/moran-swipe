#!/usr/bin/env python3
"""M2-A 零训练基线评测：FUTO Swipe `honorable_sturgeon` + 魔然 Trie CTC Beam Search。

使用用户在 M1 真机录制的 `data/recordings/sessions.jsonl`（正式 60 词 + 真实盲打文章流），
将原始归一化坐标精确转换到 FUTO `[0, 1] x [0, 1]` 键盘框（兼容全宽与 83% 右手单手模式），
通过 ExecuTorch 运行 `honorable_sturgeon` 通用轨迹编码器，并与 M1 纯几何 SHARK2 正面对决。
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import time
from typing import Dict, List, Tuple

import numpy as np

from trie_ctc import LETTERS, MoranTrieCtcDecoder

QWERTY_ROWS = [
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
]
MAX_KEYS = 64


def resample_60hz_to_T(points: List[dict], kb_w: float, kb_h: float, T: int = 64) -> np.ndarray:
    """按 FUTO 官方预处理：映射到 [0, 1] 键盘框 -> 60Hz 均匀时间重采样 -> 线性插值到 T=64 帧 -> [2, T]。"""
    xs = np.array([p["x"] / kb_w for p in points], dtype=np.float64)
    ys = np.array([p["y"] / kb_h for p in points], dtype=np.float64)
    ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(points)], dtype=np.float64)
    ts = ts - ts[0]

    # 去除极少数非单调或重复时间戳以便线性插值
    if len(ts) >= 2 and ts[-1] > 1e-3:
        # 对相同时间戳加微小递增避免 np.interp 阶跃异常
        for i in range(1, len(ts)):
            if ts[i] <= ts[i - 1]:
                ts[i] = ts[i - 1] + 1e-3
        n60 = max(2, round(ts[-1] / (1000.0 / 60.0)) + 1)
        tt = np.linspace(0.0, ts[-1], n60)
        xs = np.interp(tt, ts, xs)
        ys = np.interp(tt, ts, ys)

    idx = np.linspace(0.0, len(xs) - 1, T)
    base_idx = np.arange(len(xs), dtype=np.float64)
    rx = np.interp(idx, base_idx, xs)
    ry = np.interp(idx, base_idx, ys)
    return np.stack([rx, ry], axis=0).astype(np.float32)


def build_layout_tensors(layout: dict) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """根据录制样本的真实手机键盘参数构建 FUTO [1, 64, 2] 键位中心与 [1, 64] 掩码。"""
    kw = float(layout.get("key_width", 35.0))
    aspect = float(layout.get("aspect", 1.60))
    gap_x = 4.0 / max(kw, 1.0)
    gap_y = 8.0 / max(kw, 1.0)
    step_x = 1.0 + gap_x
    step_y = aspect + gap_y

    # 3 行字母键盘区域总宽（10 键 + 9 个间距）与总高（3 行 + 2 个行间距）
    kb_w = 10.0 + 9.0 * gap_x
    kb_h = 3.0 * aspect + 2.0 * gap_y

    # 对应 style.css 中的精确排版：
    # row-0: 10 键占满
    # row-1: padding 0 5%，9 键居中错半键
    # row-2: 两侧各 1.45 flex 功能键 + 中间 7 字母键（padding 0 1%）
    centers: Dict[str, Tuple[float, float]] = {}
    for ci, ch in enumerate(QWERTY_ROWS[0]):
        centers[ch] = ((0.5 + ci * step_x) / kb_w, (0.5 * aspect) / kb_h)
    for ci, ch in enumerate(QWERTY_ROWS[1]):
        x_norm = 0.5 * kb_w + (ci - 4.0) * step_x
        centers[ch] = (x_norm / kb_w, (0.5 * aspect + step_y) / kb_h)
    for ci, ch in enumerate(QWERTY_ROWS[2]):
        x_norm = 0.5 * kb_w + (ci - 3.0) * step_x
        centers[ch] = (x_norm / kb_w, (0.5 * aspect + 2.0 * step_y) / kb_h)

    keys = np.zeros((1, MAX_KEYS, 2), dtype=np.float32)
    mask = np.zeros((1, MAX_KEYS), dtype=bool)
    for i, ch in enumerate(LETTERS):
        keys[0, i, 0] = centers[ch][0]
        keys[0, i, 1] = centers[ch][1]
        mask[0, i] = True

    return keys, mask, kb_w, kb_h


def greedy_ctc_str(log_emissions: np.ndarray) -> str:
    if log_emissions.ndim == 3:
        log_emissions = log_emissions[0]
    blank = log_emissions.shape[-1] - 1
    out, prev = [], -1
    for c in log_emissions.argmax(axis=-1):
        ci = int(c)
        if ci != prev and ci != blank and ci < 26:
            out.append(LETTERS[ci])
        prev = ci
    return "".join(out)


def load_eval_splits(recordings_path: pathlib.Path) -> Tuple[List[dict], List[dict]]:
    rows = [
        json.loads(line)
        for line in recordings_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_rows = [r for r in rows if r.get("mode") == "eval" and len(r.get("points") or []) >= 2]
    last_start = 0
    for i, r in enumerate(eval_rows):
        if r.get("target_word") == "就是" and r.get("target_code") == "je":
            last_start = i
    final_raw = eval_rows[last_start:]
    eval_60: List[dict] = []
    for r in final_raw:
        key = (r.get("target_word"), r.get("target_code"))
        if eval_60 and (eval_60[-1].get("target_word"), eval_60[-1].get("target_code")) == key:
            eval_60[-1] = r
        else:
            eval_60.append(r)

    free_valid = [
        r
        for r in rows
        if r.get("mode") == "free"
        and not r.get("rejected_by_backspace")
        and r.get("selected_word")
        and len(r.get("points") or []) >= 2
    ]
    return eval_60, free_valid


def main() -> int:
    parser = argparse.ArgumentParser(description="评测 FUTO honorable_sturgeon + 魔然 Trie 在真手轨迹上的表现")
    parser.add_argument("--lexicon", type=pathlib.Path, required=True)
    parser.add_argument("--recordings", type=pathlib.Path, required=True)
    parser.add_argument("--pte", type=pathlib.Path, required=True, help="honorable_sturgeon/model_fp32.pte 或 model_int8.pte")
    parser.add_argument("--beam", type=int, default=80)
    parser.add_argument("--freq-weight", type=float, default=0.45)
    parser.add_argument("--fixed-bonus", type=float, default=0.15)
    parser.add_argument("--sweep", action="store_true", help="对 freq_weight/fixed_bonus 做轻量网格对比")
    parser.add_argument("--save-cache", type=pathlib.Path, default=None, help="缓存编码器输出特征为 .npz 供本地快速实验")
    args = parser.parse_args()

    import torch
    from executorch.runtime import Runtime

    t0 = time.perf_counter()
    lexicon = json.loads(args.lexicon.read_text(encoding="utf-8"))
    decoder = MoranTrieCtcDecoder(lexicon)
    encoder = Runtime.get().load_program(str(args.pte)).load_method("forward")
    print(f"[M2-A] 加载完毕: Trie={decoder.num_codes} 码, pte={args.pte.name}, 耗时={time.perf_counter()-t0:.2f}s")

    eval_60, free_valid = load_eval_splits(args.recordings)
    print(f"[M2-A] 评测集: 正式60词={len(eval_60)}, 自由文章有效标注={len(free_valid)}")

    # 预先跑一次神经网络编码器拿到所有轨迹的 log_emissions / coefficients / lambda
    def encode_all(samples: List[dict]) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[float]]:
        emits: List[np.ndarray] = []
        coeffs: List[np.ndarray] = []
        lams: List[np.ndarray] = []
        lat_ms: List[float] = []
        for r in samples:
            keys, mask, kb_w, kb_h = build_layout_tensors(r.get("layout") or {})
            feat = resample_60hz_to_T(r["points"], kb_w, kb_h, T=64)[None]
            ts = time.perf_counter()
            out = encoder.execute(
                (torch.from_numpy(feat), torch.from_numpy(keys), torch.from_numpy(mask))
            )
            lat_ms.append((time.perf_counter() - ts) * 1000.0)
            emits.append(out[0][0].numpy().copy())
            coeffs.append(out[1][0].numpy().copy())
            lams.append(out[2][0].numpy().copy())
        return emits, coeffs, lams, lat_ms

    emits_60, coeffs_60, lams_60, enc_ms_60 = encode_all(eval_60)
    emits_free, coeffs_free, lams_free, enc_ms_free = encode_all(free_valid)
    if args.save_cache is not None:
        np.savez_compressed(
            args.save_cache,
            emits_60=np.stack(emits_60),
            coeffs_60=np.stack(coeffs_60),
            lams_60=np.stack(lams_60),
            emits_free=np.stack(emits_free),
            coeffs_free=np.stack(coeffs_free),
            lams_free=np.stack(lams_free),
        )
        print(f"[M2-A] 已缓存编码器特征至 {args.save_cache}", flush=True)
    print(
        f"[M2-A] 编码器纯推理耗时: P50={np.median(enc_ms_60 + enc_ms_free):.2f}ms, "
        f"P95={np.percentile(enc_ms_60 + enc_ms_free, 95):.2f}ms",
        flush=True,
    )

    def eval_split(
        name: str,
        samples: List[dict],
        emits: List[np.ndarray],
        target_key: str,
        fw: float,
        fb: float,
        verbose: bool = True,
    ) -> Tuple[float, float]:
        t1 = t3 = 0
        shark_t1 = shark_t3 = 0
        by_cat = collections.defaultdict(lambda: [0, 0, 0])
        dec_ms = []
        misses = []
        wins = []

        for idx, (r, log_e) in enumerate(zip(samples, emits)):
            target = r[target_key]
            ts = time.perf_counter()
            cands = decoder.decode(log_e, beam_width=args.beam, top_k=6, freq_weight=fw, fixed_bonus=fb)
            dec_ms.append((time.perf_counter() - ts) * 1000.0)
            rank = next((i for i, c in enumerate(cands) if c["word"] == target), -1)

            cat = r.get("target_cat", "free")
            by_cat[cat][0] += 1
            if rank == 0:
                t1 += 1
                by_cat[cat][1] += 1
            if 0 <= rank < 3:
                t3 += 1
                by_cat[cat][2] += 1

            # 对比 M1 SHARK2 原始战绩
            if target_key == "target_word":
                s_ok1 = bool(r.get("hit_top1"))
                s_ok3 = bool(r.get("hit_top3"))
            else:
                s_ok1 = (r.get("selected_rank") == 0 and not r.get("user_corrected"))
                s_ok3 = (0 <= int(r.get("selected_rank", 99)) < 3)
            if s_ok1:
                shark_t1 += 1
            if s_ok3:
                shark_t3 += 1

            if rank == 0 and not s_ok1:
                wins.append((idx + 1, target, r.get("target_code") or r.get("selected_code"), greedy_ctc_str(log_e)))
            if rank != 0 and len(misses) < 15:
                top3_str = ", ".join(f"{c['word']}({c['code']}:{c['score']:.2f})" for c in cands[:3])
                misses.append((idx + 1, cat, target, r.get("target_code") or r.get("selected_code"), rank, greedy_ctc_str(log_e), top3_str))

        n = len(samples)
        r1, r3 = t1 / n * 100.0, t3 / n * 100.0
        if verbose:
            print(f"\n=== {name} (fw={fw}, fb={fb}) ===")
            print(
                f"  FUTO+魔然Trie: Top-1={t1}/{n} ({r1:.1f}%) | Top-3={t3}/{n} ({r3:.1f}%) | "
                f"Trie解码 P50={np.median(dec_ms):.2f}ms"
            )
            print(
                f"  M1 SHARK2原版: Top-1={shark_t1}/{n} ({shark_t1/n*100:.1f}%) | "
                f"Top-3={shark_t3}/{n} ({shark_t3/n*100:.1f}%)"
            )
            if len(by_cat) > 1:
                for cat, (cn, c1, c3) in by_cat.items():
                    print(f"    [{cat:8s}] Top-1={c1:2d}/{cn:2d} ({c1/cn*100:5.1f}%) | Top-3={c3:2d}/{cn:2d} ({c3/cn*100:5.1f}%)")
            if wins:
                print(f"  ★ FUTO 逆转 M1 翻车词 ({len(wins)} 条): " + ", ".join(f"{w}[{c}|ctc:{g}]" for _, w, c, g in wins[:10]))
            if misses:
                print(f"  --- 未中 Top-1 样本 ({len(misses)} 条展示) ---")
                for idx, cat, tgt, tc, rk, g, top3 in misses:
                    print(f"    #{idx:02d} [{cat}] {tgt}[{tc}] ctc='{g}' rank={rk} -> {top3}")
        return r1, r3

    if args.sweep:
        print("\n=== 参数快扫 (freq_weight, fixed_bonus) ===")
        for fw in (0.15, 0.30, 0.45, 0.65, 0.85, 1.10):
            for fb in (0.0, 0.20, 0.40):
                a1, a3 = eval_split("60", eval_60, emits_60, "target_word", fw, fb, verbose=False)
                b1, b3 = eval_split("free", free_valid, emits_free, "selected_word", fw, fb, verbose=False)
                print(f"  fw={fw:4.2f} fb={fb:4.2f} | eval60: T1={a1:5.1f}% T3={a3:5.1f}% | free141: T1={b1:5.1f}% T3={b3:5.1f}%")

    eval_split("正式60词真机验收", eval_60, emits_60, "target_word", args.freq_weight, args.fixed_bonus, verbose=True)
    eval_split("真实盲打文章流 (141有效正样本)", free_valid, emits_free, "selected_word", args.freq_weight, args.fixed_bonus, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
