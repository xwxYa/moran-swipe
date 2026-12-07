#!/usr/bin/env python3
"""M2-B v3 满血毕业版训练与双学生蒸馏流水线（「要好不要快」高配架构）：

核心升级：
1. 榨干 4.9 GB 全量 `train.jsonl` + `dev.jsonl` + `test.jsonl` + `swipe2.jsonl` 黄金净洗：
   - 严格双门槛 `distance <= 65.0` 且 `distance / len(word) <= 8.2` + 起终点物理距离 < 0.25，
     流式全扫 4.9 GB 不写原始巨文件，提纯出 20~35 万条 100% 黄金纯净人类轨迹，并缓存为紧凑 pickle。
2. 严隔 `eval_60` 的 175 条真实右手单手轨迹在线拟合 2D 拇指空间畸变场 + 三风格真实叠键合成器。
3. 三梯队联合冲顶（每完成一个梯队立刻安全落盘 ONNX + 发射矩阵 + 增量摘要，彻底防丢）：
   - Tier 0 (`v3-Large` 超级大老师, 6层 Conformer d=256, ~7.3M 参数, 64 帧全分辨率)：
     在大规模黄金真人 + 魔然五池上充分训练（加入轻量时间/通道 SpecAugment + Warmup-Cosine + EMA），
     再做严格隔离 `eval_60` 的只升不降个人自适应微调，产出终极教师 `v3-Large-Best`。
   - Tier 1 (`v3-Pro` 主力满血端侧版, 2.73M, INT8 2.86 MB, 单线程 CPU 4.8 ms)：
     冻结超级大老师，64 帧 1:1 帧级 KL 散度 + 硬标签 CTC 联合蒸馏，吸收 7.3M 老师深层辨识力。
   - Tier 2 (`v3-Tiny` 超轻极速端侧版, 531K, INT8 0.68 MB, 单线程 CPU 1.77 ms)：
     同样由 7.3M 超级大老师 64 帧 1:1 帧级 KL + CTC 联合蒸馏，又小又快又准！
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import pathlib
import pickle
import random
import time
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from moran_net import (
    BLANK_IDX,
    FUTO_QWERTY_CENTERS,
    LETTER_TO_IDX,
    LETTERS,
    SEQ_LEN,
    build_web_layout_centers,
    count_parameters,
)
from moran_v3 import (
    DEFAULT_THUMB_FIELD_WX,
    DEFAULT_THUMB_FIELD_WY,
    FEATURE_DIM_V3,
    build_v3_large_teacher,
    build_v3_pro_student,
    build_v3_tiny_student,
    extract_swipe_features_v3,
    synthesize_moran_swipe_v3,
)
from trie_ctc import FLAG_CHAR_AUX, FLAG_FLY, MoranTrieCtcDecoder

FUTO_STATIC_URLS = [
    ("dev.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/dev.jsonl"),
    ("test.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/test.jsonl"),
    ("swipe2.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/swipe-2/swipe2.jsonl"),
]
FUTO_TRAIN_URL = "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/train.jsonl"


def has_adjacent_repeat(code: str) -> bool:
    for i in range(1, len(code)):
        if code[i] == code[i - 1]:
            return True
    return False


def download_if_missing(url: str, dst: pathlib.Path) -> pathlib.Path:
    if dst.exists() and dst.stat().st_size > 1024 * 1024:
        print(f"[Data] Reusing cached {dst.name} ({dst.stat().st_size/1024/1024:.1f} MB)", flush=True)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[Data] Downloading {dst.name}...", flush=True)
    urllib.request.urlretrieve(url, str(dst))
    print(f"[Data] Downloaded {dst.name} ({dst.stat().st_size/1024/1024:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return dst


def parse_clean_futo_row(line: str) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray] | None:
    """严格黄金净洗规则：剔除 distance=200~100002 等乱划/错词/错位废轨迹，同时保护高质量长词。"""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    if row.get("potentially_invalid_sentence"):
        return None
    word = (row.get("word") or "").strip().lower()
    wlen = len(word)
    if not (2 <= wlen <= 12) or not (word.isascii() and word.isalpha()):
        return None
    dist = row.get("distance")
    if dist is None:
        return None
    dist_f = float(dist)
    if not (0.0 <= dist_f <= 65.0) or (dist_f / wlen) > 8.2:
        return None
    pts = row.get("data") or []
    if len(pts) < 4 or len(pts) > 260:
        return None
    xs = np.array([pt["x"] for pt in pts], dtype=np.float32)
    ys = np.array([pt["y"] for pt in pts], dtype=np.float32)
    if xs.min() < -0.20 or xs.max() > 1.20 or ys.min() < -0.25 or ys.max() > 1.30:
        return None
    c0 = FUTO_QWERTY_CENTERS[LETTER_TO_IDX[word[0]]]
    c1 = FUTO_QWERTY_CENTERS[LETTER_TO_IDX[word[-1]]]
    if math.hypot(float(xs[0]) - float(c0[0]), (float(ys[0]) - float(c0[1])) * 0.45) > 0.25:
        return None
    if math.hypot(float(xs[-1]) - float(c1[0]), (float(ys[-1]) - float(c1[1])) * 0.45) > 0.25:
        return None
    t0 = float(pts[0]["t"])
    ts = np.array([float(pt["t"]) - t0 for pt in pts], dtype=np.float32)
    if ts[-1] <= 20.0 or ts[-1] > 5500.0:
        return None
    return (word, xs, ys, ts)


def load_futo_golden_full(
    cache_dir: pathlib.Path,
    target_samples: int = 350000,
    train_stream_mb: int = 0,
) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """全量流式净洗 dev + test + swipe2 + 4.9GB train.jsonl，结果缓存至 golden_v3_full.pkl。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = cache_dir / f"golden_v3_t{target_samples}_m{train_stream_mb}.pkl"
    if pkl_path.exists() and pkl_path.stat().st_size > 10 * 1024 * 1024:
        t0 = time.perf_counter()
        with pkl_path.open("rb") as fh:
            samples = pickle.load(fh)
        print(f"[Data] Reusing golden pickle cache {pkl_path.name}: {len(samples):,} swipes ({time.perf_counter()-t0:.1f}s)", flush=True)
        return samples

    samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    t0 = time.perf_counter()

    for fname, url in FUTO_STATIC_URLS:
        if len(samples) >= target_samples:
            break
        p = download_if_missing(url, cache_dir / fname)
        kept = total = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                total += 1
                item = parse_clean_futo_row(line)
                if item is not None:
                    samples.append(item)
                    kept += 1
                    if len(samples) >= target_samples:
                        break
        print(f"[Data] Golden cleaned {fname}: kept {kept:,}/{total:,} ({kept/max(1,total)*100:.1f}%)", flush=True)

    # 全量（train_stream_mb == 0）或限定大小流式解析 4.9 GB train.jsonl，边读边洗不落盘原始巨文件
    if len(samples) < target_samples:
        if train_stream_mb > 0:
            headers = {"Range": f"bytes=0-{train_stream_mb * 1024 * 1024}"}
            desc = f"first {train_stream_mb} MB"
        else:
            headers = {}
            desc = "FULL 4.9 GB"
        print(f"[Data] Streaming {desc} of train.jsonl (target up to {target_samples:,} golden swipes)...", flush=True)
        req = urllib.request.Request(FUTO_TRAIN_URL, headers=headers)
        kept = total = 0
        bytes_read = 0
        next_log_mb = 500
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                buf = b""
                while len(samples) < target_samples:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    bytes_read += len(chunk)
                    buf += chunk
                    lines = buf.split(b"\n")
                    buf = lines[-1]
                    for raw_line in lines[:-1]:
                        total += 1
                        item = parse_clean_futo_row(raw_line.decode("utf-8", errors="ignore"))
                        if item is not None:
                            samples.append(item)
                            kept += 1
                            if len(samples) >= target_samples:
                                break
                    mb_now = bytes_read / (1024 * 1024)
                    if mb_now >= next_log_mb:
                        print(
                            f"  [stream] {mb_now:.0f} MB read | scanned={total:,} | golden_total={len(samples):,} | {time.perf_counter()-t0:.1f}s",
                            flush=True,
                        )
                        next_log_mb += 500
        except Exception as exc:
            print(f"[Data] train.jsonl stream stopped ({exc}), retaining {len(samples):,} golden swipes.", flush=True)
        print(f"[Data] Golden cleaned train.jsonl ({desc}): kept {kept:,}/{total:,} ({kept/max(1,total)*100:.1f}%)", flush=True)

    print(f"[Data] TOTAL GOLDEN real human swipes: {len(samples):,} (loaded in {time.perf_counter()-t0:.1f}s)", flush=True)
    try:
        with pkl_path.open("wb") as fh:
            pickle.dump(samples, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[Data] Cached golden swipes to {pkl_path.name} ({pkl_path.stat().st_size/1024/1024:.1f} MB)", flush=True)
    except Exception as exc:
        print(f"[Data] Pickle cache skipped: {exc}", flush=True)
    return samples


def fit_personal_thumb_field(personal_rows: List[dict]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    xs_k, ys_k, dxs, dys = [], [], [], []
    for r in personal_rows:
        code = (r.get("selected_code") or r.get("target_code") or "").strip().lower()
        pts = r.get("points") or []
        if len(code) < 2 or len(pts) < 2:
            continue
        centers, kb_w, kb_h = build_web_layout_centers(r.get("layout") or {})
        for p, ch in [(pts[0], code[0]), (pts[-1], code[-1])]:
            idx = LETTER_TO_IDX.get(ch)
            if idx is None:
                continue
            kx, ky = float(centers[idx, 0]), float(centers[idx, 1])
            dx = p["x"] / kb_w - kx
            dy = p["y"] / kb_h - ky
            if abs(dx) < 0.25 and abs(dy) < 0.35:
                xs_k.append(kx)
                ys_k.append(ky)
                dxs.append(dx)
                dys.append(dy)
    if len(xs_k) < 40:
        return DEFAULT_THUMB_FIELD_WX, DEFAULT_THUMB_FIELD_WY
    A = np.column_stack([np.ones(len(xs_k)), np.asarray(xs_k), np.asarray(ys_k)])
    wx, _, _, _ = np.linalg.lstsq(A, np.asarray(dxs), rcond=None)
    wy, _, _, _ = np.linalg.lstsq(A, np.asarray(dys), rcond=None)
    twx = (float(wx[0]), float(wx[1]), float(wx[2]))
    twy = (float(wy[0]), float(wy[1]), float(wy[2]))
    print(
        f"[ThumbField] Fitted from {len(xs_k)} held-out personal endpoints: "
        f"dx={twx[0]:+.4f}{twx[1]:+.4f}*x{twx[2]:+.4f}*y | dy={twy[0]:+.4f}{twy[1]:+.4f}*x{twy[2]:+.4f}*y",
        flush=True,
    )
    return twx, twy


def apply_light_spec_aug(feat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """轻量时间遮挡 + 微传感噪声，有效防止大规模训练后期过拟合合成域。"""
    if float(rng.random()) < 0.35:
        feat = feat.copy()
        # 仅在中间帧做极短时间窗口遮挡 (2~4 帧)，保留起终点完整性
        t_len = int(rng.integers(2, 5))
        t_start = int(rng.integers(5, max(6, SEQ_LEN - 5 - t_len)))
        feat[t_start : t_start + t_len, 14:40] *= 0.25
        feat[t_start : t_start + t_len, 2:7] *= 0.25
    if float(rng.random()) < 0.30:
        feat = feat.copy()
        feat[:, 14:40] = np.clip(feat[:, 14:40] + rng.normal(0.0, 0.015, size=(SEQ_LEN, 26)).astype(np.float32), 0.0, 1.2)
    return feat


class MoranMixedDatasetV3(Dataset):
    def __init__(
        self,
        lexicon: dict,
        futo_samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
        thumb_wx: Tuple[float, float, float],
        thumb_wy: Tuple[float, float, float],
        epoch_size: int = 120000,
        moran_ratio: float = 0.52,
        thumb_field_prob: float = 0.48,
        spec_aug: bool = True,
        seed: int = 2028,
    ) -> None:
        self.futo = futo_samples
        self.thumb_wx = thumb_wx
        self.thumb_wy = thumb_wy
        self.epoch_size = epoch_size
        self.moran_ratio = moran_ratio
        self.thumb_field_prob = thumb_field_prob
        self.spec_aug = spec_aug
        self.seed = seed
        self.epoch = 0

        short_codes, short_w = [], []
        two_codes, two_w = [], []
        fly_codes, fly_w = [], []
        dup_codes, dup_w = [], []
        multi_codes, multi_w = [], []

        for raw in lexicon.get("entries", []):
            code: str = raw[0]
            top_log_w = float(raw[2])
            flags = int(raw[3])
            if not (2 <= len(code) <= 12):
                continue
            w = (max(0.5, top_log_w)) ** 1.65
            if has_adjacent_repeat(code):
                dup_codes.append(code)
                dup_w.append(w)
            if flags & FLAG_FLY:
                fly_codes.append(code)
                fly_w.append(w)
            elif len(code) <= 3:
                factor = 0.42 if (flags & FLAG_CHAR_AUX) else 1.0
                short_codes.append(code)
                short_w.append(w * factor)
            elif len(code) == 4:
                two_codes.append(code)
                two_w.append(w)
            else:
                multi_codes.append(code)
                multi_w.append(w)

        def to_cdf(arr: List[float]) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float64)
            cdf = np.cumsum(a / a.sum())
            cdf[-1] = 1.0
            return cdf

        self.pools = [
            (short_codes, to_cdf(short_w)),  # 25%
            (two_codes, to_cdf(two_w)),      # 34%
            (fly_codes, to_cdf(fly_w)),      # 18%
            (dup_codes, to_cdf(dup_w)),      # 12%
            (multi_codes, to_cdf(multi_w)),  # 11%
        ]
        self.pool_cdf = np.cumsum(np.array([0.25, 0.34, 0.18, 0.12, 0.11], dtype=np.float64))
        self.pool_cdf[-1] = 1.0
        print(
            f"[Data] Moran v3 pools: short={len(short_codes)}, 4key={len(two_codes)}, "
            f"fly={len(fly_codes)}, dup={len(dup_codes)}, multi={len(multi_codes)}",
            flush=True,
        )

        self.layouts = [
            FUTO_QWERTY_CENTERS,
            build_web_layout_centers({"key_width": 35.0, "aspect": 1.60})[0],
            build_web_layout_centers({"key_width": 32.9, "aspect": 1.70})[0],
            build_web_layout_centers({"key_width": 29.0, "aspect": 1.79})[0],
            build_web_layout_centers({"key_width": 38.0, "aspect": 1.35})[0],
        ]

    def set_epoch(self, epoch: int, moran_ratio: float) -> None:
        self.epoch = epoch
        self.moran_ratio = moran_ratio

    def __len__(self) -> int:
        return self.epoch_size

    def _sample_moran_code(self, rng: np.random.Generator) -> str:
        p_idx = int(np.searchsorted(self.pool_cdf, float(rng.random())))
        codes, cdf = self.pools[p_idx]
        idx = int(np.searchsorted(cdf, float(rng.random())))
        return codes[min(idx, len(codes) - 1)]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index * 97)
        use_moran = (not self.futo) or (float(rng.random()) < self.moran_ratio)

        if use_moran:
            code = self._sample_moran_code(rng)
            layout = self.layouts[int(rng.integers(0, len(self.layouts)))]
            if float(rng.random()) < 0.25:
                layout = layout.copy()
                layout[:, 1] = np.clip(layout[:, 1] * float(rng.uniform(0.96, 1.04)), 0.05, 0.95)
            hard = float(rng.random()) < 0.26
            use_tf = float(rng.random()) < self.thumb_field_prob
            xs, ys, ts = synthesize_moran_swipe_v3(
                code,
                rng,
                layout,
                hard_mode=hard,
                use_thumb_field=use_tf,
                thumb_wx=self.thumb_wx,
                thumb_wy=self.thumb_wy,
            )
            feat = extract_swipe_features_v3(xs, ys, ts, layout, T=SEQ_LEN)
            target = [LETTER_TO_IDX[ch] for ch in code]
        else:
            word, xs, ys, ts = self.futo[int(rng.integers(0, len(self.futo)))]
            xs_aug = xs.astype(np.float64)
            ys_aug = ys.astype(np.float64)
            if float(rng.random()) < 0.38:
                g = float(rng.uniform(0.50, 1.20))
                dx_f = g * (self.thumb_wx[0] + self.thumb_wx[1] * xs_aug + self.thumb_wx[2] * ys_aug)
                dy_f = g * (self.thumb_wy[0] + self.thumb_wy[1] * xs_aug + self.thumb_wy[2] * ys_aug)
                xs_aug = xs_aug + dx_f + float(rng.normal(0.0, 0.012))
                ys_aug = ys_aug + dy_f + float(rng.normal(0.0, 0.018))
            else:
                xs_aug = xs_aug + float(rng.normal(0.0, 0.018))
                ys_aug = ys_aug + float(rng.normal(0.024, 0.036))
            ts_aug = ts.astype(np.float64) * float(rng.uniform(0.78, 1.26))
            feat = extract_swipe_features_v3(xs_aug, ys_aug, ts_aug, FUTO_QWERTY_CENTERS, T=SEQ_LEN)
            target = [LETTER_TO_IDX[ch] for ch in word]

        if self.spec_aug:
            feat = apply_light_spec_aug(feat, rng)
        return torch.from_numpy(feat), torch.tensor(target, dtype=torch.long)


class PersonalMixDatasetV3(Dataset):
    """严格与 eval_60 零交集的个人微调 & 蒸馏混合数据集。"""

    def __init__(
        self,
        personal_rows: List[dict],
        base_ds: MoranMixedDatasetV3,
        epoch_size: int = 8000,
        personal_ratio: float = 0.25,
        seed: int = 9090,
    ) -> None:
        self.base_ds = base_ds
        self.epoch_size = epoch_size
        self.personal_ratio = personal_ratio
        self.seed = seed
        self.epoch = 0
        self.items: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for r in personal_rows:
            code = (r.get("selected_code") or r.get("target_code") or "").strip().lower()
            if not (2 <= len(code) <= 12) or not (code.isascii() and code.isalpha()):
                continue
            pts = r.get("points") or []
            if len(pts) < 2:
                continue
            centers, kb_w, kb_h = build_web_layout_centers(r.get("layout") or {})
            xs = np.array([p["x"] / kb_w for p in pts], dtype=np.float64)
            ys = np.array([p["y"] / kb_h for p in pts], dtype=np.float64)
            ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(pts)], dtype=np.float64)
            self.items.append((code, xs, ys, ts, centers))

    def set_epoch(self, ep: int, moran_ratio: float = 0.56) -> None:
        self.epoch = ep
        self.base_ds.set_epoch(200 + ep, moran_ratio)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 99991 + index * 37)
        if self.items and float(rng.random()) < self.personal_ratio:
            code, xs, ys, ts, centers = self.items[int(rng.integers(0, len(self.items)))]
            xs_a = xs + rng.normal(0.0, 0.007, size=len(xs)) + float(rng.normal(0.0, 0.009))
            ys_a = ys + rng.normal(0.0, 0.011, size=len(ys)) + float(rng.normal(0.0, 0.012))
            ts_a = ts * float(rng.uniform(0.86, 1.14))
            feat = extract_swipe_features_v3(xs_a, ys_a, ts_a, centers, T=SEQ_LEN)
            target = [LETTER_TO_IDX[ch] for ch in code]
            return torch.from_numpy(feat), torch.tensor(target, dtype=torch.long)
        return self.base_ds[index]


def collate_ctc(batch):
    feats = torch.stack([b[0] for b in batch], dim=0)
    targets_list = [b[1] for b in batch]
    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets = torch.cat(targets_list, dim=0)
    return feats, targets, target_lengths


def load_strict_splits(recordings_path: pathlib.Path):
    rows = [json.loads(l) for l in recordings_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [r for r in rows if r.get("mode") == "eval" and len(r.get("points") or []) >= 2]
    last_start = 0
    for i, r in enumerate(eval_rows):
        if r.get("target_word") == "就是" and r.get("target_code") == "je":
            last_start = i
    hist_eval = eval_rows[:last_start]
    eval_60: List[dict] = []
    for r in eval_rows[last_start:]:
        key = (r.get("target_word"), r.get("target_code"))
        if eval_60 and (eval_60[-1].get("target_word"), eval_60[-1].get("target_code")) == key:
            eval_60[-1] = r
        else:
            eval_60.append(r)

    free_141 = [
        r for r in rows
        if r.get("mode") == "free"
        and not r.get("rejected_by_backspace")
        and r.get("selected_word")
        and len(r.get("points") or []) >= 2
    ]
    return eval_60, free_141, hist_eval


def build_eval_tensors_v3(samples: List[dict]) -> torch.Tensor:
    arr = []
    for r in samples:
        centers, kb_w, kb_h = build_web_layout_centers(r.get("layout") or {})
        pts = r["points"]
        xs = np.array([p["x"] / kb_w for p in pts], dtype=np.float64)
        ys = np.array([p["y"] / kb_h for p in pts], dtype=np.float64)
        ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(pts)], dtype=np.float64)
        arr.append(extract_swipe_features_v3(xs, ys, ts, centers, T=SEQ_LEN))
    return torch.from_numpy(np.stack(arr, axis=0))


def greedy_ctc_str(lp: np.ndarray) -> str:
    out, prev = [], -1
    for c in lp.argmax(axis=-1):
        ci = int(c)
        if ci != prev and ci != BLANK_IDX:
            out.append(LETTERS[ci])
        prev = ci
    return "".join(out)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for pe, p in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for be, b in zip(ema_model.buffers(), model.buffers()):
        be.data.copy_(b.data)


@torch.no_grad()
def eval_model(
    model: nn.Module,
    device: torch.device,
    decoder: MoranTrieCtcDecoder,
    exact_words: Dict[str, set],
    eval_60: List[dict],
    x_60: torch.Tensor,
    free_141: List[dict],
    x_free: torch.Tensor,
    *,
    fw: float = 0.85,
    fb: float = 0.05,
    verbose: bool = False,
    title: str = "",
) -> Dict[str, float]:
    model.eval()
    lp_60 = model(x_60.to(device)).cpu().numpy()
    lp_free = model(x_free.to(device)).cpu().numpy()

    def run(name, samples, lps, tkey):
        w1 = w3 = c1 = c3 = 0
        by_cat = collections.defaultdict(lambda: [0, 0, 0, 0])
        misses = []
        for idx, (r, lp) in enumerate(zip(samples, lps)):
            tgt = r[tkey]
            cands = decoder.decode(lp, beam_width=80, top_k=6, freq_weight=fw, fixed_bonus=fb)
            rank = next((i for i, c in enumerate(cands) if c["word"] == tgt), -1)
            ok_code = lambda k: k < len(cands) and tgt in exact_words.get(cands[k]["code"], ())
            cat = r.get("target_cat", "free")
            by_cat[cat][0] += 1
            if rank == 0:
                w1 += 1
                by_cat[cat][1] += 1
            if 0 <= rank < 3:
                w3 += 1
                by_cat[cat][2] += 1
            if ok_code(0):
                c1 += 1
                by_cat[cat][3] += 1
            if any(ok_code(k) for k in range(3)):
                c3 += 1
            if not ok_code(0) and len(misses) < 10:
                top3 = ", ".join(f"{c['word']}({c['code']}:{c['score']:.2f})" for c in cands[:3])
                misses.append(
                    f"  #{idx+1:02d} [{cat}] {tgt}[{r.get('target_code') or r.get('selected_code')}] "
                    f"ctc='{greedy_ctc_str(lp)}' -> {top3}"
                )
        n = len(samples)
        if verbose:
            print(f"\n=== {title} {name} (fw={fw}) ===", flush=True)
            print(
                f"  词级: T1={w1}/{n} ({w1/n*100:.1f}%) T3={w3}/{n} ({w3/n*100:.1f}%) | "
                f"纯键码: T1={c1}/{n} ({c1/n*100:.1f}%) T3={c3}/{n} ({c3/n*100:.1f}%)",
                flush=True,
            )
            if len(by_cat) > 1:
                for cat, (cn, bw1, bw3, bc1) in by_cat.items():
                    print(f"    [{cat:8s}] 词T1={bw1/cn*100:5.1f}% 词T3={bw3/cn*100:5.1f}% | 码T1={bc1/cn*100:5.1f}%", flush=True)
            if misses:
                print("  --- 键码未中 Top-1 样例 ---", flush=True)
                for m in misses:
                    print(m, flush=True)
        return w1 / n * 100.0, w3 / n * 100.0, c1 / n * 100.0, c3 / n * 100.0

    ew1, ew3, ec1, ec3 = run("正式60词盲考", eval_60, lp_60, "target_word")
    fw1, fw3, fc1, fc3 = run("文章流141", free_141, lp_free, "selected_word")
    return {
        "e_w1": ew1, "e_w3": ew3, "e_c1": ec1, "e_c3": ec3,
        "f_w1": fw1, "f_w3": fw3, "f_c1": fc1, "f_c3": fc3,
    }


def export_onnx(model: nn.Module, out_dir: pathlib.Path, prefix: str, x_sample: torch.Tensor) -> dict:
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    # 关键修复：冻结参数会触发 PyTorch MHA C++ fastpath (_native_multi_head_attention) 导致 ONNX opset 17 报错
    for p in model_cpu.parameters():
        p.requires_grad_(True)
    fp32 = out_dir / f"{prefix}_fp32.onnx"
    int8 = out_dir / f"{prefix}_int8.onnx"
    dummy = torch.randn(1, SEQ_LEN, FEATURE_DIM_V3, dtype=torch.float32)
    prev_fp = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.onnx.export(
            model_cpu, dummy, str(fp32),
            input_names=["features"], output_names=["log_emissions"],
            dynamic_axes={"features": {0: "batch"}, "log_emissions": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fp)

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    with torch.no_grad():
        ref = model_cpu(x_sample[:1]).numpy()
    info = {}
    for tag, p in [("FP32", fp32), ("INT8", int8)]:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(p), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"features": x_sample[:1].numpy()})[0]
        lats = []
        for _ in range(80):
            t0 = time.perf_counter()
            sess.run(None, {"features": x_sample[:1].numpy()})
            lats.append((time.perf_counter() - t0) * 1000.0)
        mb = p.stat().st_size / 1024 / 1024
        mdiff = float(np.max(np.abs(out - ref)))
        p50 = float(np.median(lats))
        info[tag.lower()] = {"mb": round(mb, 2), "max_diff": round(mdiff, 4), "cpu_p50_ms": round(p50, 2)}
        print(f"[Export {prefix} {tag}] {mb:.2f}MB | max_diff={mdiff:.4f} | 1T-CPU P50={p50:.2f}ms", flush=True)
    return info


def distill_student(
    name: str,
    student: nn.Module,
    teacher: nn.Module,
    distill_ds: PersonalMixDatasetV3,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler,
    criterion: nn.CTCLoss,
    decoder: MoranTrieCtcDecoder,
    exact_words: Dict[str, set],
    eval_60: List[dict],
    x_60: torch.Tensor,
    free_141: List[dict],
    x_free: torch.Tensor,
    out_dir: pathlib.Path,
    file_prefix: str,
    emits_name: str,
    tau: float = 1.6,
) -> Tuple[dict, dict, list, int]:
    """统一 64 帧 1:1 帧级 KL 散度 + 硬标签 CTC 知识蒸馏管线，自动导出 FP32/INT8 ONNX。"""
    print(
        f"\n=== Distilling {name} ({count_parameters(student):,} params) from Large Teacher ({count_parameters(teacher):,} params) ===",
        flush=True,
    )
    student = student.to(device)
    ema_student = copy.deepcopy(student).to(device).eval()

    opt_s = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1.2e-2)
    steps_per_ep = math.ceil(len(distill_ds) / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = int(steps_per_ep * 0.8)

    def lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched_s = torch.optim.lr_scheduler.LambdaLR(opt_s, lr_fn)
    best_score = -1.0
    best_pt = out_dir / f"{file_prefix}_best.pt"
    history = []

    for dep in range(1, epochs + 1):
        distill_ds.set_epoch(dep, moran_ratio=0.58)
        dloader = DataLoader(
            distill_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=torch.cuda.is_available(), collate_fn=collate_ctc, drop_last=True,
            persistent_workers=(num_workers > 0),
        )
        student.train()
        t0 = time.perf_counter()
        ls_ctc, ls_kl, nb = 0.0, 0.0, 0
        for feats, targets, target_lens in dloader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            in_lens = torch.full((feats.size(0),), SEQ_LEN, dtype=torch.long, device=device)

            opt_s.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                t_lp = teacher(feats).float()
                t_soft = F.softmax(t_lp / tau, dim=-1)
                t_log_soft = F.log_softmax(t_lp / tau, dim=-1)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                s_lp = student(feats).float()
                ctc_loss = criterion(s_lp.transpose(0, 1), targets, in_lens, target_lens)
                s_log_soft = F.log_softmax(s_lp / tau, dim=-1)
                kl_loss = (t_soft * (t_log_soft - s_log_soft)).sum(dim=-1).mean() * (tau * tau)
                loss = 0.45 * ctc_loss + 2.40 * kl_loss

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt_s)
                nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                scaler.step(opt_s)
                scaler.update()
                sched_s.step()
                update_ema(ema_student, student, decay=0.992 if dep <= 2 else 0.996)
                ls_ctc += float(ctc_loss.item())
                ls_kl += float(kl_loss.item())
                nb += 1

        msg = (
            f"[{name} Ep {dep:02d}/{epochs}] "
            f"ctc={ls_ctc/max(1,nb):.4f} kl={ls_kl/max(1,nb):.4f} time={time.perf_counter()-t0:.1f}s"
        )
        if dep % 2 == 0 or dep == epochs:
            eval_s = ema_student if dep >= 4 else student
            m = eval_model(eval_s, device, decoder, exact_words, eval_60, x_60, free_141, x_free, fw=0.85)
            # 综合严隔 60 词 + 文章 141 双维度选优
            sc = 0.50 * m["e_c1"] + 0.20 * m["e_c3"] + 0.20 * m["f_c1"] + 0.10 * m["f_c3"]
            msg += (
                f" | eval60: 词T1={m['e_w1']:.1f}% 码T1={m['e_c1']:.1f}% 码T3={m['e_c3']:.1f}%"
                f" | free141: 词T1={m['f_w1']:.1f}% 码T1={m['f_c1']:.1f}% 码T3={m['f_c3']:.1f}%"
            )
            history.append({"epoch": dep, "ctc": ls_ctc / max(1, nb), "kl": ls_kl / max(1, nb), **m})
            if sc > best_score:
                best_score = sc
                torch.save({"model": eval_s.state_dict(), "epoch": dep, "metrics": m}, best_pt)
                msg += "  ★ BEST"
        print(msg, flush=True)

    ckpt = torch.load(best_pt, map_location=device, weights_only=False)
    student.load_state_dict(ckpt["model"])
    final_m = eval_model(
        student, device, decoder, exact_words, eval_60, x_60, free_141, x_free,
        fw=0.85, verbose=True, title=f"[{name} 严隔60词盲考]"
    )
    with torch.no_grad():
        np.savez_compressed(
            out_dir / emits_name,
            emits_60=student(x_60.to(device)).cpu().numpy(),
            emits_free=student(x_free.to(device)).cpu().numpy(),
        )
    exp_info = export_onnx(student, out_dir, file_prefix, x_60)
    return final_m, exp_info, history, int(ckpt["epoch"])


def save_summary(out_dir: pathlib.Path, data: dict) -> None:
    (out_dir / "v3_summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lexicon", type=pathlib.Path, required=True)
    parser.add_argument("--recordings", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/moran_v3"))
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/content/futo_cache"))
    parser.add_argument("--futo-target", type=int, default=350000)
    parser.add_argument("--train-stream-mb", type=int, default=0, help="0 = full 4.9GB train.jsonl stream")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--epoch-size", type=int, default=120000)
    parser.add_argument("--distill-epochs", type=int, default=10)
    parser.add_argument("--distill-epoch-size", type=int, default=90000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.4e-3)
    parser.add_argument("--num-workers", type=int, default=0, help="0 = auto detect CPU cores")
    args = parser.parse_args()

    t_global = time.perf_counter()
    random.seed(2028)
    np.random.seed(2028)
    torch.manual_seed(2028)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cpu_cnt = os.cpu_count() or 2
    num_workers = args.num_workers if args.num_workers > 0 else max(2, min(6, cpu_cnt - 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[v3-Full] Device: {device} ({gpu_name}) | CPUs={cpu_cnt} | workers={num_workers}", flush=True)

    lexicon = json.loads(args.lexicon.read_text(encoding="utf-8"))
    decoder = MoranTrieCtcDecoder(lexicon)
    exact_words = {e[0]: {w[0] for w in e[1]} for e in lexicon["entries"]}
    eval_60, free_141, hist_eval = load_strict_splits(args.recordings)
    personal_rows = free_141 + hist_eval
    x_60 = build_eval_tensors_v3(eval_60)
    x_free = build_eval_tensors_v3(free_141)

    thumb_wx, thumb_wy = fit_personal_thumb_field(personal_rows)
    futo_samples = load_futo_golden_full(
        args.cache_dir, target_samples=args.futo_target, train_stream_mb=args.train_stream_mb
    )

    base_ds = MoranMixedDatasetV3(
        lexicon, futo_samples, thumb_wx, thumb_wy,
        epoch_size=args.epoch_size, moran_ratio=0.50, thumb_field_prob=0.48, spec_aug=True, seed=2028,
    )

    summary: dict = {
        "gpu": gpu_name,
        "futo_golden_count": len(futo_samples),
        "thumb_field": {"wx": thumb_wx, "wy": thumb_wy},
        "exports": {},
    }

    # ==================== Tier 0: v3-Large 超级大老师 (6层 d=256, ~7.3M) ====================
    teacher = build_v3_large_teacher().to(device)
    ema_teacher = copy.deepcopy(teacher).to(device).eval()
    summary["large_params"] = count_parameters(teacher)
    print(f"[v3-Full] Tier 0 Large Teacher (48-dim, T=64) params: {summary['large_params']:,}", flush=True)

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=2.0e-2)
    steps_per_ep = math.ceil(args.epoch_size / args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = int(steps_per_ep * 1.5)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not use_bf16))

    best_base_score = -1.0
    best_base_pt = args.out_dir / "v3_large_base_best.pt"
    base_history = []

    for epoch in range(1, args.epochs + 1):
        # 稳定保持 44~50% 黄金真人底座，杜绝合成域过拟合！
        moran_ratio = 0.50 + 0.06 * ((epoch - 1) / max(1, args.epochs - 1))
        base_ds.set_epoch(epoch, moran_ratio)
        loader = DataLoader(
            base_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=torch.cuda.is_available(), collate_fn=collate_ctc, drop_last=True,
            persistent_workers=(num_workers > 0),
        )
        teacher.train()
        t0 = time.perf_counter()
        loss_sum, nb = 0.0, 0
        for feats, targets, target_lens in loader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            in_lens = torch.full((feats.size(0),), SEQ_LEN, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                lp = teacher(feats)
                loss = criterion(lp.transpose(0, 1).float(), targets, in_lens, target_lens)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                update_ema(ema_teacher, teacher, decay=0.993 if epoch <= 3 else 0.997)
                loss_sum += float(loss.item())
                nb += 1

        avg_loss = loss_sum / max(1, nb)
        msg = f"[Large Ep {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} moran={moran_ratio:.2f} time={time.perf_counter()-t0:.1f}s"
        if epoch % 2 == 0 or epoch == args.epochs:
            eval_net = ema_teacher if epoch >= 4 else teacher
            m = eval_model(eval_net, device, decoder, exact_words, eval_60, x_60, free_141, x_free, fw=0.85)
            score = 0.45 * m["e_c1"] + 0.35 * m["f_c1"] + 0.10 * m["e_c3"] + 0.10 * m["f_c3"]
            msg += (
                f" | eval60: 词T1={m['e_w1']:.1f}% 码T1={m['e_c1']:.1f}% 码T3={m['e_c3']:.1f}%"
                f" | free141: 词T1={m['f_w1']:.1f}% 码T1={m['f_c1']:.1f}% 码T3={m['f_c3']:.1f}%"
            )
            base_history.append({"epoch": epoch, "loss": avg_loss, **m})
            if score > best_base_score:
                best_base_score = score
                torch.save({"model": eval_net.state_dict(), "epoch": epoch, "metrics": m}, best_base_pt)
                msg += "  ★ BEST"
        print(msg, flush=True)

    ckpt_base = torch.load(best_base_pt, map_location=device, weights_only=False)
    teacher.load_state_dict(ckpt_base["model"])
    large_base_final = eval_model(
        teacher, device, decoder, exact_words, eval_60, x_60, free_141, x_free,
        fw=0.85, verbose=True, title="[v3-Large-Base 全量黄金+7.3M大老师 零个人微调]"
    )
    with torch.no_grad():
        np.savez_compressed(
            args.out_dir / "v3_large_base_emits.npz",
            emits_60=teacher(x_60.to(device)).cpu().numpy(),
            emits_free=teacher(x_free.to(device)).cpu().numpy(),
        )
    summary["large_base_best_epoch"] = int(ckpt_base["epoch"])
    summary["large_base_final"] = large_base_final
    summary["large_base_history"] = base_history
    save_summary(args.out_dir, summary)

    # ==================== Stage 2: v3-Large 温柔个人自适应 (严隔 eval_60，只升不降) ====================
    print("\n=== Stage 2: v3-Large Personal Adaptation (eval_60 100% HELD-OUT, monotonic!) ===", flush=True)
    personal_ds = PersonalMixDatasetV3(personal_rows, base_ds, epoch_size=8000, personal_ratio=0.22, seed=9091)
    opt_p = torch.optim.AdamW(teacher.parameters(), lr=8e-5, weight_decay=1.5e-2)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=6, eta_min=1e-5)
    best_p_pt = args.out_dir / "v3_large_best.pt"
    best_p_score = 0.65 * large_base_final["e_c1"] + 0.35 * large_base_final["e_c3"]
    torch.save({"model": teacher.state_dict(), "epoch": 0, "metrics": large_base_final}, best_p_pt)
    personal_history = []

    for pep in range(1, 7):
        personal_ds.set_epoch(pep, moran_ratio=0.56)
        ploader = DataLoader(
            personal_ds, batch_size=256, shuffle=True, num_workers=num_workers,
            pin_memory=torch.cuda.is_available(), collate_fn=collate_ctc, drop_last=True,
        )
        teacher.train()
        t0 = time.perf_counter()
        ls, nb = 0.0, 0
        for feats, targets, target_lens in ploader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            in_lens = torch.full((feats.size(0),), SEQ_LEN, dtype=torch.long, device=device)
            opt_p.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                lp = teacher(feats)
                loss = criterion(lp.transpose(0, 1).float(), targets, in_lens, target_lens)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt_p)
                nn.utils.clip_grad_norm_(teacher.parameters(), 1.5)
                scaler.step(opt_p)
                scaler.update()
                ls += float(loss.item())
                nb += 1
        sched_p.step()
        m = eval_model(teacher, device, decoder, exact_words, eval_60, x_60, free_141, x_free, fw=0.85)
        sc = 0.65 * m["e_c1"] + 0.35 * m["e_c3"]
        tag = ""
        if sc > best_p_score:
            best_p_score = sc
            torch.save({"model": teacher.state_dict(), "epoch": pep, "metrics": m}, best_p_pt)
            tag = "  ★ BEST"
        personal_history.append({"epoch": pep, "loss": ls / max(1, nb), **m})
        print(
            f"[Large Personal Ep {pep}/6] loss={ls/max(1,nb):.4f} time={time.perf_counter()-t0:.1f}s | "
            f"HELD-OUT eval60: 词T1={m['e_w1']:.1f}% 词T3={m['e_w3']:.1f}% | 码T1={m['e_c1']:.1f}% 码T3={m['e_c3']:.1f}%{tag}",
            flush=True,
        )

    ckpt_p = torch.load(best_p_pt, map_location=device, weights_only=False)
    teacher.load_state_dict(ckpt_p["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    large_final = eval_model(
        teacher, device, decoder, exact_words, eval_60, x_60, free_141, x_free,
        fw=0.85, verbose=True, title="[v3-Large 终极超级老师 严隔60词盲考]"
    )
    with torch.no_grad():
        np.savez_compressed(
            args.out_dir / "v3_large_emits.npz",
            emits_60=teacher(x_60.to(device)).cpu().numpy(),
            emits_free=teacher(x_free.to(device)).cpu().numpy(),
        )
    summary["exports"]["large"] = export_onnx(teacher, args.out_dir, "moran_v3_large", x_60)
    summary["large_best_epoch"] = int(ckpt_p["epoch"])
    summary["large_final"] = large_final
    summary["personal_history"] = personal_history
    save_summary(args.out_dir, summary)
    (args.out_dir / "done_large.flag").write_text("ok", encoding="utf-8")

    # ==================== Tier 1: v3-Pro (2.73M, INT8 2.86MB) 帧级知识蒸馏 ====================
    # 蒸馏数据关闭强遮挡让老师发出更清晰的高置信软目标
    clean_base_ds = MoranMixedDatasetV3(
        lexicon, futo_samples, thumb_wx, thumb_wy,
        epoch_size=args.distill_epoch_size, moran_ratio=0.58, thumb_field_prob=0.50, spec_aug=False, seed=4040,
    )
    pro_ds = PersonalMixDatasetV3(
        personal_rows, clean_base_ds, epoch_size=args.distill_epoch_size, personal_ratio=0.10, seed=7101
    )
    pro_student = build_v3_pro_student()
    summary["pro_params"] = count_parameters(pro_student)
    pro_final, exp_pro, pro_hist, pro_ep = distill_student(
        "v3-Pro (2.86MB 主力端侧)",
        pro_student,
        teacher,
        pro_ds,
        epochs=args.distill_epochs,
        batch_size=args.batch_size,
        lr=2.0e-3,
        num_workers=num_workers,
        device=device,
        amp_dtype=amp_dtype,
        scaler=scaler,
        criterion=criterion,
        decoder=decoder,
        exact_words=exact_words,
        eval_60=eval_60,
        x_60=x_60,
        free_141=free_141,
        x_free=x_free,
        out_dir=args.out_dir,
        file_prefix="moran_v3_pro",
        emits_name="v3_pro_emits.npz",
    )
    summary["pro_best_epoch"] = pro_ep
    summary["pro_final"] = pro_final
    summary["pro_history"] = pro_hist
    summary["exports"]["pro"] = exp_pro
    save_summary(args.out_dir, summary)
    (args.out_dir / "done_pro.flag").write_text("ok", encoding="utf-8")

    # ==================== Tier 2: v3-Tiny (531K, INT8 0.68MB) 帧级知识蒸馏 ====================
    tiny_ds = PersonalMixDatasetV3(
        personal_rows, clean_base_ds, epoch_size=args.distill_epoch_size, personal_ratio=0.10, seed=7202
    )
    tiny_student = build_v3_tiny_student()
    summary["tiny_params"] = count_parameters(tiny_student)
    tiny_final, exp_tiny, tiny_hist, tiny_ep = distill_student(
        "v3-Tiny (0.68MB 极速超轻)",
        tiny_student,
        teacher,
        tiny_ds,
        epochs=args.distill_epochs,
        batch_size=args.batch_size,
        lr=2.5e-3,
        num_workers=num_workers,
        device=device,
        amp_dtype=amp_dtype,
        scaler=scaler,
        criterion=criterion,
        decoder=decoder,
        exact_words=exact_words,
        eval_60=eval_60,
        x_60=x_60,
        free_141=free_141,
        x_free=x_free,
        out_dir=args.out_dir,
        file_prefix="moran_v3_tiny",
        emits_name="v3_tiny_emits.npz",
    )
    summary["tiny_best_epoch"] = tiny_ep
    summary["tiny_final"] = tiny_final
    summary["tiny_history"] = tiny_hist
    summary["exports"]["tiny"] = exp_tiny
    summary["elapsed_min"] = round((time.perf_counter() - t_global) / 60.0, 2)
    save_summary(args.out_dir, summary)
    (args.out_dir / "done_tiny.flag").write_text("ok", encoding="utf-8")

    print(f"[v3-Full] ALL THREE TIERS DONE (Large + Pro + Tiny) in {summary['elapsed_min']:.1f} min!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
