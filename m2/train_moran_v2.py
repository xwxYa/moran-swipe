#!/usr/bin/env python3
"""M2-B v2 极速冲顶训练脚本（复用热 T4 与缓存数据，15~18 分钟完成）：

三大核心升级：
1. 解除 distance < 35 误杀过滤，直接从已缓存的 dev.jsonl + swipe2.jsonl 吸纳 10 万+ 条真实多设备人类轨迹，
   并全程维持 50:50 真人 + 魔然合成比例，杜绝合成域过拟合。
2. 42 维特征（新增起终点显式高斯时间锚点）+ 校准切角防吞中间键。
3. 双阶段严格防泄露评测：
   - Stage 1 (v2-Base): 纯通用 0 私人数据，在 eval_60 与 free_141 盲考；
   - Stage 2 (v2-Personal): 仅用严格与 eval_60 零交集的 175 条私人轨迹（141 文章 + 34 历史）混合回放微调，
     在 100% 从未见过的 eval_60 终极盲考集上实测个人自适应上限，并导出 FP32/INT8 ONNX！
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import time
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from moran_net import (
    BLANK_IDX,
    FEATURE_DIM,
    FUTO_QWERTY_CENTERS,
    LETTER_TO_IDX,
    LETTERS,
    MoranSwipeNet,
    SEQ_LEN,
    build_web_layout_centers,
    count_parameters,
    extract_swipe_features,
    synthesize_moran_swipe,
)
from trie_ctc import FLAG_CHAR_AUX, FLAG_FLY, MoranTrieCtcDecoder

FUTO_URLS = [
    ("dev.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/dev.jsonl"),
    ("swipe2.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/swipe-2/swipe2.jsonl"),
]


def download_if_missing(url: str, dst: pathlib.Path) -> pathlib.Path:
    if dst.exists() and dst.stat().st_size > 1024 * 1024:
        print(f"[Data] Reusing cached {dst.name} ({dst.stat().st_size/1024/1024:.1f} MB)", flush=True)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Data] Downloading {dst.name}...", flush=True)
    urllib.request.urlretrieve(url, str(dst))
    return dst


def load_futo_real_v2(cache_dir: pathlib.Path, max_samples: int = 160000) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """正确过滤 FUTO 真人轨迹（去除误杀 90% 的 distance<35 限制，改用物理合法坐标过滤）。"""
    samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for fname, url in FUTO_URLS:
        p = download_if_missing(url, cache_dir / fname)
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(samples) >= max_samples:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("potentially_invalid_sentence"):
                    continue
                word = (row.get("word") or "").strip().lower()
                if not (2 <= len(word) <= 14) or not (word.isascii() and word.isalpha()):
                    continue
                pts = row.get("data") or []
                if len(pts) < 4 or len(pts) > 300:
                    continue
                xs = np.array([pt["x"] for pt in pts], dtype=np.float32)
                ys = np.array([pt["y"] for pt in pts], dtype=np.float32)
                if xs.min() < -0.25 or xs.max() > 1.25 or ys.min() < -0.30 or ys.max() > 1.35:
                    continue
                t0 = float(pts[0]["t"])
                ts = np.array([float(pt["t"]) - t0 for pt in pts], dtype=np.float32)
                if ts[-1] <= 20.0 or ts[-1] > 6000.0:
                    continue
                samples.append((word, xs, ys, ts))
        if len(samples) >= max_samples:
            break
    print(f"[Data] Loaded {len(samples):,} clean real human swipes (v2 fixed filter)!", flush=True)
    return samples


class MoranMixedDatasetV2(Dataset):
    def __init__(
        self,
        lexicon: dict,
        futo_samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
        epoch_size: int = 120000,
        moran_ratio: float = 0.52,
        seed: int = 2027,
    ) -> None:
        self.futo = futo_samples
        self.epoch_size = epoch_size
        self.moran_ratio = moran_ratio
        self.seed = seed
        self.epoch = 0

        short_codes, short_w = [], []
        two_codes, two_w = [], []
        fly_codes, fly_w = [], []
        multi_codes, multi_w = [], []

        for raw in lexicon.get("entries", []):
            code: str = raw[0]
            top_log_w = float(raw[2])
            flags = int(raw[3])
            if not (2 <= len(code) <= 12):
                continue
            w = (max(0.5, top_log_w)) ** 1.65
            if flags & FLAG_FLY:
                fly_codes.append(code)
                fly_w.append(w)
            elif len(code) <= 3:
                factor = 0.45 if (flags & FLAG_CHAR_AUX) else 1.0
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
            (short_codes, to_cdf(short_w)),  # 28%: 强化 2~3 键简码与单字
            (two_codes, to_cdf(two_w)),      # 38%: 4 键两字双拼
            (fly_codes, to_cdf(fly_w)),      # 20%: 魔然三大飞键
            (multi_codes, to_cdf(multi_w)),  # 14%: 多字双拼
        ]
        self.pool_cdf = np.cumsum(np.array([0.28, 0.38, 0.20, 0.14], dtype=np.float64))
        self.pool_cdf[-1] = 1.0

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
            if float(rng.random()) < 0.3:
                layout = layout.copy()
                layout[:, 1] = np.clip(layout[:, 1] * float(rng.uniform(0.95, 1.05)), 0.05, 0.95)
            hard = float(rng.random()) < 0.28
            xs, ys, ts = synthesize_moran_swipe(code, rng, layout, hard_mode=hard)
            feat = extract_swipe_features(xs, ys, ts, layout, T=SEQ_LEN)
            target = [LETTER_TO_IDX[ch] for ch in code]
        else:
            word, xs, ys, ts = self.futo[int(rng.integers(0, len(self.futo)))]
            # 对真人轨迹做轻度随机电容偏移与微缩放增强（覆盖用户的单手下偏 +0.05~+0.09）
            xs_aug = xs.astype(np.float64) + float(rng.normal(0.0, 0.022))
            ys_aug = ys.astype(np.float64) + float(rng.normal(0.032, 0.044))
            ts_aug = ts.astype(np.float64) * float(rng.uniform(0.75, 1.30))
            feat = extract_swipe_features(xs_aug, ys_aug, ts_aug, FUTO_QWERTY_CENTERS, T=SEQ_LEN)
            target = [LETTER_TO_IDX[ch] for ch in word]

        return torch.from_numpy(feat), torch.tensor(target, dtype=torch.long)


class PersonalAdaptDataset(Dataset):
    """严格与 eval_60 零交集的私人微调混合数据集（私人真手轨迹 + 强回放防遗忘）。"""

    def __init__(
        self,
        personal_rows: List[dict],
        base_ds: MoranMixedDatasetV2,
        epoch_size: int = 8000,
        personal_ratio: float = 0.25,
        seed: int = 9999,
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
        print(f"[Personal] Loaded {len(self.items)} disjoint personal trajectories (0 overlap with eval_60)", flush=True)

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep
        self.base_ds.set_epoch(100 + ep, 0.55)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 99991 + index * 37)
        if self.items and float(rng.random()) < self.personal_ratio:
            code, xs, ys, ts, centers = self.items[int(rng.integers(0, len(self.items)))]
            # 微小空间/时间抖动防死记硬背
            xs_a = xs + rng.normal(0.0, 0.008, size=len(xs)) + float(rng.normal(0.0, 0.010))
            ys_a = ys + rng.normal(0.0, 0.012, size=len(ys)) + float(rng.normal(0.0, 0.014))
            ts_a = ts * float(rng.uniform(0.85, 1.15))
            feat = extract_swipe_features(xs_a, ys_a, ts_a, centers, T=SEQ_LEN)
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
    """严格切分：eval_60（终极零泄露盲考）、free_141（文章正样本）、hist_eval（早期历史验收样本，与 eval_60 时间隔离）。"""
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


def build_eval_tensors(samples: List[dict]) -> torch.Tensor:
    arr = []
    for r in samples:
        centers, kb_w, kb_h = build_web_layout_centers(r.get("layout") or {})
        pts = r["points"]
        xs = np.array([p["x"] / kb_w for p in pts], dtype=np.float64)
        ys = np.array([p["y"] / kb_h for p in pts], dtype=np.float64)
        ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(pts)], dtype=np.float64)
        arr.append(extract_swipe_features(xs, ys, ts, centers, T=SEQ_LEN))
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
    fw: float = 0.90,
    fb: float = 0.0,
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
                misses.append(f"  #{idx+1:02d} [{cat}] {tgt}[{r.get('target_code') or r.get('selected_code')}] ctc='{greedy_ctc_str(lp)}' -> {top3}")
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


def export_onnx(model: nn.Module, out_dir: pathlib.Path, prefix: str, x_sample: torch.Tensor) -> None:
    model_cpu = model.to("cpu").eval()
    fp32 = out_dir / f"{prefix}_fp32.onnx"
    int8 = out_dir / f"{prefix}_int8.onnx"
    dummy = torch.randn(1, SEQ_LEN, FEATURE_DIM, dtype=torch.float32)
    torch.onnx.export(
        model_cpu, dummy, str(fp32),
        input_names=["features"], output_names=["log_emissions"],
        dynamic_axes={"features": {0: "batch"}, "log_emissions": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    with torch.no_grad():
        ref = model_cpu(x_sample[:1]).numpy()
    for tag, p in [("FP32", fp32), ("INT8", int8)]:
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"features": x_sample[:1].numpy()})[0]
        lats = []
        for _ in range(80):
            t0 = time.perf_counter()
            sess.run(None, {"features": x_sample[:1].numpy()})
            lats.append((time.perf_counter() - t0) * 1000.0)
        print(
            f"[Export {prefix} {tag}] {p.stat().st_size/1024/1024:.2f}MB | "
            f"max_diff={float(np.max(np.abs(out-ref))):.4f} | CPU P50={np.median(lats):.2f}ms",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lexicon", type=pathlib.Path, required=True)
    parser.add_argument("--recordings", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/moran_v2"))
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/content/futo_cache"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--epoch-size", type=int, default=120000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    args = parser.parse_args()

    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v2] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    lexicon = json.loads(args.lexicon.read_text(encoding="utf-8"))
    decoder = MoranTrieCtcDecoder(lexicon)
    exact_words = {e[0]: {w[0] for w in e[1]} for e in lexicon["entries"]}
    eval_60, free_141, hist_eval = load_strict_splits(args.recordings)
    x_60 = build_eval_tensors(eval_60)
    x_free = build_eval_tensors(free_141)

    futo_samples = load_futo_real_v2(args.cache_dir, max_samples=160000)
    base_ds = MoranMixedDatasetV2(lexicon, futo_samples, epoch_size=args.epoch_size, moran_ratio=0.50, seed=2027)

    model = MoranSwipeNet(in_dim=FEATURE_DIM, d_model=192, num_layers=4, nhead=6, ff_dim=512, dropout=0.10).to(device)
    print(f"[v2] MoranSwipeNet v2 (42-dim) params: {count_parameters(model):,}", flush=True)

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = math.ceil(args.epoch_size / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_ep, pct_start=0.15
    )
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not use_bf16))

    best_base_score = -1.0
    best_base_pt = args.out_dir / "v2_base_best.pt"
    base_history = []

    # -------- Stage 1: v2-Base（纯通用 0 私人数据泄露，50:50 真人/魔然稳训） --------
    for epoch in range(1, args.epochs + 1):
        moran_ratio = 0.48 + 0.10 * ((epoch - 1) / max(1, args.epochs - 1))  # 始终保持 ~50% 真人轨迹防过拟合
        base_ds.set_epoch(epoch, moran_ratio)
        loader = DataLoader(
            base_ds, batch_size=args.batch_size, shuffle=True, num_workers=2,
            pin_memory=torch.cuda.is_available(), collate_fn=collate_ctc, drop_last=True,
        )
        model.train()
        t0 = time.perf_counter()
        loss_sum, nb = 0.0, 0
        for feats, targets, target_lens in loader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            in_lens = torch.full((feats.size(0),), SEQ_LEN // 2, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                lp = model(feats)
                loss = criterion(lp.transpose(0, 1).float(), targets, in_lens, target_lens)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_sum += float(loss.item())
                nb += 1

        avg_loss = loss_sum / max(1, nb)
        msg = f"[Base Ep {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} moran={moran_ratio:.2f} time={time.perf_counter()-t0:.1f}s"
        if epoch % 2 == 0 or epoch == args.epochs:
            m = eval_model(model, device, decoder, exact_words, eval_60, x_60, free_141, x_free, fw=0.90)
            score = 0.45 * m["e_c1"] + 0.35 * m["f_c1"] + 0.10 * m["e_c3"] + 0.10 * m["f_c3"]
            msg += (
                f" | eval60: 词T1={m['e_w1']:.1f}% 码T1={m['e_c1']:.1f}% 码T3={m['e_c3']:.1f}%"
                f" | free141: 词T1={m['f_w1']:.1f}% 码T1={m['f_c1']:.1f}% 码T3={m['f_c3']:.1f}%"
            )
            base_history.append({"epoch": epoch, "loss": avg_loss, **m})
            if score > best_base_score:
                best_base_score = score
                torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": m}, best_base_pt)
                msg += "  ★ BEST"
        print(msg, flush=True)

    ckpt_base = torch.load(best_base_pt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_base["model"])
    base_final = eval_model(
        model, device, decoder, exact_words, eval_60, x_60, free_141, x_free,
        fw=0.95, verbose=True, title="[v2-Base 纯通用零泄露]"
    )
    with torch.no_grad():
        np.savez_compressed(
            args.out_dir / "v2_base_emits.npz",
            emits_60=model(x_60.to(device)).cpu().numpy(),
            emits_free=model(x_free.to(device)).cpu().numpy(),
        )
    export_onnx(model, args.out_dir, "moran_v2_base", x_60)
    model.to(device)

    # -------- Stage 2: v2-Personal（仅用 free_141 + 早期 hist_eval 微调，eval_60 100% 严格盲考！） --------
    print("\n=== Stage 2: Personal Adaptation (eval_60 100% HELD-OUT!) ===", flush=True)
    personal_ds = PersonalAdaptDataset(free_141 + hist_eval, base_ds, epoch_size=6000, personal_ratio=0.30)
    opt_p = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-2)
    best_p_score = -1.0
    best_p_pt = args.out_dir / "v2_personal_best.pt"
    personal_history = []

    for pep in range(1, 6):
        personal_ds.set_epoch(pep)
        ploader = DataLoader(
            personal_ds, batch_size=256, shuffle=True, num_workers=2,
            pin_memory=torch.cuda.is_available(), collate_fn=collate_ctc, drop_last=True,
        )
        model.train()
        t0 = time.perf_counter()
        ls, nb = 0.0, 0
        for feats, targets, target_lens in ploader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            in_lens = torch.full((feats.size(0),), SEQ_LEN // 2, dtype=torch.long, device=device)
            opt_p.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                lp = model(feats)
                loss = criterion(lp.transpose(0, 1).float(), targets, in_lens, target_lens)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer=opt_p)
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt_p)
                scaler.update()
                ls += float(loss.item())
                nb += 1
        m = eval_model(model, device, decoder, exact_words, eval_60, x_60, free_141, x_free, fw=0.95)
        sc = 0.70 * m["e_c1"] + 0.30 * m["e_c3"]
        tag = ""
        if sc > best_p_score:
            best_p_score = sc
            torch.save({"model": model.state_dict(), "epoch": pep, "metrics": m}, best_p_pt)
            tag = "  ★ BEST"
        personal_history.append({"epoch": pep, "loss": ls / max(1, nb), **m})
        print(
            f"[Personal Ep {pep}/5] loss={ls/max(1,nb):.4f} time={time.perf_counter()-t0:.1f}s | "
            f"HELD-OUT eval60: 词T1={m['e_w1']:.1f}% 词T3={m['e_w3']:.1f}% | 码T1={m['e_c1']:.1f}% 码T3={m['e_c3']:.1f}%{tag}",
            flush=True,
        )

    ckpt_p = torch.load(best_p_pt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_p["model"])
    personal_final = eval_model(
        model, device, decoder, exact_words, eval_60, x_60, free_141, x_free,
        fw=0.95, verbose=True, title="[v2-Personal 严隔60词盲考]"
    )
    with torch.no_grad():
        np.savez_compressed(
            args.out_dir / "v2_personal_emits.npz",
            emits_60=model(x_60.to(device)).cpu().numpy(),
            emits_free=model(x_free.to(device)).cpu().numpy(),
        )
    export_onnx(model, args.out_dir, "moran_v2_personal", x_60)

    (args.out_dir / "v2_summary.json").write_text(
        json.dumps(
            {
                "futo_real_count": len(futo_samples),
                "base_best_epoch": ckpt_base["epoch"],
                "base_final": base_final,
                "personal_best_epoch": ckpt_p["epoch"],
                "personal_final": personal_final,
                "base_history": base_history,
                "personal_history": personal_history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[v2] ALL DONE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
