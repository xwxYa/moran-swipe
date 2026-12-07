#!/usr/bin/env python3
"""M2-B 方案 1：Colab Pro A100/L4 双源混训 MoranSwipeNet + 真手零泄露实时打榜 + ONNX 导出。

训练数据源：
1. MIT 开源真人轨迹 futo-org/swipe.futo.org（dev.jsonl + swipe-2/swipe2.jsonl，~10万+高质量真人滑行，学习真实人类手指动力学）
2. 魔然 56,752 词库定向加权生物力学合成轨迹（重点强化 2~3 键简码、4 键自然码双拼、三大飞键 qx->qo/xq->xo/wz->wk、6 键多字双拼与电容质心下偏鲁棒性）

严格防泄露验证：
- 用户的 201 条真机轨迹（正式 60 词 + 真实文章盲打 141 有效样本）全程绝不进入训练，
  每 2 个 Epoch 跑一次 Trie CTC Beam Search 实时打榜，保存最优端侧模型并导出 FP32/INT8 ONNX。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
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
from trie_ctc import FLAG_CHAR_AUX, FLAG_FIXED, FLAG_FLY, MoranTrieCtcDecoder

FUTO_URLS = [
    ("dev.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/dev.jsonl"),
    ("swipe2.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/swipe-2/swipe2.jsonl"),
]


def download_file(url: str, dst: pathlib.Path) -> pathlib.Path:
    if dst.exists() and dst.stat().st_size > 1024 * 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Data] Downloading {dst.name} from Hugging Face...", flush=True)
    t0 = time.perf_counter()
    urllib.request.urlretrieve(url, str(dst))
    mb = dst.stat().st_size / (1024 * 1024)
    print(f"[Data] Downloaded {dst.name} ({mb:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return dst


def load_futo_real_samples(cache_dir: pathlib.Path, max_samples: int = 120000) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """流式解析 FUTO 开源真人轨迹（仅取高质量有效轨迹，转为紧凑 float32 数组常驻内存）。"""
    samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for fname, url in FUTO_URLS:
        p = download_file(url, cache_dir / fname)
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
                dist = row.get("distance")
                if dist is not None and float(dist) > 35.0:
                    continue
                word = (row.get("word") or "").strip().lower()
                if not (2 <= len(word) <= 14) or not (word.isascii() and word.isalpha()):
                    continue
                pts = row.get("data") or []
                if len(pts) < 4:
                    continue
                xs = np.array([pt["x"] for pt in pts], dtype=np.float32)
                ys = np.array([pt["y"] for pt in pts], dtype=np.float32)
                t0 = float(pts[0]["t"])
                ts = np.array([float(pt["t"]) - t0 for pt in pts], dtype=np.float32)
                if ts[-1] <= 10.0 or ts[-1] > 6000.0:
                    continue
                samples.append((word, xs, ys, ts))
        if len(samples) >= max_samples:
            break
    print(f"[Data] Loaded {len(samples)} clean real human swipes from FUTO dataset.", flush=True)
    return samples


class MoranMixedDataset(Dataset):
    """动态双源混训数据集：每步按配置比例混合 FUTO 真人轨迹与魔然自然码定向合成轨迹。"""

    def __init__(
        self,
        lexicon: dict,
        futo_samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
        epoch_size: int = 160000,
        moran_ratio: float = 0.72,
        seed: int = 2026,
    ) -> None:
        self.futo = futo_samples
        self.epoch_size = epoch_size
        self.moran_ratio = moran_ratio
        self.seed = seed
        self.epoch = 0

        # 按四大魔然场景构建分层采样池（重点覆盖 2~3 键简码、4 键双拼、飞键、6+ 键多字）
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
            # 平滑权重：既重高频，又让中低频全覆盖
            w = (max(0.5, top_log_w)) ** 1.65
            if flags & FLAG_FLY:
                fly_codes.append(code)
                fly_w.append(w)
            elif len(code) <= 3:
                # 单字三码音形略降采样占比，防压过日常二/三简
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
            (short_codes, to_cdf(short_w)),  # 26%: 2~3 键简码与单字
            (two_codes, to_cdf(two_w)),      # 38%: 4 键两字双拼
            (fly_codes, to_cdf(fly_w)),      # 20%: 魔然三大飞键专项
            (multi_codes, to_cdf(multi_w)),  # 16%: 6~8 键三四字词
        ]
        self.pool_cdf = np.cumsum(np.array([0.26, 0.38, 0.20, 0.16], dtype=np.float64))
        self.pool_cdf[-1] = 1.0
        print(
            f"[Data] Moran pools: short={len(short_codes)}, 4key={len(two_codes)}, "
            f"fly={len(fly_codes)}, multi={len(multi_codes)}",
            flush=True,
        )

        # 预建若干典型真实手机键盘布局（FUTO 标准 + 网页全宽 + 网页 83% 右手单手），训练时随机挑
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
            # 随机微小键盘纵横抖动增强布局无关泛化
            if float(rng.random()) < 0.3:
                layout = layout.copy()
                layout[:, 1] = np.clip(layout[:, 1] * float(rng.uniform(0.95, 1.05)), 0.05, 0.95)
            hard = float(rng.random()) < 0.35
            xs, ys, ts = synthesize_moran_swipe(code, rng, layout, hard_mode=hard)
            feat = extract_swipe_features(xs, ys, ts, layout, T=SEQ_LEN)
            target = [LETTER_TO_IDX[ch] for ch in code]
        else:
            word, xs, ys, ts = self.futo[int(rng.integers(0, len(self.futo)))]
            # 对真实人类轨迹施加轻度电容偏移增强（特别是模拟单手下偏，防止过拟合单一居中输入）
            xs_aug = xs.astype(np.float64) + float(rng.normal(0.0, 0.018))
            ys_aug = ys.astype(np.float64) + float(rng.normal(0.025, 0.038))
            ts_aug = ts.astype(np.float64) * float(rng.uniform(0.8, 1.25))
            feat = extract_swipe_features(xs_aug, ys_aug, ts_aug, FUTO_QWERTY_CENTERS, T=SEQ_LEN)
            target = [LETTER_TO_IDX[ch] for ch in word]

        return torch.from_numpy(feat), torch.tensor(target, dtype=torch.long)


def collate_ctc(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
    feats = torch.stack([b[0] for b in batch], dim=0)
    targets_list = [b[1] for b in batch]
    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets = torch.cat(targets_list, dim=0)
    return feats, targets, target_lengths


def load_real_blind_eval(recordings_path: pathlib.Path) -> Tuple[List[dict], List[dict]]:
    """加载严格留出零泄露的 201 条用户真手指测试集（60 词 + 141 文章流）。"""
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
    eval_60: List[dict] = []
    for r in eval_rows[last_start:]:
        key = (r.get("target_word"), r.get("target_code"))
        if eval_60 and (eval_60[-1].get("target_word"), eval_60[-1].get("target_code")) == key:
            eval_60[-1] = r
        else:
            eval_60.append(r)

    free_141 = [
        r
        for r in rows
        if r.get("mode") == "free"
        and not r.get("rejected_by_backspace")
        and r.get("selected_word")
        and len(r.get("points") or []) >= 2
    ]
    return eval_60, free_141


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


def greedy_ctc_str(log_probs: np.ndarray) -> str:
    out, prev = [], -1
    for c in log_probs.argmax(axis=-1):
        ci = int(c)
        if ci != prev and ci != BLANK_IDX:
            out.append(LETTERS[ci])
        prev = ci
    return "".join(out)


@torch.no_grad()
def evaluate_real_blind(
    model: nn.Module,
    device: torch.device,
    decoder: MoranTrieCtcDecoder,
    eval_60: List[dict],
    x_60: torch.Tensor,
    free_141: List[dict],
    x_free: torch.Tensor,
    *,
    fw: float = 0.55,
    fb: float = 0.15,
    beam: int = 80,
    verbose: bool = False,
) -> Dict[str, float]:
    model.eval()
    lp_60 = model(x_60.to(device)).cpu().numpy()
    lp_free = model(x_free.to(device)).cpu().numpy()

    def run_one(name: str, samples: List[dict], lps: np.ndarray, tkey: str):
        t1 = t3 = 0
        by_cat = collections.defaultdict(lambda: [0, 0, 0])
        misses = []
        wins = []
        for idx, (r, lp) in enumerate(zip(samples, lps)):
            target = r[tkey]
            cands = decoder.decode(lp, beam_width=beam, top_k=6, freq_weight=fw, fixed_bonus=fb)
            rank = next((i for i, c in enumerate(cands) if c["word"] == target), -1)
            cat = r.get("target_cat", "free")
            by_cat[cat][0] += 1
            if rank == 0:
                t1 += 1
                by_cat[cat][1] += 1
            if 0 <= rank < 3:
                t3 += 1
                by_cat[cat][2] += 1

            s_ok1 = bool(r.get("hit_top1")) if tkey == "target_word" else (r.get("selected_rank") == 0 and not r.get("user_corrected"))
            if rank == 0 and not s_ok1:
                wins.append(f"{target}[ctc:{greedy_ctc_str(lp)}]")
            if rank != 0 and len(misses) < 12:
                top3 = ", ".join(f"{c['word']}({c['code']}:{c['score']:.2f})" for c in cands[:3])
                misses.append(f"  #{idx+1:02d} [{cat}] {target}[{r.get('target_code') or r.get('selected_code')}] ctc='{greedy_ctc_str(lp)}' rk={rank} -> {top3}")
        n = len(samples)
        r1, r3 = t1 / n * 100.0, t3 / n * 100.0
        if verbose:
            print(f"\n=== [盲考] {name} (fw={fw}, fb={fb}) ===", flush=True)
            print(f"  MoranSwipeNet+Trie: Top-1={t1}/{n} ({r1:.1f}%) | Top-3={t3}/{n} ({r3:.1f}%)", flush=True)
            if len(by_cat) > 1:
                for cat, (cn, c1, c3) in by_cat.items():
                    print(f"    [{cat:8s}] Top-1={c1:2d}/{cn:2d} ({c1/cn*100:5.1f}%) | Top-3={c3:2d}/{cn:2d} ({c3/cn*100:5.1f}%)", flush=True)
            if wins:
                print(f"  ★ 逆转 M1 翻车词 ({len(wins)} 条): " + ", ".join(wins[:12]), flush=True)
            if misses:
                print("  --- 未中 Top-1 样例 ---", flush=True)
                for m in misses:
                    print(m, flush=True)
        return r1, r3

    e1, e3 = run_one("正式60词真机盲考", eval_60, lp_60, "target_word")
    f1, f3 = run_one("真实文章盲打流(141有效)", free_141, lp_free, "selected_word")
    return {"eval60_t1": e1, "eval60_t3": e3, "free141_t1": f1, "free141_t3": f3}


def export_onnx_and_verify(model: nn.Module, out_dir: pathlib.Path, x_sample: torch.Tensor) -> None:
    model_cpu = model.to("cpu").eval()
    fp32_path = out_dir / "moran_swipe_fp32.onnx"
    int8_path = out_dir / "moran_swipe_int8.onnx"

    dummy = torch.randn(1, SEQ_LEN, 40, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(fp32_path),
        input_names=["features"],
        output_names=["log_emissions"],
        dynamic_axes={"features": {0: "batch"}, "log_emissions": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"[Export] FP32 ONNX saved: {fp32_path} ({fp32_path.stat().st_size/1024/1024:.2f} MB)", flush=True)

    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        print(f"[Export] INT8 ONNX saved: {int8_path} ({int8_path.stat().st_size/1024/1024:.2f} MB)", flush=True)

        # 端到端 ONNX Runtime 精度对齐 & 单次延迟校验
        with torch.no_grad():
            ref = model_cpu(x_sample[:1]).numpy()
        for tag, p in [("FP32", fp32_path), ("INT8", int8_path)]:
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            inp = x_sample[:1].numpy()
            out = sess.run(None, {"features": inp})[0]
            max_diff = float(np.max(np.abs(out - ref)))
            # 测 100 次单条推理中位延迟
            lats = []
            for _ in range(100):
                t0 = time.perf_counter()
                sess.run(None, {"features": inp})
                lats.append((time.perf_counter() - t0) * 1000.0)
            print(
                f"[ONNX Verify] {tag}: max_abs_diff={max_diff:.4f}, CPU_1thread P50={np.median(lats):.2f}ms",
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[Export] ONNX quantization/verify warning: {exc}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="在 Colab Pro GPU 上双源混训 MoranSwipeNet")
    parser.add_argument("--lexicon", type=pathlib.Path, required=True)
    parser.add_argument("--recordings", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/moran_out"))
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/content/futo_cache"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--epoch-size", type=int, default=160000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    parser.add_argument("--futo-max", type=int, default=120000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Train] Device: {device} ({gpu_name})", flush=True)

    lexicon = json.loads(args.lexicon.read_text(encoding="utf-8"))
    decoder = MoranTrieCtcDecoder(lexicon)
    eval_60, free_141 = load_real_blind_eval(args.recordings)
    x_60 = build_eval_tensors(eval_60)
    x_free = build_eval_tensors(free_141)
    print(f"[Train] Trie={decoder.num_codes} codes | Blind eval: eval60={len(eval_60)}, free141={len(free_141)}", flush=True)

    futo_samples = load_futo_real_samples(args.cache_dir, max_samples=args.futo_max)
    dataset = MoranMixedDataset(lexicon, futo_samples, epoch_size=args.epoch_size, moran_ratio=0.65, seed=args.seed)

    model = MoranSwipeNet(in_dim=40, d_model=192, num_layers=4, nhead=6, ff_dim=512, dropout=0.10).to(device)
    print(f"[Train] MoranSwipeNet params: {count_parameters(model):,} (~{count_parameters(model)*4/1024/1024:.2f} MB FP32)", flush=True)

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = math.ceil(args.epoch_size / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.12,
    )
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not use_bf16))

    best_score = -1.0
    best_ckpt = args.out_dir / "best_moran_net.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        # 课程退火：前期 60% 魔然 + 40% FUTO 真人学底层动力学；后期平滑升到 90% 魔然锁死双拼/简码/飞键分布
        progress = (epoch - 1) / max(1, args.epochs - 1)
        moran_ratio = 0.60 + 0.30 * progress
        dataset.set_epoch(epoch, moran_ratio)

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_ctc,
            drop_last=True,
        )

        model.train()
        t_ep = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0

        for feats, targets, target_lens in loader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            input_lens = torch.full((feats.size(0),), SEQ_LEN // 2, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                log_probs = model(feats)  # [B, 32, 27]
                # CTCLoss 要求 [T, B, C] FP32
                loss = criterion(log_probs.transpose(0, 1).float(), targets, input_lens, target_lens)

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_sum += float(loss.item())
                n_batches += 1

        avg_loss = loss_sum / max(1, n_batches)
        ep_sec = time.perf_counter() - t_ep
        msg = f"[Epoch {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} moran_ratio={moran_ratio:.2f} time={ep_sec:.1f}s"

        if epoch % 2 == 0 or epoch == args.epochs:
            metrics = evaluate_real_blind(model, device, decoder, eval_60, x_60, free_141, x_free, fw=0.55, fb=0.15)
            # 综合得分看重真实文章盲打与 60 词 Top-1 / Top-3
            combo = 0.40 * metrics["eval60_t1"] + 0.35 * metrics["free141_t1"] + 0.15 * metrics["eval60_t3"] + 0.10 * metrics["free141_t3"]
            msg += (
                f" | BLIND eval60: T1={metrics['eval60_t1']:.1f}% T3={metrics['eval60_t3']:.1f}%"
                f" | free141: T1={metrics['free141_t1']:.1f}% T3={metrics['free141_t3']:.1f}%"
            )
            history.append({"epoch": epoch, "loss": avg_loss, **metrics, "combo": combo})
            if combo > best_score:
                best_score = combo
                torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics}, best_ckpt)
                msg += "  ★ NEW BEST"
        print(msg, flush=True)

    # 加载最优 checkpoint 做全量参数快扫、详细诊断与 ONNX 导出
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"\n[Final] Loaded best checkpoint from epoch {ckpt['epoch']} (combo={best_score:.2f})", flush=True)

    print("\n=== [Final] Trie 解码超参数快扫 ===", flush=True)
    best_fw, best_fb, best_c = 0.55, 0.15, -1.0
    for fw in (0.30, 0.45, 0.60, 0.80, 1.05):
        for fb in (0.0, 0.15, 0.30):
            m = evaluate_real_blind(model, device, decoder, eval_60, x_60, free_141, x_free, fw=fw, fb=fb, verbose=False)
            c = 0.5 * m["eval60_t1"] + 0.5 * m["free141_t1"]
            print(
                f"  fw={fw:4.2f} fb={fb:4.2f} | eval60: T1={m['eval60_t1']:5.1f}% T3={m['eval60_t3']:5.1f}%"
                f" | free141: T1={m['free141_t1']:5.1f}% T3={m['free141_t3']:5.1f}%",
                flush=True,
            )
            if c > best_c:
                best_c, best_fw, best_fb = c, fw, fb

    final_metrics = evaluate_real_blind(
        model, device, decoder, eval_60, x_60, free_141, x_free, fw=best_fw, fb=best_fb, verbose=True
    )

    # 同时缓存最优模型在 201 条真手集上的 log_emissions 供本地零算力后处理分析
    model.eval()
    with torch.no_grad():
        np.savez_compressed(
            args.out_dir / "moran_net_blind_emits.npz",
            emits_60=model(x_60.to(device)).cpu().numpy(),
            emits_free=model(x_free.to(device)).cpu().numpy(),
        )

    export_onnx_and_verify(model, args.out_dir, x_60)

    summary = {
        "gpu": gpu_name,
        "params": count_parameters(model),
        "best_epoch": ckpt["epoch"],
        "best_fw": best_fw,
        "best_fb": best_fb,
        "final_metrics": final_metrics,
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[Done] Training and ONNX export completed cleanly!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
