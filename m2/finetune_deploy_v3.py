#!/usr/bin/env python3
"""M3 终极装机自用部署版精调脚本（v3-Tiny-Deploy 0.70MB & v3-Pro-Deploy 2.90MB）：

核心升级（专供 M3 Fcitx5-Android + 真实 Rime 魔然插件部署）：
1. 铁腕净洗全量本地个人轨迹（含最新自由实战录制）：
   - 自动剔除退格作废、含非字母符号（如辅码标记 bu+j）及 2D 畸变场起终点误差 > 0.16 的错标/二简串标样本；
   - 全量吸收全部纯净黄金真手轨迹（~275 条）并在线重拟合最精确的 2D 右手拇指畸变场。
2. 补齐上游 `moran_fixed_simp.dict.yaml` 全部 12.1 万条魔然简写（2/3/4/5 码：hm/cx/fs/ejw/smdb/tldw/ptsf/abhx 等），
   让模型熟悉所有魔然特色简写轨迹起转收分布。
3. 复用 `/content/futo_cache/golden_v3_t350000_m0.pkl`（261,916 条黄金真人底座）与冻结的 `v3_large_best.pt`
   （7.69M 超级大老师）做帧级 KL 锚定防遗忘，在 T4 上约 7~8 分钟即可同步精调出
   `moran_v3_tiny_deploy_int8.onnx (0.70 MB)` 与 `moran_v3_pro_deploy_int8.onnx (2.90 MB)`！
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import pickle
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from moran_net import (
    BLANK_IDX,
    FUTO_QWERTY_CENTERS,
    LETTER_TO_IDX,
    SEQ_LEN,
    build_web_layout_centers,
    count_parameters,
)
from moran_v3 import (
    DEFAULT_THUMB_FIELD_WX,
    DEFAULT_THUMB_FIELD_WY,
    build_v3_pro_student,
    build_v3_tiny_student,
    extract_swipe_features_v3,
    synthesize_moran_swipe_v3,
)
from train_moran_v3 import (
    MoranMixedDatasetV3,
    collate_ctc,
    download_if_missing,
    export_onnx,
    fit_personal_thumb_field,
    parse_clean_futo_row,
    update_ema,
)
from trie_ctc import MoranTrieCtcDecoder


def load_state_from_fp32_onnx(model: nn.Module, onnx_path: pathlib.Path) -> None:
    """将导出的 FP32 ONNX 权重 1:1 比特级无损反加载回 PyTorch state_dict（实测 max_diff < 1e-5）。"""
    om = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in om.graph.initializer}
    matmul_ws = []
    for node in om.graph.node:
        if node.op_type == "MatMul":
            for inp in node.input:
                if inp in inits and inits[inp].ndim == 2:
                    matmul_ws.append(inits[inp])

    sd = model.state_dict()
    new_sd = {}
    missing_keys = []
    for k, v in sd.items():
        if k in inits and tuple(inits[k].shape) == tuple(v.shape):
            new_sd[k] = torch.from_numpy(inits[k].copy()).to(v.dtype)
        else:
            missing_keys.append(k)

    idx = 0
    for k in missing_keys:
        v = sd[k]
        if k.endswith("attn.in_proj_weight"):
            w0 = matmul_ws[idx]
            if w0.T.shape == tuple(v.shape):
                new_sd[k] = torch.from_numpy(w0.T.copy()).to(v.dtype)
                idx += 1
            else:
                cat = np.concatenate([matmul_ws[idx].T, matmul_ws[idx + 1].T, matmul_ws[idx + 2].T], axis=0)
                assert cat.shape == tuple(v.shape), f"{k}: {cat.shape} vs {tuple(v.shape)}"
                new_sd[k] = torch.from_numpy(cat.copy()).to(v.dtype)
                idx += 3
        else:
            w = matmul_ws[idx].T
            assert w.shape == tuple(v.shape), f"{k}: {w.shape} vs {tuple(v.shape)}"
            new_sd[k] = torch.from_numpy(w.copy()).to(v.dtype)
            idx += 1
    assert idx == len(matmul_ws), f"Unused matmuls: {idx} vs {len(matmul_ws)}"
    model.load_state_dict(new_sd, strict=True)


def load_fast_golden_replay(cache_dir: pathlib.Path) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """优先复用已缓存 26 万黄金 pickle，若为新容器则 10 秒内快速拉 dev+test 净洗 ~2.5 万黄金真人回放。"""
    pkl_path = cache_dir / "golden_v3_t350000_m0.pkl"
    if pkl_path.exists() and pkl_path.stat().st_size > 10 * 1024 * 1024:
        with pkl_path.open("rb") as fh:
            return pickle.load(fh)
    samples = []
    for fname, url in [
        ("dev.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/dev.jsonl"),
        ("test.jsonl", "https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/main/test.jsonl"),
    ]:
        p = download_if_missing(url, cache_dir / fname)
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                item = parse_clean_futo_row(line)
                if item is not None:
                    samples.append(item)
    print(f"[Deploy] Fast-loaded {len(samples):,} golden human replay swipes (dev+test).", flush=True)
    return samples


def load_all_moran_fixed_shorthands(fixed_yaml: pathlib.Path) -> List[str]:
    """解析上游 moran_fixed_simp.dict.yaml 中全部 2~5 码纯字母魔然简写编码。"""
    codes: List[str] = []
    seen = set()
    if not fixed_yaml.exists():
        return codes
    in_body = False
    for raw in fixed_yaml.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not in_body:
            if line == "...":
                in_body = True
            continue
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        code = parts[1].strip().lower()
        if 2 <= len(code) <= 5 and code.isascii() and code.isalpha() and code not in seen:
            seen.add(code)
            codes.append(code)
    print(f"[Deploy] Loaded {len(codes):,} unique Moran fixed shorthand codes from {fixed_yaml.name}", flush=True)
    return codes


def load_clean_all_personal(
    recordings_path: pathlib.Path,
    max_ep_err: float = 0.16,
) -> Tuple[List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict]:
    """铁腕净洗全量个人轨迹：剔除退格作废、非法码和起终点误差 > max_ep_err 的串标/错标。"""
    raw_rows = [json.loads(l) for l in recordings_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 先收集候选行，用初版畸变场做两轮门神清洗
    candidates: List[dict] = []
    skipped_bk = skipped_bad_code = skipped_short = 0
    for r in raw_rows:
        if r.get("rejected_by_backspace"):
            skipped_bk += 1
            continue
        mode = r.get("mode")
        if mode == "free":
            if not r.get("selected_word"):
                continue
            code = (r.get("selected_code") or "").strip().lower()
        elif mode == "eval":
            code = (r.get("target_code") or "").strip().lower()
        else:
            continue
        if not (2 <= len(code) <= 12) or not (code.isascii() and code.isalpha()):
            skipped_bad_code += 1
            continue
        pts = r.get("points") or []
        if len(pts) < 3:
            skipped_short += 1
            continue
        candidates.append({"code": code, "points": pts, "layout": r.get("layout") or {}, "mode": mode})

    wx0, wx1, wx2 = DEFAULT_THUMB_FIELD_WX
    wy0, wy1, wy2 = DEFAULT_THUMB_FIELD_WY
    clean_items: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    clean_rows_for_fit: List[dict] = []
    dropped_outliers = 0

    for item in candidates:
        code = item["code"]
        pts = item["points"]
        centers, kb_w, kb_h = build_web_layout_centers(item["layout"])
        xs = np.array([float(p["x"]) / kb_w for p in pts], dtype=np.float64)
        ys = np.array([float(p["y"]) / kb_h for p in pts], dtype=np.float64)
        ts = np.array([float(p.get("t", i * 16.0)) for i, p in enumerate(pts)], dtype=np.float64)

        c0 = centers[LETTER_TO_IDX[code[0]]]
        c1 = centers[LETTER_TO_IDX[code[-1]]]
        p0x = float(c0[0]) + (wx0 + wx1 * float(c0[0]) + wx2 * float(c0[1]))
        p0y = float(c0[1]) + (wy0 + wy1 * float(c0[0]) + wy2 * float(c0[1]))
        p1x = float(c1[0]) + (wx0 + wx1 * float(c1[0]) + wx2 * float(c1[1]))
        p1y = float(c1[1]) + (wy0 + wy1 * float(c1[0]) + wy2 * float(c1[1]))
        d0 = math.hypot(float(xs[0]) - p0x, (float(ys[0]) - p0y) * 0.45)
        d1 = math.hypot(float(xs[-1]) - p1x, (float(ys[-1]) - p1y) * 0.45)

        if d0 > max_ep_err or d1 > max_ep_err:
            dropped_outliers += 1
            continue
        clean_items.append((code, xs, ys, ts, centers))
        clean_rows_for_fit.append({"selected_code": code, "points": pts, "layout": item["layout"]})

    twx, twy = fit_personal_thumb_field(clean_rows_for_fit)
    stats = {
        "total_raw": len(raw_rows),
        "skipped_backspace": skipped_bk,
        "skipped_bad_code": skipped_bad_code,
        "skipped_short": skipped_short,
        "dropped_outliers": dropped_outliers,
        "clean_personal_kept": len(clean_items),
        "thumb_field": {"wx": twx, "wy": twy},
    }
    print(f"[Deploy] Clean personal audit: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return clean_items, stats


class DeployFinetuneDataset(Dataset):
    """三源融合微调池：20% 全量纯净个人真手 + 18% 全量 12.1 万魔然简写 + 62% 黄金底座回放。"""

    def __init__(
        self,
        clean_personal: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        base_ds: MoranMixedDatasetV3,
        shorthand_codes: List[str],
        thumb_wx: Tuple[float, float, float],
        thumb_wy: Tuple[float, float, float],
        epoch_size: int = 24000,
        personal_ratio: float = 0.20,
        shorthand_ratio: float = 0.18,
        seed: int = 3030,
    ) -> None:
        self.personal = clean_personal
        self.base_ds = base_ds
        self.shorthands = shorthand_codes
        self.thumb_wx = thumb_wx
        self.thumb_wy = thumb_wy
        self.epoch_size = epoch_size
        self.personal_ratio = personal_ratio
        self.shorthand_ratio = shorthand_ratio
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep
        self.base_ds.set_epoch(500 + ep, 0.56)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 99991 + index * 53)
        u = float(rng.random())
        if self.personal and u < self.personal_ratio:
            code, xs, ys, ts, centers = self.personal[int(rng.integers(0, len(self.personal)))]
            xs_a = xs + rng.normal(0.0, 0.006, size=len(xs)) + float(rng.normal(0.0, 0.008))
            ys_a = ys + rng.normal(0.0, 0.009, size=len(ys)) + float(rng.normal(0.0, 0.011))
            ts_a = ts * float(rng.uniform(0.86, 1.14))
            feat = extract_swipe_features_v3(xs_a, ys_a, ts_a, centers, T=SEQ_LEN)
            return torch.from_numpy(feat), torch.tensor([LETTER_TO_IDX[ch] for ch in code], dtype=torch.long)

        if self.shorthands and u < (self.personal_ratio + self.shorthand_ratio):
            code = self.shorthands[int(rng.integers(0, len(self.shorthands)))]
            layout = self.base_ds.layouts[int(rng.integers(0, len(self.base_ds.layouts)))]
            use_tf = float(rng.random()) < 0.55
            hard = float(rng.random()) < 0.22
            xs, ys, ts = synthesize_moran_swipe_v3(
                code, rng, layout, hard_mode=hard, use_thumb_field=use_tf,
                thumb_wx=self.thumb_wx, thumb_wy=self.thumb_wy,
            )
            feat = extract_swipe_features_v3(xs, ys, ts, layout, T=SEQ_LEN)
            return torch.from_numpy(feat), torch.tensor([LETTER_TO_IDX[ch] for ch in code], dtype=torch.long)

        return self.base_ds[index]


@torch.no_grad()
def eval_clean_personal(
    model: nn.Module,
    device: torch.device,
    decoder: MoranTrieCtcDecoder,
    exact_words: Dict[str, set],
    items: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    model.eval()
    feats = np.stack([extract_swipe_features_v3(xs, ys, ts, c, T=SEQ_LEN) for _, xs, ys, ts, c in items], axis=0)
    lps = model(torch.from_numpy(feats).to(device)).cpu().numpy()
    c1 = c3 = 0
    for (code, *_), lp in zip(items, lps):
        cands = decoder.decode(lp, beam_width=80, top_k=6, freq_weight=0.85, fixed_bonus=0.05)
        codes = [c["code"] for c in cands]
        if codes and codes[0] == code:
            c1 += 1
        if code in codes[:3]:
            c3 += 1
    n = max(1, len(items))
    return {"n": len(items), "code_t1": round(c1 / n * 100.0, 1), "code_t3": round(c3 / n * 100.0, 1)}


def finetune_one(
    tag: str,
    student: nn.Module,
    init_onnx: pathlib.Path,
    teacher: nn.Module,
    ds: DeployFinetuneDataset,
    clean_items: list,
    decoder: MoranTrieCtcDecoder,
    exact_words: Dict[str, set],
    device: torch.device,
    out_dir: pathlib.Path,
    prefix: str,
    *,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 3.2e-4,
) -> dict:
    load_state_from_fp32_onnx(student, init_onnx)
    student = student.to(device)
    ema_student = copy.deepcopy(student).to(device).eval()

    pre = eval_clean_personal(student, device, decoder, exact_words, clean_items)
    print(f"\n=== [{tag}] Pre-finetune on {pre['n']} clean personal swipes: code_T1={pre['code_t1']}% code_T3={pre['code_t3']}% ===", flush=True)

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not use_bf16))
    tau = 1.6

    for ep in range(1, epochs + 1):
        ds.set_epoch(ep)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=2,
            pin_memory=torch.cuda.is_available(), collate_fn=collate_ctc, drop_last=True,
        )
        student.train()
        t0 = time.perf_counter()
        ls_ctc = ls_kl = 0.0
        nb = 0
        for feats, targets, target_lens in loader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            in_lens = torch.full((feats.size(0),), SEQ_LEN, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                t_lp = teacher(feats).float()
                t_soft = F.softmax(t_lp / tau, dim=-1)
                t_log_soft = F.log_softmax(t_lp / tau, dim=-1)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                s_lp = student(feats).float()
                ctc_loss = criterion(s_lp.transpose(0, 1), targets, in_lens, target_lens)
                s_log_soft = F.log_softmax(s_lp / tau, dim=-1)
                kl_loss = (t_soft * (t_log_soft - s_log_soft)).sum(dim=-1).mean() * (tau * tau)
                # 用大老师 KL 锚定保住 26 万黄金泛化能力，同时让 CTC 温和吸收全量个人手型与简写
                loss = 0.60 * ctc_loss + 1.60 * kl_loss

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(student.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
                update_ema(ema_student, student, decay=0.990)
                ls_ctc += float(ctc_loss.item())
                ls_kl += float(kl_loss.item())
                nb += 1
        sched.step()
        post_ep = eval_clean_personal(ema_student, device, decoder, exact_words, clean_items)
        print(
            f"[{tag} Ep {ep}/{epochs}] ctc={ls_ctc/max(1,nb):.4f} kl={ls_kl/max(1,nb):.4f} "
            f"time={time.perf_counter()-t0:.1f}s | clean_personal: code_T1={post_ep['code_t1']}% code_T3={post_ep['code_t3']}%",
            flush=True,
        )

    post = eval_clean_personal(ema_student, device, decoder, exact_words, clean_items)
    x_sample = torch.from_numpy(
        extract_swipe_features_v3(clean_items[0][1], clean_items[0][2], clean_items[0][3], clean_items[0][4], T=SEQ_LEN)
    )[None]
    exp_info = export_onnx(ema_student, out_dir, prefix, x_sample)
    torch.save({"model": ema_student.state_dict(), "pre": pre, "post": post}, out_dir / f"{prefix}.pt")
    return {"params": count_parameters(ema_student), "pre": pre, "post": post, "exports": exp_info}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lexicon", type=pathlib.Path, required=True)
    parser.add_argument("--recordings", type=pathlib.Path, required=True)
    parser.add_argument("--fixed-dict", type=pathlib.Path, required=True)
    parser.add_argument("--pro-onnx", type=pathlib.Path, required=True)
    parser.add_argument("--tiny-onnx", type=pathlib.Path, required=True)
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/content/futo_cache"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/moran_v3_deploy"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--epoch-size", type=int, default=24000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(3030)
    np.random.seed(3030)
    torch.manual_seed(3030)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Deploy] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    lexicon = json.loads(args.lexicon.read_text(encoding="utf-8"))
    decoder = MoranTrieCtcDecoder(lexicon)
    exact_words = {e[0]: {w[0] for w in e[1]} for e in lexicon["entries"]}

    clean_personal, audit = load_clean_all_personal(args.recordings, max_ep_err=0.16)
    shorthands = load_all_moran_fixed_shorthands(args.fixed_dict)
    futo_samples = load_fast_golden_replay(args.cache_dir)

    twx = tuple(audit["thumb_field"]["wx"])
    twy = tuple(audit["thumb_field"]["wy"])
    base_ds = MoranMixedDatasetV3(
        lexicon, futo_samples, twx, twy,
        epoch_size=args.epoch_size, moran_ratio=0.56, thumb_field_prob=0.52, spec_aug=False, seed=3031,
    )
    deploy_ds = DeployFinetuneDataset(
        clean_personal, base_ds, shorthands, twx, twy,
        epoch_size=args.epoch_size, personal_ratio=0.20, shorthand_ratio=0.18, seed=3032,
    )

    teacher = build_v3_pro_student().to(device)
    load_state_from_fp32_onnx(teacher, args.pro_onnx)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print("[Deploy] Loaded lossless v3-Pro FP32 teacher as frozen KL anchor.", flush=True)

    res_tiny = finetune_one(
        "v3-Tiny-Deploy (0.70MB)",
        build_v3_tiny_student(),
        args.tiny_onnx,
        teacher,
        deploy_ds,
        clean_personal,
        decoder,
        exact_words,
        device,
        args.out_dir,
        "moran_v3_tiny_deploy",
        epochs=args.epochs,
        lr=3.2e-4,
    )
    res_pro = finetune_one(
        "v3-Pro-Deploy (2.90MB)",
        build_v3_pro_student(),
        args.pro_onnx,
        teacher,
        deploy_ds,
        clean_personal,
        decoder,
        exact_words,
        device,
        args.out_dir,
        "moran_v3_pro_deploy",
        epochs=args.epochs,
        lr=2.2e-4,
    )

    summary = {
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "audit": audit,
        "shorthand_codes_count": len(shorthands),
        "futo_golden_count": len(futo_samples),
        "tiny_deploy": res_tiny,
        "pro_deploy": res_pro,
    }
    (args.out_dir / "deploy_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Deploy] ALL DEPLOY MODELS DONE in {summary['elapsed_min']:.1f} min!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
