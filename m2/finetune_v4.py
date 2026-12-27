#!/usr/bin/env python3
"""M4-B 滑行模型二轮精调管线（零套娃：永远从冰封无损 FP32 底座重炼）。

核心原则：
1. 起点严格为冰封无损蒸馏底座 `models/v3/moran_v3_tiny_fp32.onnx`（绝不拿已微调权重套娃）。
2. 锚定老师为本地冻结的无损 `models/v3/moran_v3_pro_fp32.onnx`（2.73M 纯净底座），通过帧级温度软 KL
   守住 26 万 FUTO 真人泛化底座，彻底防灾难性遗忘。
3. 三源数据混合：
   - 32% 个人全量洗净训练池（`data/recordings/cleaned_v4/personal_train_v4.jsonl`，1,088 条真手，按错题/困难样本加权采样）；
   - 22% 全量 95,114 条魔然 2~5 码简写生物力学合成（45% 最新主力窄宽畸变场 + 25% 83% 真机畸变场 + 30% 中性通用手）；
   - 46% 全词库高频 2/3/4 字双拼词生物力学合成（同比例多宽多手势混合，防偏科与共线吞键）。
4. 每轮在严格按会话组隔离的 20% 固定盲测集（224 条）+ 195 条历史自由流旧基准上同口径校验，择优导出
   `models/v4/moran_v4_tiny_deploy_{fp32,int8}.onnx`，并在盲测集上完成 `short4_penalty` 扫描。
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import pathlib
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
M2_DIR = ROOT_DIR / "m2"
M3_DIR = ROOT_DIR / "m3"
for _d in (str(M2_DIR), str(M3_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from build_trie_v3 import BinaryMoranTrieDecoder, collect_moran_codes
from finetune_deploy_v3 import load_all_moran_fixed_shorthands, load_state_from_fp32_onnx
from moran_net import BLANK_IDX, FUTO_QWERTY_CENTERS, LETTER_TO_IDX, SEQ_LEN, count_parameters
from moran_v3 import build_v3_pro_student, build_v3_tiny_student, extract_swipe_features_v3, synthesize_moran_swipe_v3
from train_moran_v3 import export_onnx, update_ema


def load_jsonl(path: pathlib.Path) -> List[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"数据文件不存在: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_weighted_vocab(upstream_dir: pathlib.Path, max_codes: int = 45000) -> Tuple[List[str], np.ndarray]:
    """从上游只读魔然词库提取高频常规滑行码及平滑抽样概率分布。"""
    records, _ = collect_moran_codes(upstream_dir)
    scored: List[Tuple[float, str]] = []
    for code, rec in records.items():
        if 2 <= len(code) <= 8:
            scored.append((max(1.0, float(rec.top_weight)), code))
    scored.sort(key=lambda x: x[0], reverse=True)
    scored = scored[:max_codes]
    codes = [c for _, c in scored]
    ws = np.array([math.log1p(w) ** 1.35 for w, _ in scored], dtype=np.float64)
    ws /= ws.sum()
    return codes, ws


def collate_v4(batch: List[Tuple[torch.Tensor, torch.Tensor, int]]):
    feats = torch.stack([b[0] for b in batch], dim=0)
    target_lens = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    targets = torch.cat([b[1] for b in batch], dim=0)
    is_personal = torch.tensor([b[2] for b in batch], dtype=torch.bool)
    return feats, targets, target_lens, is_personal


def invert_thumb_field_points(
    xs: np.ndarray,
    ys: np.ndarray,
    wx: Tuple[float, float, float],
    wy: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """用 2x2 线性求逆将带单手畸变偏移的轨迹精确归零到中立键心坐标系（保留 100% 真人速度与拐角动力学）。"""
    a11 = 1.0 + float(wx[1])
    a12 = float(wx[2])
    a21 = float(wy[1])
    a22 = 1.0 + float(wy[2])
    det = a11 * a22 - a12 * a21
    if abs(det) < 1e-6:
        return xs.copy(), ys.copy()
    rhs_x = xs - float(wx[0])
    rhs_y = ys - float(wy[0])
    nx = (a22 * rhs_x - a12 * rhs_y) / det
    ny = (-a21 * rhs_x + a11 * rhs_y) / det
    return nx, ny


def mirror_thumb_field_x(
    wx: Tuple[float, float, float],
    wy: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """将右手 2D 畸变场沿 x = 0.5 精确镜像为左手单手畸变场。"""
    lwx = (-(wx[0] + wx[1]), wx[1], -wx[2])
    lwy = (wy[0] + wy[1], -wy[1], wy[2])
    return lwx, lwy


def apply_scaled_thumb_field(
    xs: np.ndarray,
    ys: np.ndarray,
    wx: Tuple[float, float, float],
    wy: Tuple[float, float, float],
    scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """按比例向中立轨迹叠加左/右手单手空间畸变场，模拟不同手掌大小与键盘宽度。"""
    dx = scale * (wx[0] + wx[1] * xs + wx[2] * ys)
    dy = scale * (wy[0] + wy[1] * xs + wy[2] * ys)
    return xs + dx, ys + dy


class FinetuneV4Dataset(Dataset):
    """三源融合精调池：个人真手困难加权 + 全量魔然简写 + 全词库多宽多手势生物力学合成（支持公版逆畸变去偏模式）。"""

    def __init__(
        self,
        personal_items: Sequence[dict],
        shorthand_codes: Sequence[str],
        vocab_codes: Sequence[str],
        vocab_probs: np.ndarray,
        field_dominant: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        field_secondary: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        device_key_centers: Sequence[np.ndarray],
        *,
        epoch_size: int = 6400,
        personal_ratio: float = 0.34,
        shorthand_ratio: float = 0.22,
        public_debiased: bool = False,
        fields_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] | None = None,
        old_field: Tuple[Tuple[float, float, float], Tuple[float, float, float]] | None = None,
        seed: int = 20261209,
    ) -> None:
        self.personal: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.public_debiased = public_debiased
        self.field_dom = field_dominant
        self.field_sec = field_secondary
        self.field_left = mirror_thumb_field_x(field_dominant[0], field_dominant[1])
        self.field_left_sec = mirror_thumb_field_x(field_secondary[0], field_secondary[1])
        p_weights: List[float] = []
        for it in personal_items:
            pts = it["points"]
            xs = np.array([float(p[0]) for p in pts], dtype=np.float64)
            ys = np.array([float(p[1]) for p in pts], dtype=np.float64)
            ts = np.array([float(p[2]) for p in pts], dtype=np.float64)
            kc = np.asarray(it["key_centers"], dtype=np.float64)
            if public_debiased:
                # 逆畸变场几何归零：剥离个人右手单手偏移，100% 保留真人双拼节律与折返动力学
                wp = int((it.get("layout") or {}).get("wp", 0))
                if it.get("source") != "device_telemetry" and old_field is not None:
                    fwx, fwy = old_field
                elif fields_by_wp and wp in fields_by_wp:
                    fwx, fwy = fields_by_wp[wp]
                else:
                    fwx, fwy = field_dominant
                xs, ys = invert_thumb_field_points(xs, ys, fwx, fwy)
            self.personal.append((it["code"], xs, ys, ts, kc))
            w = float(it.get("sample_weight", 1.0))
            if not public_debiased and int((it.get("layout") or {}).get("wp", 0)) == 77:
                w *= 1.25
            p_weights.append(w)

        pw = np.asarray(p_weights, dtype=np.float64)
        self.personal_cdf = np.cumsum(pw / pw.sum())
        self.shorthands = list(shorthand_codes)
        self.vocab_codes = list(vocab_codes)
        self.vocab_cdf = np.cumsum(vocab_probs / vocab_probs.sum())
        self.layouts = [FUTO_QWERTY_CENTERS.copy(), *[kc.copy() for kc in device_key_centers]]
        self.epoch_size = epoch_size
        self.personal_ratio = personal_ratio
        self.shorthand_ratio = shorthand_ratio
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return self.epoch_size

    def _pick_field_and_layout(
        self, rng: np.random.Generator
    ) -> Tuple[np.ndarray, bool, Tuple[float, float, float], Tuple[float, float, float]]:
        layout = self.layouts[int(rng.integers(0, len(self.layouts)))]
        p = float(rng.random())
        if self.public_debiased:
            # 公版全姿势对称分布：50% 纯零偏置中性 + 25% 左手镜像单手 + 25% 右手单手（随机力度模拟多宽多手掌）
            if p < 0.50:
                return layout, False, self.field_dom[0], self.field_dom[1]
            scale = float(rng.uniform(0.55, 1.10))
            use_sec = float(rng.random()) < 0.35
            if p < 0.75:
                base_wx, base_wy = self.field_left_sec if use_sec else self.field_left
            else:
                base_wx, base_wy = self.field_sec if use_sec else self.field_dom
            swx = (base_wx[0] * scale, base_wx[1] * scale, base_wx[2] * scale)
            swy = (base_wy[0] * scale, base_wy[1] * scale, base_wy[2] * scale)
            return layout, True, swx, swy
        # 个人精调模式：45% 最新主力窄宽畸变场 + 25% 次要真机畸变场 + 30% 中性通用手势
        if p < 0.45:
            return layout, True, self.field_dom[0], self.field_dom[1]
        if p < 0.70:
            return layout, True, self.field_sec[0], self.field_sec[1]
        return layout, False, self.field_dom[0], self.field_dom[1]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + index * 37)
        u = float(rng.random())

        if self.personal and u < self.personal_ratio:
            idx = int(np.searchsorted(self.personal_cdf, float(rng.random()), side="right"))
            idx = min(idx, len(self.personal) - 1)
            code, xs, ys, ts, centers = self.personal[idx]
            xs_base, ys_base = xs, ys
            if self.public_debiased:
                # 对归零后的真人双拼轨迹按 50% 中性 / 25% 左手 / 25% 右手对称增强
                pose = float(rng.random())
                if pose >= 0.50:
                    scale = float(rng.uniform(0.50, 1.05))
                    if pose < 0.75:
                        xs_base, ys_base = apply_scaled_thumb_field(xs, ys, self.field_left[0], self.field_left[1], scale)
                    else:
                        xs_base, ys_base = apply_scaled_thumb_field(xs, ys, self.field_dom[0], self.field_dom[1], scale)
            xs_a = xs_base + rng.normal(0.0, 0.004, size=len(xs)) + float(rng.normal(0.0, 0.005))
            ys_a = ys_base + rng.normal(0.0, 0.006, size=len(ys)) + float(rng.normal(0.0, 0.007))
            ts_a = ts * float(rng.uniform(0.90, 1.10))
            feat = extract_swipe_features_v3(xs_a, ys_a, ts_a, centers, T=SEQ_LEN)
            return torch.from_numpy(feat), torch.tensor([LETTER_TO_IDX[ch] for ch in code], dtype=torch.long), 1

        if self.shorthands and u < (self.personal_ratio + self.shorthand_ratio):
            code = self.shorthands[int(rng.integers(0, len(self.shorthands)))]
        else:
            v_idx = int(np.searchsorted(self.vocab_cdf, float(rng.random()), side="right"))
            v_idx = min(v_idx, len(self.vocab_codes) - 1)
            code = self.vocab_codes[v_idx]

        layout, use_tf, wx, wy = self._pick_field_and_layout(rng)
        hard = float(rng.random()) < 0.25
        xs, ys, ts = synthesize_moran_swipe_v3(
            code, rng, layout, hard_mode=hard, use_thumb_field=use_tf, thumb_wx=wx, thumb_wy=wy
        )
        feat = extract_swipe_features_v3(xs, ys, ts, layout, T=SEQ_LEN)
        return torch.from_numpy(feat), torch.tensor([LETTER_TO_IDX[ch] for ch in code], dtype=torch.long), 0


@torch.no_grad()
def evaluate_pytorch_on_trie(
    model: nn.Module,
    samples: Sequence[dict],
    trie: BinaryMoranTrieDecoder,
    device: torch.device,
    *,
    thumb_field: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    short4_penalty: float = 0.35,
    enable_open_syllable: bool = True,
    beam_width: int = 80,
    batch_size: int = 128,
) -> dict:
    """用 PyTorch 模型 + 二进制前缀树在固定测试集上同口径评测 Top-1 / Top-3 / Top-5。"""
    model.eval()
    if not samples:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0}

    feats = [
        extract_swipe_features_v3(
            np.array([float(p[0]) for p in s["points"]], dtype=np.float64),
            np.array([float(p[1]) for p in s["points"]], dtype=np.float64),
            np.array([float(p[2]) for p in s["points"]], dtype=np.float64),
            np.asarray(s["key_centers"], dtype=np.float64),
            T=SEQ_LEN,
        )
        for s in samples
    ]
    emits_chunks = []
    for i in range(0, len(feats), batch_size):
        x = torch.from_numpy(np.stack(feats[i : i + batch_size], axis=0)).to(device)
        emits_chunks.append(model(x).cpu().numpy())
    emits = np.concatenate(emits_chunks, axis=0)

    old_wx, old_wy = trie.thumb_wx, trie.thumb_wy
    trie.thumb_wx, trie.thumb_wy = thumb_field
    t1 = t3 = t5 = 0
    by_wp = collections.defaultdict(lambda: [0, 0, 0, 0])
    try:
        for s, em in zip(samples, emits):
            pts = s["points"]
            kc = np.asarray(s["key_centers"], dtype=np.float64)
            cands = trie.decode(
                em,
                start_xy=(float(pts[0][0]), float(pts[0][1])),
                end_xy=(float(pts[-1][0]), float(pts[-1][1])),
                key_centers=kc,
                beam_width=beam_width,
                top_k=5,
                short4_penalty=short4_penalty,
                enable_open_syllable=enable_open_syllable,
            )
            codes = [c["code"] for c in cands]
            gt = s["code"]
            h1 = int(len(codes) > 0 and codes[0] == gt)
            h3 = int(gt in codes[:3])
            h5 = int(gt in codes[:5])
            t1 += h1
            t3 += h3
            t5 += h5
            wp = str((s.get("layout") or {}).get("wp", "unknown"))
            st = by_wp[wp]
            st[0] += 1
            st[1] += h1
            st[2] += h3
            st[3] += h5
    finally:
        trie.thumb_wx, trie.thumb_wy = old_wx, old_wy

    n = len(samples)
    return {
        "n": n,
        "top1": round(t1 / n, 4),
        "top3": round(t3 / n, 4),
        "top5": round(t5 / n, 4),
        "by_wp": {
            k: {
                "n": v[0],
                "top1": round(v[1] / v[0], 4),
                "top3": round(v[2] / v[0], 4),
                "top5": round(v[3] / v[0], 4),
            }
            for k, v in sorted(by_wp.items())
            if v[0] > 0
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M4-B 零套娃滑行模型二轮精调（CPU/GPU 通用）")
    parser.add_argument("--cleaned-dir", type=pathlib.Path, default=ROOT_DIR / "data" / "recordings" / "cleaned_v4")
    parser.add_argument("--upstream", type=pathlib.Path, default=ROOT_DIR / "data" / "upstream")
    parser.add_argument("--trie", type=pathlib.Path, default=ROOT_DIR / "m3" / "assets" / "moran_trie.bin")
    parser.add_argument("--arch", choices=("tiny", "pro"), default="tiny", help="学生模型架构：tiny (531K) 或 pro (2.73M)")
    parser.add_argument("--tiny-base-onnx", type=pathlib.Path, default=ROOT_DIR / "models" / "v3" / "moran_v3_tiny_fp32.onnx")
    parser.add_argument("--pro-base-onnx", type=pathlib.Path, default=ROOT_DIR / "models" / "v3" / "moran_v3_pro_fp32.onnx")
    parser.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "models" / "v4")
    parser.add_argument("--out-prefix", type=str, default=None, help="导出文件前缀，默认随架构与目录自动命名")
    parser.add_argument("--legacy-blind", type=pathlib.Path, default=None, help="可选：额外同口径监控旧盲测集（如 v4 224 条）")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--epoch-size", type=int, default=6400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--personal-ratio", type=float, default=0.34)
    parser.add_argument("--personal-ctc-weight", type=float, default=0.90)
    parser.add_argument("--personal-kl-weight", type=float, default=0.65)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--short4-penalty", type=float, default=0.35)
    parser.add_argument("--skip-short4-sweep", action="store_true")
    parser.add_argument(
        "--public-debiased",
        action="store_true",
        help="公版逆畸变去偏模式：剥离个人右手偏移并做 50% 中性 / 25% 左手 / 25% 右手全姿势对称训练与四维均衡选优",
    )
    parser.add_argument("--eval-beam-width", type=int, default=48, help="训练中间轮次监控束宽（最终导出仍用完整 80 束宽评测）")
    parser.add_argument("--eval-max-samples", type=int, default=0, help="训练中间轮次盲测采样上限（0 表示全量；最终导出始终全量评测）")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 并发进程数（Linux GPU 推荐 2）")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    out_prefix = args.out_prefix or f"moran_v4_{args.arch}_deploy"

    t_all = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() and args.threads > 0:
        torch.set_num_threads(args.threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Finetune/{args.arch}] Device={device}, threads={torch.get_num_threads()}, prefix={out_prefix}", flush=True)

    report = json.loads((args.cleaned_dir / "clean_report_v4.json").read_text(encoding="utf-8"))
    train_items = load_jsonl(args.cleaned_dir / "personal_train_v4.jsonl")
    blind_items = load_jsonl(args.cleaned_dir / "personal_blind_test_v4.jsonl")
    legacy_blind_items = load_jsonl(args.legacy_blind) if (args.legacy_blind and args.legacy_blind.is_file()) else []
    legacy_free_items = [it for it in train_items if it.get("source") == "legacy_web_free"]

    dom_wp = int(report["dominant_wp"])
    f_dom_d = report["thumb_fields_by_wp"][f"wp_{dom_wp}"]
    field_dom = (tuple(f_dom_d["wx"]), tuple(f_dom_d["wy"]))
    sec_key = "wp_83" if "wp_83" in report["thumb_fields_by_wp"] else f"wp_{dom_wp}"
    f_sec_d = report["thumb_fields_by_wp"][sec_key]
    field_sec = (tuple(f_sec_d["wx"]), tuple(f_sec_d["wy"]))
    old_field_d = report["old_deploy_thumb_field"]
    field_old = (tuple(old_field_d["wx"]), tuple(old_field_d["wy"]))
    fields_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}
    for k, v in report["thumb_fields_by_wp"].items():
        if k.startswith("wp_"):
            try:
                fields_by_wp[int(k[3:])] = (tuple(v["wx"]), tuple(v["wy"]))
            except Exception:
                pass
    neutral_field = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    # 收集真实手机端键心布局样本（用于多宽合成）
    seen_wp = set()
    device_kcs: List[np.ndarray] = []
    for it in train_items:
        if it.get("source") != "device_telemetry":
            continue
        wp = int((it.get("layout") or {}).get("wp", 0))
        if wp not in seen_wp:
            seen_wp.add(wp)
            device_kcs.append(np.asarray(it["key_centers"], dtype=np.float64))

    shorthands = load_all_moran_fixed_shorthands(args.upstream / "moran_fixed_simp.dict.yaml")
    vocab_codes, vocab_probs = build_weighted_vocab(args.upstream)
    trie = BinaryMoranTrieDecoder(args.trie)

    ds = FinetuneV4Dataset(
        train_items,
        shorthands,
        vocab_codes,
        vocab_probs,
        field_dom,
        field_sec,
        device_kcs,
        epoch_size=args.epoch_size,
        personal_ratio=args.personal_ratio,
        public_debiased=args.public_debiased,
        fields_by_wp=fields_by_wp,
        old_field=field_old,
        seed=args.seed,
    )

    # 公版去偏模式下构造固定快速均衡监控集（中性双手 + 左手镜像 + 右手 + 去偏真手，每轮仅耗时 ~25s 且严防任何偏科）
    eval_blind_items = blind_items
    if (not args.public_debiased) and args.eval_max_samples > 0 and len(blind_items) > args.eval_max_samples:
        step_pick = max(1, len(blind_items) // args.eval_max_samples)
        eval_blind_items = blind_items[::step_pick][: args.eval_max_samples]
    eval_field_blind = field_dom
    public_pose_sets: Dict[str, List[dict]] = {}
    if args.public_debiased:
        eval_field_blind = neutral_field
        # 抽 320 条去偏真手盲测（覆盖各码长与难例）+ 200 条中性/左手/右手通用合成
        step_pick = max(1, len(blind_items) // 320)
        debiased_real: List[dict] = []
        for it in blind_items[::step_pick][:320]:
            pts = it["points"]
            xs = np.array([float(p[0]) for p in pts], dtype=np.float64)
            ys = np.array([float(p[1]) for p in pts], dtype=np.float64)
            ts = np.array([float(p[2]) for p in pts], dtype=np.float64)
            wp = int((it.get("layout") or {}).get("wp", 0))
            fwx, fwy = fields_by_wp.get(wp, field_dom)
            nx, ny = invert_thumb_field_points(xs, ys, fwx, fwy)
            debiased_real.append({
                **it,
                "points": [[float(x), float(y), float(t)] for x, y, t in zip(nx, ny, ts)],
            })
        eval_blind_items = debiased_real
        pose_codes = list(dict.fromkeys(x["code"] for x in blind_items))[:200]
        lwx, lwy = mirror_thumb_field_x(field_dom[0], field_dom[1])
        for pname, pseed, use_tf, twx, twy in (
            ("neutral", 9101, False, field_dom[0], field_dom[1]),
            ("left", 9202, True, lwx, lwy),
            ("right", 9303, True, field_dom[0], field_dom[1]),
        ):
            prng = np.random.default_rng(pseed)
            arr = []
            for c in pose_codes:
                xs, ys, ts = synthesize_moran_swipe_v3(
                    c, prng, FUTO_QWERTY_CENTERS, hard_mode=False, use_thumb_field=use_tf, thumb_wx=twx, thumb_wy=twy
                )
                arr.append({
                    "code": c,
                    "points": [[float(x), float(y), float(t)] for x, y, t in zip(xs, ys, ts)],
                    "key_centers": FUTO_QWERTY_CENTERS.tolist(),
                })
            public_pose_sets[pname] = arr

    # 严格零套娃：学生从对应冰封无损 FP32 底座出发；老师为本地冻结纯净 Pro FP32 底座
    if args.arch == "pro":
        student = build_v3_pro_student().to(device)
        load_state_from_fp32_onnx(student, args.pro_base_onnx)
    else:
        student = build_v3_tiny_student().to(device)
        load_state_from_fp32_onnx(student, args.tiny_base_onnx)
    ema_student = copy.deepcopy(student).to(device).eval()

    teacher = build_v3_pro_student().to(device)
    load_state_from_fp32_onnx(teacher, args.pro_base_onnx)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(
        f"[Finetune/{args.arch}] Loaded lossless student ({count_parameters(student):,}) + frozen teacher ({count_parameters(teacher):,}) | "
        f"train={len(train_items)}, blind={len(blind_items)}, legacy_blind={len(legacy_blind_items)}",
        flush=True,
    )

    def run_monitor_eval(eval_model: nn.Module) -> Tuple[dict, dict, dict, float]:
        eb = evaluate_pytorch_on_trie(
            eval_model,
            eval_blind_items,
            trie,
            device,
            thumb_field=eval_field_blind,
            short4_penalty=args.short4_penalty,
            enable_open_syllable=False,
            beam_width=args.eval_beam_width,
        )
        el = evaluate_pytorch_on_trie(
            eval_model,
            legacy_free_items,
            trie,
            device,
            thumb_field=(neutral_field if args.public_debiased else field_old),
            short4_penalty=args.short4_penalty,
            enable_open_syllable=False,
            beam_width=args.eval_beam_width,
        )
        poses = {}
        if args.public_debiased:
            for pname, pitems in public_pose_sets.items():
                poses[pname] = evaluate_pytorch_on_trie(
                    eval_model,
                    pitems,
                    trie,
                    device,
                    thumb_field=neutral_field,
                    short4_penalty=args.short4_penalty,
                    enable_open_syllable=False,
                    beam_width=args.eval_beam_width,
                )
            pose_t1 = sum(poses[p]["top1"] for p in ("neutral", "left", "right")) / 3.0
            pose_t3 = sum(poses[p]["top3"] for p in ("neutral", "left", "right")) / 3.0
            comp_score = 0.55 * pose_t1 + 0.35 * eb["top1"] + 0.25 * (0.5 * pose_t3 + 0.5 * eb["top3"]) + 0.15 * el["top1"]
        else:
            comp_score = eb["top1"] + 0.45 * eb["top3"] + 0.15 * el["top1"]
        return eb, el, poses, comp_score

    pre_blind, pre_legacy, pre_poses, _ = run_monitor_eval(student)
    pose_pre_str = (
        f" | poses(N/L/R)={pre_poses['neutral']['top1']*100:.1f}/{pre_poses['left']['top1']*100:.1f}/{pre_poses['right']['top1']*100:.1f}%"
        if pre_poses
        else ""
    )
    print(
        f"[Finetune/{args.arch}{'-PUB' if args.public_debiased else ''} Pre] blind({len(eval_blind_items)}): "
        f"T1={pre_blind['top1']*100:.2f}% T3={pre_blind['top3']*100:.2f}% T5={pre_blind['top5']*100:.2f}%{pose_pre_str} | "
        f"legacy195: T1={pre_legacy['top1']*100:.2f}%",
        flush=True,
    )

    criterion = nn.CTCLoss(blank=BLANK_IDX, reduction="none", zero_infinity=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=max(1.5e-5, args.lr * 0.08))
    tau = 1.6

    best_score = -1.0
    best_state = copy.deepcopy(ema_student.state_dict())
    best_epoch = 0
    history: List[dict] = []

    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_v4, drop_last=True)
        student.train()
        t_ep = time.perf_counter()
        ls_ctc = ls_kl = 0.0
        nb = 0

        for feats, targets, target_lens, is_personal in loader:
            feats = feats.to(device)
            targets = targets.to(device)
            target_lens = target_lens.to(device)
            is_personal = is_personal.to(device)
            in_lens = torch.full((feats.size(0),), SEQ_LEN, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_lp = teacher(feats).float()
                t_soft = F.softmax(t_lp / tau, dim=-1)
                t_log_soft = F.log_softmax(t_lp / tau, dim=-1)

            s_lp = student(feats).float()
            ctc_vec = criterion(s_lp.transpose(0, 1), targets, in_lens, target_lens) / target_lens.clamp(min=1).float()
            s_log_soft = F.log_softmax(s_lp / tau, dim=-1)
            kl_vec = (t_soft * (t_log_soft - s_log_soft)).sum(dim=-1).mean(dim=-1) * (tau * tau)

            # 真手样本允许更强拟合，合成回放由 2.73M 纯净老师强力锚定防遗忘
            w_ctc = torch.where(is_personal, float(args.personal_ctc_weight), 0.55)
            w_kl = torch.where(is_personal, float(args.personal_kl_weight), 1.45)
            loss = (w_ctc * ctc_vec + w_kl * kl_vec).mean()

            if torch.isfinite(loss):
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1.5)
                opt.step()
                update_ema(ema_student, student, decay=args.ema_decay)
                ls_ctc += float(ctc_vec.mean().item())
                ls_kl += float(kl_vec.mean().item())
                nb += 1

        sched.step()
        ep_blind, ep_legacy, ep_poses, comp = run_monitor_eval(ema_student)
        is_best = comp > best_score
        if is_best:
            best_score = comp
            best_state = copy.deepcopy(ema_student.state_dict())
            best_epoch = ep

        rec = {
            "epoch": ep,
            "elapsed_s": round(time.perf_counter() - t_ep, 1),
            "ctc": round(ls_ctc / max(1, nb), 4),
            "kl": round(ls_kl / max(1, nb), 4),
            "blind": ep_blind,
            "poses": ep_poses,
            "legacy195": ep_legacy,
            "is_best": is_best,
        }
        history.append(rec)
        pose_ep_str = (
            f" | N/L/R={ep_poses['neutral']['top1']*100:.1f}/{ep_poses['left']['top1']*100:.1f}/{ep_poses['right']['top1']*100:.1f}%"
            if ep_poses
            else f" (wp77={ep_blind['by_wp'].get('77',{}).get('top1',0)*100:.2f}%)"
        )
        print(
            f"[Ep {ep}/{args.epochs}] ctc={rec['ctc']:.4f} kl={rec['kl']:.4f} ({rec['elapsed_s']:.1f}s) | "
            f"blind({len(eval_blind_items)}) T1={ep_blind['top1']*100:.2f}% T3={ep_blind['top3']*100:.2f}%{pose_ep_str} | "
            f"legacy195 T1={ep_legacy['top1']*100:.2f}% {'*BEST*' if is_best else ''}",
            flush=True,
        )

    ema_student.load_state_dict(best_state)
    ema_student.eval()

    # 导出最佳 FP32 & INT8 ONNX
    sample0 = blind_items[0]
    x_sample = torch.from_numpy(
        extract_swipe_features_v3(
            np.array([float(p[0]) for p in sample0["points"]], dtype=np.float64),
            np.array([float(p[1]) for p in sample0["points"]], dtype=np.float64),
            np.array([float(p[2]) for p in sample0["points"]], dtype=np.float64),
            np.asarray(sample0["key_centers"], dtype=np.float64),
            T=SEQ_LEN,
        )
    )[None]
    exports = export_onnx(ema_student, args.out_dir, out_prefix, x_sample)

    # 导出 FP32 & INT8 后立即用线上完整口径 (enable_open_syllable=True) 实测盲测集
    from clean_telemetry_v4 import evaluate_baseline

    fp32_path = args.out_dir / f"{out_prefix}_fp32.onnx"
    int8_path = args.out_dir / f"{out_prefix}_int8.onnx"
    final_eval_field = neutral_field if args.public_debiased else field_dom
    final_legacy_field = neutral_field if args.public_debiased else field_old
    fp32_blind = evaluate_baseline(blind_items, fp32_path, trie, override_thumb_field=final_eval_field)
    int8_blind = evaluate_baseline(blind_items, int8_path, trie, override_thumb_field=final_eval_field)
    int8_legacy = evaluate_baseline(legacy_free_items, int8_path, trie, override_thumb_field=final_legacy_field)
    int8_legacy_blind = (
        evaluate_baseline(legacy_blind_items, int8_path, trie, override_thumb_field=final_eval_field)
        if legacy_blind_items
        else None
    )

    short4_sweep = {}
    if not args.skip_short4_sweep:
        for pen in (0.55, 0.45, 0.35, 0.28):
            short4_sweep[f"pen_{pen:.2f}"] = evaluate_pytorch_on_trie(
                ema_student, blind_items, trie, device, thumb_field=field_dom, short4_penalty=pen
            )

    summary = {
        "arch": args.arch,
        "public_debiased": args.public_debiased,
        "out_prefix": out_prefix,
        "params": count_parameters(ema_student),
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "best_epoch": best_epoch,
        "dominant_wp": dom_wp,
        "thumb_field_dominant": {"wx": list(field_dom[0]), "wy": list(field_dom[1])},
        "pre_lossless_base": {"blind": pre_blind, "poses": pre_poses, "legacy195": pre_legacy},
        "old_v3_deploy_baseline": report["blind_test_baselines"]["deploy_tiny_with_old_83_field"],
        "post_fp32": {"blind": fp32_blind},
        "post_int8": {"blind": int8_blind, "legacy_blind": int8_legacy_blind, "legacy195": int8_legacy},
        "short4_penalty_sweep": short4_sweep,
        "exports": exports,
        "history": history,
    }
    summary_name = f"finetune_{out_prefix}_summary.json"
    (args.out_dir / summary_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    extra_done = (
        f" | INT8 oldBlind({len(legacy_blind_items)}): T1={int8_legacy_blind['top1']*100:.2f}% T3={int8_legacy_blind['top3']*100:.2f}%"
        if int8_legacy_blind
        else ""
    )
    print(
        f"\n[Finetune/{args.arch} DONE in {summary['elapsed_min']:.1f} min] Best Ep={best_epoch} | "
        f"INT8 blind({len(blind_items)}): T1={int8_blind['top1']*100:.2f}% T3={int8_blind['top3']*100:.2f}% T5={int8_blind['top5']*100:.2f}%{extra_done} | "
        f"INT8 legacy195: T1={int8_legacy['top1']*100:.2f}% T3={int8_legacy['top3']*100:.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
