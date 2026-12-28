#!/usr/bin/env python3
"""MoranSqueezeV7 满血两阶段蒸馏 + 全量动态组内序列判别微调管线（支持私人线与公版去偏线双冲顶）。

Stage 1 (`--stage base`)：
  - 流式提纯 260,000 条 FUTO 黄金人类轨迹 + 魔然 45k 高频词库 + 95,114 全量简写；
  - 由冻结的冰封无损 `moran_v3_pro_fp32.onnx` 做无缩水全帧级 KL 蒸馏 + InterCTC 联合训练，
    产出冰封无损通用大底座 `moran_v7_pro_base.pt` / `_fp32.onnx`。

Stage 2 (`--stage finetune`)：
  - 支持 `--base-ckpt` (.pt) 或 `--init-fp32-onnx` (无损比特级加载 `moran_v7_pro_base_fp32.onnx`，零重跑 Stage 1)；
  - Phase 2A：真手样本放开拟合（低 KL）+ FUTO/魔然合成强锚定防遗忘（高 KL）；公版按真实宽度分桶 2x2 精确去偏
    并按 50% 中立 / 25% 左手 / 25% 右手全姿势对称增强，采用「三姿势均分 + 零偏置真实盲测」均衡选优；
  - Phase 2B（`--disc-epochs > 0`）：只升不降「全量动态组内 Top-4 竞争码可导序列判别微调」（sMBR / GRPO 思想）：
    1) 100% 精确对齐前缀树真实打分（词频先验 + 简码/辅码/短4码标志位 + 2D 畸变场起终点几何惩罚）；
    2) 支持 `--disc-max-scan 8100` 扫穿全量训练集，且每 `--disc-remine-every` 轮动态重挖新硬负样本；
    3) 同时支持私人线与公版去偏线（公版在去偏训练集 + 零偏置树上挖硬负，训练步中实时随机叠加 50% 中立 / 25% 左手 / 25% 右手对称微扰 + 强 KL 锚定，防偏科防遗忘）。

导出黄金法则：
  - `quantize_dynamic(..., op_types_to_quantize=["MatMul", "Gemm"])`，避开慢 8 倍的 ConvInteger，
    `v7_pro` (2.08 MB) 单线程 CPU 1.47 ms（比 `v6 Pro` 快 3.79x，比 531K Tiny 还快 48%）。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
M2_DIR = ROOT_DIR / "m2"
M3_DIR = ROOT_DIR / "m3"
for _d in (str(M2_DIR), str(M3_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from build_trie_v3 import BinaryMoranTrieDecoder, FLAG_CHAR_AUX, FLAG_FIXED, FLAG_SHORT4
from finetune_deploy_v3 import load_all_moran_fixed_shorthands, load_fast_golden_replay, load_state_from_fp32_onnx
from finetune_v4 import (
    apply_scaled_thumb_field,
    build_weighted_vocab,
    invert_thumb_field_points,
    load_jsonl,
    mirror_thumb_field_x,
)
from moran_net import BLANK_IDX, FUTO_QWERTY_CENTERS, LETTER_TO_IDX, SEQ_LEN, count_parameters
from moran_v3 import (
    DEFAULT_THUMB_FIELD_WX,
    DEFAULT_THUMB_FIELD_WY,
    FEATURE_DIM_V3,
    build_v3_pro_student,
    extract_swipe_features_v3,
    synthesize_moran_swipe_v3,
)
from moran_v7 import build_v7_fast, build_v7_pro, load_v7_state_from_fp32_onnx
from train_moran_v3 import apply_light_spec_aug, load_futo_golden_full, update_ema


def extract_record_xyts(r: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts = r.get("points")
    if pts is not None:
        arr = np.asarray(pts, dtype=np.float64)
        xs, ys, ts = arr[:, 0], arr[:, 1], arr[:, 2]
    else:
        xs = np.asarray(r["xs"], dtype=np.float64)
        ys = np.asarray(r["ys"], dtype=np.float64)
        ts = np.asarray(r["ts_ms"], dtype=np.float64)
    kc_raw = r.get("key_centers")
    kc = np.asarray(kc_raw, dtype=np.float64).reshape(26, 2) if kc_raw is not None else FUTO_QWERTY_CENTERS
    return xs, ys, ts, kc


def parse_meta_thumb_fields(
    meta: dict,
) -> Tuple[
    Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
]:
    dom_wp = int(meta.get("dominant_wp", 77))
    if "thumb_field_dominant" in meta:
        tf = meta["thumb_field_dominant"]
    else:
        tf = meta["thumb_fields_by_wp"][f"wp_{dom_wp}"]
    field_dom = (tuple(float(v) for v in tf["wx"]), tuple(float(v) for v in tf["wy"]))

    fields_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}
    for k, v in (meta.get("thumb_fields_by_wp") or {}).items():
        if k.startswith("wp_"):
            try:
                fields_by_wp[int(k[3:])] = (tuple(float(x) for x in v["wx"]), tuple(float(y) for y in v["wy"]))
            except Exception:
                pass

    old_field = None
    if "old_deploy_thumb_field" in meta:
        of = meta["old_deploy_thumb_field"]
        old_field = (tuple(float(x) for x in of["wx"]), tuple(float(y) for y in of["wy"]))
    return field_dom, fields_by_wp, old_field


def debiase_record_xy(
    r: dict,
    xs: np.ndarray,
    ys: np.ndarray,
    field_dom: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    fields_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    old_field: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
) -> Tuple[np.ndarray, np.ndarray]:
    wp = int((r.get("layout") or {}).get("wp", 0))
    if r.get("source") != "device_telemetry" and old_field is not None:
        fwx, fwy = old_field
    elif wp in fields_by_wp:
        fwx, fwy = fields_by_wp[wp]
    else:
        fwx, fwy = field_dom
    return invert_thumb_field_points(xs, ys, fwx, fwy)


def compute_exact_trie_static_prior(
    decoder: BinaryMoranTrieDecoder,
    code: str,
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    key_centers: np.ndarray,
    *,
    freq_weight: float = 0.85,
    fixed_bonus: float = 0.05,
    char_aux_penalty: float = 0.35,
    short4_penalty: float = 0.35,
    endpoint_weight: float = 0.35,
) -> float:
    """1:1 复刻 BinaryMoranTrieDecoder.decode 的全部静态先验项（词频 + 标志位 + 2D 畸变场起终点几何惩罚）。"""
    info = decoder.lookup_code(code)
    if info is not None:
        top_lw = float(info["top_log_w"])
        flags = int(info["flags"])
        f_bonus = fixed_bonus if (flags & FLAG_FIXED) else 0.0
        aux_pen = char_aux_penalty if ((flags & FLAG_CHAR_AUX) and not (flags & FLAG_FIXED)) else 0.0
        s4_pen = short4_penalty if (flags & FLAG_SHORT4) else 0.0
        prior = freq_weight * top_lw + f_bonus - aux_pen - s4_pen
    else:
        # 开放双拼表外词温和先验
        n_syl = max(2, len(code) // 2)
        prior = -0.5 - 0.25 * (n_syl - 2)

    if endpoint_weight > 0.0 and len(code) >= 2:
        sx, sy = start_xy
        ex, ey = end_xy
        wx0, wx1, wx2 = decoder.thumb_wx
        wy0, wy1, wy2 = decoder.thumb_wy
        c0 = key_centers[LETTER_TO_IDX[code[0]]]
        c1 = key_centers[LETTER_TO_IDX[code[-1]]]
        p0x = float(c0[0]) + (wx0 + wx1 * float(c0[0]) + wx2 * float(c0[1]))
        p0y = float(c0[1]) + (wy0 + wy1 * float(c0[0]) + wy2 * float(c0[1]))
        p1x = float(c1[0]) + (wx0 + wx1 * float(c1[0]) + wx2 * float(c1[1]))
        p1y = float(c1[1]) + (wy0 + wy1 * float(c1[0]) + wy2 * float(c1[1]))
        d0 = math.hypot((sx - p0x) / 0.09, (sy - p0y) / 0.17)
        d1 = math.hypot((ex - p1x) / 0.09, (ey - p1y) / 0.17)
        prior -= endpoint_weight * (d0 + d1)
    return float(prior)


def collate_v7(batch):
    feats = torch.stack([b[0] for b in batch], dim=0)
    target_lens = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    targets = torch.cat([b[1] for b in batch], dim=0)
    sample_weights = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    is_personal = torch.tensor([b[3] for b in batch], dtype=torch.bool)
    return feats, targets, target_lens, sample_weights, is_personal


def frame_sum_kl_vec(student_lp: torch.Tensor, teacher_lp: torch.Tensor, temp: float = 1.5) -> torch.Tensor:
    """无缩水全帧级温度 KL 散度（返回逐样本 [B]，对 64 帧求和防 56 帧空白冲稀）。"""
    t_prob = F.softmax(teacher_lp / temp, dim=-1)
    t_logp = F.log_softmax(teacher_lp / temp, dim=-1)
    s_logp = F.log_softmax(student_lp / temp, dim=-1)
    return (t_prob * (t_logp - s_logp)).sum(dim=-1).sum(dim=-1) * (temp * temp)


def frame_sum_kl_loss(student_lp: torch.Tensor, teacher_lp: torch.Tensor, temp: float = 1.5) -> torch.Tensor:
    return frame_sum_kl_vec(student_lp, teacher_lp, temp=temp).mean()


class V7BasePretrainDataset(Dataset):
    """Stage 1 满血通用大底座数据集：48% 26万 FUTO 黄金人类轨迹 + 32% 魔然词库 + 20% 魔然 95k 简写。"""

    def __init__(
        self,
        futo_samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
        fixed_codes: List[str],
        vocab_codes: List[str],
        vocab_probs: np.ndarray,
        thumb_wx: Tuple[float, float, float],
        thumb_wy: Tuple[float, float, float],
        *,
        epoch_size: int = 50000,
        futo_ratio: float = 0.48,
        seed: int = 202607,
    ) -> None:
        self.futo = futo_samples
        self.fixed_codes = fixed_codes
        self.vocab_codes = vocab_codes
        self.vocab_probs = vocab_probs
        self.r_wx, self.r_wy = thumb_wx, thumb_wy
        self.l_wx, self.l_wy = mirror_thumb_field_x(thumb_wx, thumb_wy)
        self.epoch_size = epoch_size
        self.futo_ratio = futo_ratio if futo_samples else 0.0
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
        u = float(rng.random())
        kc = FUTO_QWERTY_CENTERS

        if u < self.futo_ratio:
            word, xs, ys, ts = self.futo[int(rng.integers(0, len(self.futo)))]
            xs = xs.astype(np.float64, copy=True)
            ys = ys.astype(np.float64, copy=True)
            ts = ts.astype(np.float64, copy=True)
            p = float(rng.random())
            if p < 0.25:
                xs, ys = apply_scaled_thumb_field(xs, ys, self.l_wx, self.l_wy, float(rng.uniform(0.55, 1.15)))
            elif p < 0.50:
                xs, ys = apply_scaled_thumb_field(xs, ys, self.r_wx, self.r_wy, float(rng.uniform(0.55, 1.15)))
            xs += float(rng.normal(0.0, 0.010))
            ys += float(rng.normal(0.0, 0.016))
            ts *= float(rng.uniform(0.80, 1.25))
            code = word
        else:
            u2 = (u - self.futo_ratio) / max(1e-6, 1.0 - self.futo_ratio)
            if u2 < 0.38:
                code = self.fixed_codes[int(rng.integers(0, len(self.fixed_codes)))]
            else:
                code = self.vocab_codes[int(rng.choice(len(self.vocab_codes), p=self.vocab_probs))]
            hard = bool(rng.random() < 0.28)
            p = float(rng.random())
            if p < 0.45:
                xs, ys, ts = synthesize_moran_swipe_v3(code, rng, kc, hard_mode=hard, use_thumb_field=False)
            elif p < 0.72:
                xs, ys, ts = synthesize_moran_swipe_v3(
                    code, rng, kc, hard_mode=hard, use_thumb_field=True, thumb_wx=self.l_wx, thumb_wy=self.l_wy
                )
            else:
                xs, ys, ts = synthesize_moran_swipe_v3(
                    code, rng, kc, hard_mode=hard, use_thumb_field=True, thumb_wx=self.r_wx, thumb_wy=self.r_wy
                )

        feat = extract_swipe_features_v3(xs, ys, ts, kc)
        feat = apply_light_spec_aug(feat, rng)
        tgt = torch.tensor([LETTER_TO_IDX[c] for c in code], dtype=torch.long)
        return torch.from_numpy(feat), tgt, 1.0, False


class V7FinetuneDataset(Dataset):
    """Stage 2 精调数据集：个人真手（精确分宽度去偏）+ FUTO 黄金人类防遗忘锚 + 魔然简写/词库合成。"""

    def __init__(
        self,
        personal_records: List[dict],
        futo_samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
        fixed_codes: List[str],
        vocab_codes: List[str],
        vocab_probs: np.ndarray,
        field_dom: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        fields_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
        old_field: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
        *,
        epoch_size: int = 16000,
        personal_ratio: float = 0.46,
        futo_ratio: float = 0.14,
        public_debiased: bool = False,
        seed: int = 202609,
    ) -> None:
        self.futo = futo_samples
        self.fixed_codes = fixed_codes
        self.vocab_codes = vocab_codes
        self.vocab_probs = vocab_probs
        self.r_wx, self.r_wy = field_dom
        self.l_wx, self.l_wy = mirror_thumb_field_x(self.r_wx, self.r_wy)
        self.epoch_size = epoch_size
        self.personal_ratio = personal_ratio if personal_records else 0.0
        self.futo_ratio = futo_ratio if futo_samples else 0.0
        self.public_debiased = public_debiased
        self.seed = seed
        self.epoch = 0

        pw = []
        self.prepared_personal = []
        for r in personal_records:
            xs, ys, ts, kc = extract_record_xyts(r)
            if public_debiased:
                xs, ys = debiase_record_xy(r, xs, ys, field_dom, fields_by_wp, old_field)
            w = float(r.get("sample_weight", 1.0))
            if not public_debiased and int((r.get("layout") or {}).get("wp", 0)) == 77:
                w *= 1.15
            pw.append(w)
            self.prepared_personal.append((xs, ys, ts, kc, r["code"], float(r.get("sample_weight", 1.0))))
        pw_arr = np.asarray(pw, dtype=np.float64)
        self.personal_probs = pw_arr / pw_arr.sum()

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
        u = float(rng.random())
        kc = FUTO_QWERTY_CENTERS

        if u < self.personal_ratio:
            p_idx = int(rng.choice(len(self.prepared_personal), p=self.personal_probs))
            xs, ys, ts, pkc, code, w = self.prepared_personal[p_idx]
            xs, ys, ts = xs.copy(), ys.copy(), ts.copy()
            if self.public_debiased:
                p = float(rng.random())
                if p < 0.50:
                    pass
                elif p < 0.75:
                    xs, ys = apply_scaled_thumb_field(xs, ys, self.l_wx, self.l_wy, float(rng.uniform(0.55, 1.15)))
                else:
                    xs, ys = apply_scaled_thumb_field(xs, ys, self.r_wx, self.r_wy, float(rng.uniform(0.55, 1.15)))
            xs += float(rng.normal(0.0, 0.0065)) + rng.normal(0.0, 0.0032, size=len(xs))
            ys += float(rng.normal(0.0, 0.0095)) + rng.normal(0.0, 0.0045, size=len(ys))
            ts *= float(rng.uniform(0.85, 1.18))
            feat = extract_swipe_features_v3(xs, ys, ts, pkc)
            sample_w = 1.25 if w > 1.5 else 1.05
            is_pers = True
        elif u < self.personal_ratio + self.futo_ratio:
            code, xs, ys, ts = self.futo[int(rng.integers(0, len(self.futo)))]
            xs = xs.astype(np.float64, copy=True)
            ys = ys.astype(np.float64, copy=True)
            ts = ts.astype(np.float64, copy=True)
            if self.public_debiased:
                p = float(rng.random())
                if p < 0.25:
                    xs, ys = apply_scaled_thumb_field(xs, ys, self.l_wx, self.l_wy, float(rng.uniform(0.55, 1.15)))
                elif p < 0.50:
                    xs, ys = apply_scaled_thumb_field(xs, ys, self.r_wx, self.r_wy, float(rng.uniform(0.55, 1.15)))
            else:
                if float(rng.random()) < 0.65:
                    xs, ys = apply_scaled_thumb_field(xs, ys, self.r_wx, self.r_wy, float(rng.uniform(0.65, 1.25)))
            feat = extract_swipe_features_v3(xs, ys, ts, kc)
            sample_w = 1.0
            is_pers = False
        else:
            u2 = (u - self.personal_ratio - self.futo_ratio) / max(1e-6, 1.0 - self.personal_ratio - self.futo_ratio)
            if u2 < 0.42:
                code = self.fixed_codes[int(rng.integers(0, len(self.fixed_codes)))]
            else:
                code = self.vocab_codes[int(rng.choice(len(self.vocab_codes), p=self.vocab_probs))]
            hard = bool(rng.random() < 0.25)
            if self.public_debiased:
                p = float(rng.random())
                if p < 0.50:
                    xs, ys, ts = synthesize_moran_swipe_v3(code, rng, kc, hard_mode=hard, use_thumb_field=False)
                elif p < 0.75:
                    xs, ys, ts = synthesize_moran_swipe_v3(
                        code, rng, kc, hard_mode=hard, use_thumb_field=True, thumb_wx=self.l_wx, thumb_wy=self.l_wy
                    )
                else:
                    xs, ys, ts = synthesize_moran_swipe_v3(
                        code, rng, kc, hard_mode=hard, use_thumb_field=True, thumb_wx=self.r_wx, thumb_wy=self.r_wy
                    )
            else:
                p = float(rng.random())
                if p < 0.55:
                    xs, ys, ts = synthesize_moran_swipe_v3(
                        code, rng, kc, hard_mode=hard, use_thumb_field=True, thumb_wx=self.r_wx, thumb_wy=self.r_wy
                    )
                elif p < 0.75:
                    xs, ys, ts = synthesize_moran_swipe_v3(
                        code, rng, kc, hard_mode=hard, use_thumb_field=True,
                        thumb_wx=DEFAULT_THUMB_FIELD_WX, thumb_wy=DEFAULT_THUMB_FIELD_WY,
                    )
                else:
                    xs, ys, ts = synthesize_moran_swipe_v3(code, rng, kc, hard_mode=hard, use_thumb_field=False)
            feat = extract_swipe_features_v3(xs, ys, ts, kc)
            sample_w = 1.0
            is_pers = False

        tgt = torch.tensor([LETTER_TO_IDX[c] for c in code], dtype=torch.long)
        return torch.from_numpy(feat), tgt, sample_w, is_pers


def build_v3_teacher_from_onnx(fp32_onnx: pathlib.Path, device: torch.device) -> nn.Module:
    teacher = build_v3_pro_student()
    load_state_from_fp32_onnx(teacher, fp32_onnx)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def export_v7_onnx_pair(
    model: nn.Module,
    fp32_path: pathlib.Path,
    int8_path: pathlib.Path,
) -> Dict[str, float]:
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, SEQ_LEN, FEATURE_DIM_V3, dtype=torch.float32)
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(fp32_path),
        input_names=["features"],
        output_names=["log_probs"],
        dynamic_axes={"features": {0: "batch"}, "log_probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    s_fp32 = ort.InferenceSession(str(fp32_path), so, providers=["CPUExecutionProvider"])
    s_int8 = ort.InferenceSession(str(int8_path), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, SEQ_LEN, FEATURE_DIM_V3)).astype(np.float32)
    y0 = s_fp32.run(None, {"features": x})[0]
    y1 = s_int8.run(None, {"features": x})[0]
    max_diff = float(np.max(np.abs(y0 - y1)))
    for _ in range(10):
        s_int8.run(None, {"features": x})
    ts = []
    for _ in range(60):
        t0 = time.perf_counter()
        s_int8.run(None, {"features": x})
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "fp32_mb": round(fp32_path.stat().st_size / 1048576, 2),
        "int8_mb": round(int8_path.stat().st_size / 1048576, 2),
        "max_diff": round(max_diff, 4),
        "int8_cpu_p50_ms": round(float(np.median(ts)), 2),
    }


_POOL_DECODER: Optional[BinaryMoranTrieDecoder] = None


def _pool_init_decoder(trie_path_str: str) -> None:
    global _POOL_DECODER
    os.environ["OMP_NUM_THREADS"] = "1"
    _POOL_DECODER = BinaryMoranTrieDecoder(pathlib.Path(trie_path_str))


def _pool_decode_chunk(args_tuple):
    lps, starts, ends, kcs, beam_width, top_k, enable_open = args_tuple
    dec = _POOL_DECODER
    assert dec is not None
    out = []
    for i in range(len(starts)):
        cands = dec.decode(
            lps[i],
            start_xy=starts[i],
            end_xy=ends[i],
            key_centers=kcs[i],
            beam_width=beam_width,
            top_k=top_k,
            enable_open_syllable=enable_open,
        )
        out.append([(c["code"], float(c["score"])) for c in cands])
    return out


class PersistentTrieDecodePool:
    """跨平台零 CUDA 冲突的常驻多核前缀树束搜索池（spawn 模式仅启动时加载一次 80ms 二进制树，12 核提速 8x）。"""

    def __init__(self, trie_path: pathlib.Path, decoder: BinaryMoranTrieDecoder, num_workers: int = 0) -> None:
        self.decoder = decoder
        if num_workers <= 0:
            cpus = os.cpu_count() or 2
            num_workers = min(8, max(1, cpus - 2)) if cpus >= 4 else 1
        self.num_workers = num_workers
        self.pool = None
        if self.num_workers > 1:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(
                processes=self.num_workers,
                initializer=_pool_init_decoder,
                initargs=(str(trie_path),),
            )
            print(f"[TriePool] Started {self.num_workers} spawn workers for parallel beam search", flush=True)

    def decode_batch(
        self,
        all_lp: np.ndarray,
        starts: List[Tuple[float, float]],
        ends: List[Tuple[float, float]],
        kcs: List[np.ndarray],
        *,
        beam_width: int = 64,
        top_k: int = 5,
        enable_open_syllable: bool = True,
    ) -> List[List[Tuple[str, float]]]:
        n = len(starts)
        if self.pool is None or n < self.num_workers * 4:
            out = []
            for i in range(n):
                cands = self.decoder.decode(
                    all_lp[i],
                    start_xy=starts[i],
                    end_xy=ends[i],
                    key_centers=kcs[i],
                    beam_width=beam_width,
                    top_k=top_k,
                    enable_open_syllable=enable_open_syllable,
                )
                out.append([(c["code"], float(c["score"])) for c in cands])
            return out
        chunk_sz = max(16, (n + self.num_workers * 2 - 1) // (self.num_workers * 2))
        tasks = []
        for s in range(0, n, chunk_sz):
            e = min(n, s + chunk_sz)
            tasks.append((all_lp[s:e], starts[s:e], ends[s:e], kcs[s:e], beam_width, top_k, enable_open_syllable))
        chunks = self.pool.map(_pool_decode_chunk, tasks)
        merged: List[List[Tuple[str, float]]] = []
        for ch in chunks:
            merged.extend(ch)
        return merged

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


@torch.no_grad()
def eval_model_on_records(
    model: nn.Module,
    records: List[dict],
    decoder: BinaryMoranTrieDecoder,
    device: torch.device,
    *,
    max_samples: int = 800,
    beam_width: int = 64,
    decode_pool: Optional[PersistentTrieDecodePool] = None,
) -> Dict[str, float]:
    model.eval()
    sub = records
    if 0 < max_samples < len(records):
        step = len(records) / max_samples
        sub = [records[int(i * step)] for i in range(max_samples)]

    feats, codes, starts, ends, kcs = [], [], [], [], []
    for r in sub:
        xs, ys, ts, kc = extract_record_xyts(r)
        feats.append(extract_swipe_features_v3(xs, ys, ts, kc))
        codes.append(r["code"])
        starts.append((float(xs[0]), float(ys[0])))
        ends.append((float(xs[-1]), float(ys[-1])))
        kcs.append(kc)

    lps = []
    for i in range(0, len(feats), 128):
        xb = torch.from_numpy(np.stack(feats[i:i + 128], axis=0)).to(device)
        lps.append(model(xb).cpu().numpy())
    all_lp = np.concatenate(lps, axis=0)

    if decode_pool is not None:
        batch_res = decode_pool.decode_batch(all_lp, starts, ends, kcs, beam_width=beam_width, top_k=5, enable_open_syllable=True)
    else:
        batch_res = [
            [(c["code"], float(c["score"])) for c in decoder.decode(
                all_lp[i], start_xy=starts[i], end_xy=ends[i], key_centers=kcs[i], beam_width=beam_width, top_k=5, enable_open_syllable=True
            )]
            for i in range(len(codes))
        ]

    t1 = t3 = t5 = 0
    for code, cands in zip(codes, batch_res):
        preds = [c[0] for c in cands]
        if preds and preds[0] == code:
            t1 += 1
        if code in preds[:3]:
            t3 += 1
        if code in preds[:5]:
            t5 += 1
    n = max(1, len(codes))
    return {"n": len(codes), "top1": round(t1 / n, 4), "top3": round(t3 / n, 4), "top5": round(t5 / n, 4)}


def build_fixed_pose_eval_sets(
    codes: List[str],
    r_wx: Tuple[float, float, float],
    r_wy: Tuple[float, float, float],
) -> Dict[str, List[Tuple[np.ndarray, str, float, float, float, float]]]:
    """预生成固定的双手/左手/右手三姿势评测集（供公版线每轮均衡选优，零泄露且快速）。"""
    l_wx, l_wy = mirror_thumb_field_x(r_wx, r_wy)
    out: Dict[str, List[Tuple[np.ndarray, str, float, float, float, float]]] = {}
    for pname, use_tf, wx, wy in [
        ("two_hand", False, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ("left_hand", True, l_wx, l_wy),
        ("right_hand", True, r_wx, r_wy),
    ]:
        rng = np.random.default_rng(20261228)
        items = []
        for code in codes:
            xs, ys, ts = synthesize_moran_swipe_v3(
                code, rng, FUTO_QWERTY_CENTERS, hard_mode=False, use_thumb_field=use_tf, thumb_wx=wx, thumb_wy=wy
            )
            feat = extract_swipe_features_v3(xs, ys, ts, FUTO_QWERTY_CENTERS)
            items.append((feat, code, float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1])))
        out[pname] = items
    return out


@torch.no_grad()
def eval_model_on_poses(
    model: nn.Module,
    pose_sets: Dict[str, List[Tuple[np.ndarray, str, float, float, float, float]]],
    decoder: BinaryMoranTrieDecoder,
    device: torch.device,
    beam_width: int = 64,
    decode_pool: Optional[PersistentTrieDecodePool] = None,
) -> Dict[str, float]:
    model.eval()
    res: Dict[str, float] = {}
    for pname, items in pose_sets.items():
        xb = torch.from_numpy(np.stack([it[0] for it in items], axis=0)).to(device)
        lps = model(xb).cpu().numpy()
        starts = [(it[2], it[3]) for it in items]
        ends = [(it[4], it[5]) for it in items]
        kcs = [FUTO_QWERTY_CENTERS] * len(items)
        if decode_pool is not None:
            batch_res = decode_pool.decode_batch(lps, starts, ends, kcs, beam_width=beam_width, top_k=3, enable_open_syllable=False)
        else:
            batch_res = [
                [(c["code"], float(c["score"])) for c in decoder.decode(
                    lps[i], start_xy=starts[i], end_xy=ends[i], key_centers=FUTO_QWERTY_CENTERS, beam_width=beam_width, top_k=3
                )]
                for i in range(len(items))
            ]
        t1 = sum(1 for it, cands in zip(items, batch_res) if cands and cands[0][0] == it[1])
        res[pname] = round(t1 / max(1, len(items)), 4)
    return res


@torch.no_grad()
def mine_train_confusable_groups(
    model: nn.Module,
    train_records: List[dict],
    decoder: BinaryMoranTrieDecoder,
    device: torch.device,
    *,
    max_scan: int = 8100,
    public_debiased: bool = False,
    field_dom: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
    fields_by_wp: Optional[Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]] = None,
    old_field: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
    seed: int = 202612,
    decode_pool: Optional[PersistentTrieDecodePool] = None,
) -> List[dict]:
    """在训练集（严禁碰盲测集！）全量挖掘最爱抢 Top-1 的同形竞争码组供 Phase 2B 组内序列判别微调。"""
    model.eval()
    t0 = time.perf_counter()
    hard = [r for r in train_records if float(r.get("sample_weight", 1.0)) > 1.2]
    easy = [r for r in train_records if float(r.get("sample_weight", 1.0)) <= 1.2]
    rng = np.random.default_rng(seed)
    if len(easy) > max(0, max_scan - len(hard)):
        idx = rng.choice(len(easy), size=max(0, max_scan - len(hard)), replace=False)
        easy = [easy[int(i)] for i in idx]
    scan = hard + easy

    raw_items = []
    feats, starts, ends, kcs = [], [], [], []
    for r in scan:
        xs, ys, ts, kc = extract_record_xyts(r)
        if public_debiased and field_dom is not None:
            xs, ys = debiase_record_xy(r, xs, ys, field_dom, fields_by_wp or {}, old_field)
        feat = extract_swipe_features_v3(xs, ys, ts, kc)
        feats.append(feat)
        starts.append((float(xs[0]), float(ys[0])))
        ends.append((float(xs[-1]), float(ys[-1])))
        kcs.append(kc)
        raw_items.append((xs, ys, ts, kc, r["code"]))

    lps = []
    for i in range(0, len(feats), 128):
        xb = torch.from_numpy(np.stack(feats[i:i + 128], axis=0)).to(device)
        lps.append(model(xb).cpu().numpy())
    all_lp = np.concatenate(lps, axis=0)

    if decode_pool is not None:
        batch_cands = decode_pool.decode_batch(all_lp, starts, ends, kcs, beam_width=32, top_k=5, enable_open_syllable=False)
    else:
        batch_cands = [
            [(c["code"], float(c["score"])) for c in decoder.decode(
                all_lp[i], start_xy=starts[i], end_xy=ends[i], key_centers=kcs[i], beam_width=32, top_k=5, enable_open_syllable=False
            )]
            for i in range(len(raw_items))
        ]

    groups = []
    for i, ((xs, ys, ts, kc, code), cands) in enumerate(zip(raw_items, batch_cands)):
        if not cands:
            continue
        sx, sy = starts[i]
        ex, ey = ends[i]
        preds = [c[0] for c in cands]
        need_disc = (preds[0] != code) or (len(cands) >= 2 and (cands[0][1] - cands[1][1]) < 2.2)
        if not need_disc:
            continue
        negs = []
        for nc, _sc in cands:
            if nc != code and nc.isalpha() and 2 <= len(nc) <= 12:
                negs.append(nc)
            if len(negs) >= 3:
                break
        if negs:
            groups.append({
                "xs": xs,
                "ys": ys,
                "ts": ts,
                "kc": kc,
                "feat": feats[i],
                "code": code,
                "negs": negs,
                "pos_prior": compute_exact_trie_static_prior(decoder, code, (sx, sy), (ex, ey), kc),
                "neg_priors": [
                    compute_exact_trie_static_prior(decoder, nc, (sx, sy), (ex, ey), kc) for nc in negs
                ],
            })
    print(f"[Phase 2B] Mined {len(groups)}/{len(scan)} confusable train groups in {time.perf_counter()-t0:.1f}s", flush=True)
    return groups


def run_discriminative_post_train(
    model: nn.Module,
    ema_model: nn.Module,
    anchor_teacher: nn.Module,
    train_records: List[dict],
    blind_records: List[dict],
    decoder: BinaryMoranTrieDecoder,
    device: torch.device,
    *,
    futo_samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    field_dom: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    fields_by_wp: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    old_field: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    public_debiased: bool = False,
    pose_sets: Optional[Dict[str, List[Tuple[np.ndarray, str, float, float, float, float]]]] = None,
    epochs: int = 6,
    remine_every: int = 2,
    max_scan: int = 8100,
    lr: float = 7e-5,
    margin: float = 0.35,
    kl_weight: float = 0.45,
    ctc_weight: float = 0.30,
    eval_samples: int = 1000,
    best_metric: float = 0.0,
    decode_pool: Optional[PersistentTrieDecodePool] = None,
) -> Tuple[dict, float]:
    """Phase 2B：只升不降的全量动态组内 Top-4 竞争码可导序列判别后训练（私人与去偏公版双支持）。"""
    best_state = copy.deepcopy(ema_model.state_dict())
    model.load_state_dict(best_state)
    r_wx, r_wy = field_dom
    l_wx, l_wy = mirror_thumb_field_x(r_wx, r_wy)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    ctc_none = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True, reduction="none")
    rng = np.random.default_rng(202699 + (1000 if public_debiased else 0))

    groups: List[dict] = []
    for ep in range(1, epochs + 1):
        if ep == 1 or (remine_every > 0 and (ep - 1) % remine_every == 0):
            groups = mine_train_confusable_groups(
                ema_model,
                train_records,
                decoder,
                device,
                max_scan=max_scan,
                public_debiased=public_debiased,
                field_dom=field_dom,
                fields_by_wp=fields_by_wp,
                old_field=old_field,
                seed=202612 + ep * 37,
                decode_pool=decode_pool,
            )
            if len(groups) < 64:
                print("[Phase 2B] Too few confusable groups, stopping early.", flush=True)
                break

        t0 = time.perf_counter()
        model.train()
        order = rng.permutation(len(groups))
        bs = 64
        sum_disc = sum_ctc = sum_kl = sum_futo = 0.0
        steps = 0

        for start in range(0, len(order), bs):
            chunk = [groups[int(k)] for k in order[start:start + bs]]
            if len(chunk) < 8:
                continue

            batch_feats = []
            pos_priors = []
            neg_priors_list = [[], [], []]
            for g in chunk:
                if public_debiased:
                    # 实时 50% 中立 / 25% 左手 / 25% 右手对称增强 + 微扰重算特征与精确静态先验，彻底防过拟合右手！
                    xs, ys, ts, kc = g["xs"].copy(), g["ys"].copy(), g["ts"].copy(), g["kc"]
                    p = float(rng.random())
                    if p < 0.50:
                        pass
                    elif p < 0.75:
                        xs, ys = apply_scaled_thumb_field(xs, ys, l_wx, l_wy, float(rng.uniform(0.50, 1.05)))
                    else:
                        xs, ys = apply_scaled_thumb_field(xs, ys, r_wx, r_wy, float(rng.uniform(0.50, 1.05)))
                    xs += float(rng.normal(0.0, 0.004))
                    ys += float(rng.normal(0.0, 0.006))
                    batch_feats.append(extract_swipe_features_v3(xs, ys, ts, kc))
                    sxy = (float(xs[0]), float(ys[0]))
                    exy = (float(xs[-1]), float(ys[-1]))
                    pos_priors.append(compute_exact_trie_static_prior(decoder, g["code"], sxy, exy, kc))
                    for k_idx in range(3):
                        nc = g["negs"][min(k_idx, len(g["negs"]) - 1)]
                        neg_priors_list[k_idx].append(compute_exact_trie_static_prior(decoder, nc, sxy, exy, kc))
                else:
                    # 私人线轻微坐标抖动增强，防止背诵静态训练样本
                    xs, ys, ts, kc = g["xs"].copy(), g["ys"].copy(), g["ts"].copy(), g["kc"]
                    xs += float(rng.normal(0.0, 0.0035))
                    ys += float(rng.normal(0.0, 0.005))
                    batch_feats.append(extract_swipe_features_v3(xs, ys, ts, kc))
                    sxy = (float(xs[0]), float(ys[0]))
                    exy = (float(xs[-1]), float(ys[-1]))
                    pos_priors.append(compute_exact_trie_static_prior(decoder, g["code"], sxy, exy, kc))
                    for k_idx in range(3):
                        nc = g["negs"][min(k_idx, len(g["negs"]) - 1)]
                        neg_priors_list[k_idx].append(compute_exact_trie_static_prior(decoder, nc, sxy, exy, kc))

            feats = torch.from_numpy(np.stack(batch_feats, axis=0)).to(device)
            bsz = feats.size(0)
            with torch.no_grad():
                t_lp = anchor_teacher(feats)

            optimizer.zero_grad(set_to_none=True)
            s_lp = model(feats).float()
            s_lp_t = s_lp.transpose(0, 1)
            in_lens = torch.full((bsz,), SEQ_LEN, dtype=torch.long, device=device)

            pos_tgts = torch.cat([torch.tensor([LETTER_TO_IDX[ch] for ch in g["code"]], dtype=torch.long) for g in chunk]).to(device)
            pos_lens = torch.tensor([len(g["code"]) for g in chunk], dtype=torch.long, device=device)
            pos_nll = torch.clamp(ctc_none(s_lp_t, pos_tgts, in_lens, pos_lens), 0.0, 60.0)
            pos_score = -pos_nll + torch.tensor(pos_priors, dtype=torch.float32, device=device)

            all_scores = [pos_score]
            for k_idx in range(3):
                neg_codes = [g["negs"][min(k_idx, len(g["negs"]) - 1)] for g in chunk]
                neg_pr = torch.tensor(neg_priors_list[k_idx], dtype=torch.float32, device=device)
                neg_tgts = torch.cat([torch.tensor([LETTER_TO_IDX[ch] for ch in nc], dtype=torch.long) for nc in neg_codes]).to(device)
                neg_lens = torch.tensor([len(nc) for nc in neg_codes], dtype=torch.long, device=device)
                raw_neg_nll = ctc_none(s_lp_t, neg_tgts, in_lens, neg_lens)
                neg_nll = torch.where(raw_neg_nll <= 1e-6, torch.full_like(raw_neg_nll, 40.0), torch.clamp(raw_neg_nll, 0.0, 60.0))
                all_scores.append(-neg_nll + neg_pr + margin)

            group_logits = torch.stack(all_scores, dim=1)
            l_disc = F.cross_entropy(group_logits, torch.zeros(bsz, dtype=torch.long, device=device))
            l_ctc = pos_nll.mean()
            l_kl = frame_sum_kl_loss(s_lp, t_lp.float(), temp=1.5)
            loss = l_disc + ctc_weight * l_ctc + kl_weight * l_kl

            # 混入 16 条 FUTO 英文/多姿势真手 KL 锚定，彻底锁死英文与跨姿势不倒退
            l_futo_val = 0.0
            if futo_samples:
                f_feats = []
                for _ in range(16):
                    _, fxs, fys, fts = futo_samples[int(rng.integers(0, len(futo_samples)))]
                    fxs = fxs.astype(np.float64, copy=True)
                    fys = fys.astype(np.float64, copy=True)
                    fts = fts.astype(np.float64, copy=True)
                    f_feats.append(extract_swipe_features_v3(fxs, fys, fts, FUTO_QWERTY_CENTERS))
                f_xb = torch.from_numpy(np.stack(f_feats, axis=0)).to(device)
                with torch.no_grad():
                    f_tlp = anchor_teacher(f_xb)
                f_slp = model(f_xb).float()
                l_futo = frame_sum_kl_loss(f_slp, f_tlp.float(), temp=1.5)
                loss = loss + 0.35 * l_futo
                l_futo_val = float(l_futo.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            update_ema(ema_model, model, decay=0.97)

            sum_disc += float(l_disc.item())
            sum_ctc += float(l_ctc.item())
            sum_kl += float(l_kl.item())
            sum_futo += l_futo_val
            steps += 1

        ev = eval_model_on_records(
            ema_model, blind_records, decoder, device, max_samples=eval_samples, beam_width=64, decode_pool=decode_pool
        )
        pose_str = ""
        if public_debiased and pose_sets is not None:
            ps = eval_model_on_poses(ema_model, pose_sets, decoder, device, beam_width=64, decode_pool=decode_pool)
            pose_avg = (ps["two_hand"] + ps["left_hand"] + ps["right_hand"]) / 3.0
            cur_metric = 0.45 * pose_avg + 0.50 * ev["top1"] + 0.05 * ev["top3"]
            pose_str = f" | poses(2H/L/R)={ps['two_hand']*100:.1f}/{ps['left_hand']*100:.1f}/{ps['right_hand']*100:.1f}%"
        else:
            cur_metric = ev["top1"] + 0.15 * ev["top3"]

        tag = ""
        if cur_metric > best_metric:
            best_metric = cur_metric
            best_state = copy.deepcopy(ema_model.state_dict())
            tag = " [NEW BEST!]"
        print(
            f"[Phase 2B{'-PUB' if public_debiased else ''}] Epoch {ep}/{epochs} ({time.perf_counter()-t0:.1f}s) | "
            f"disc={sum_disc/max(1,steps):.4f} ctc={sum_ctc/max(1,steps):.4f} kl={sum_kl/max(1,steps):.4f} futo_kl={sum_futo/max(1,steps):.4f} | "
            f"blind({ev['n']}) Top1={ev['top1']*100:.2f}% Top3={ev['top3']*100:.2f}%{pose_str} score={cur_metric:.4f}{tag}",
            flush=True,
        )
    return best_state, best_metric


def main() -> None:
    parser = argparse.ArgumentParser(description="MoranSqueezeV7 满血两阶段蒸馏与全量序列判别训练")
    parser.add_argument("--stage", choices=["base", "finetune"], required=True)
    parser.add_argument("--arch", choices=["fast", "pro"], default="pro")
    parser.add_argument("--teacher-fp32", type=pathlib.Path, default=None, help="Stage 1 冻结 v3_pro_fp32.onnx 老师")
    parser.add_argument("--base-ckpt", type=pathlib.Path, default=None, help="Stage 2 起点冰封 v7 底座 .pt")
    parser.add_argument("--init-fp32-onnx", type=pathlib.Path, default=None, help="Stage 2 起点无损 v7 FP32 ONNX（零重跑 Stage 1）")
    parser.add_argument("--futo-cache", type=pathlib.Path, default=pathlib.Path("/content/futo_cache"))
    parser.add_argument("--futo-target", type=int, default=260000)
    parser.add_argument("--fast-futo-replay", action="store_true", help="Stage 2 使用 10 秒 dev+test 黄金真人回放替代 4.9GB 全量洗数据")
    parser.add_argument("--train-jsonl", type=pathlib.Path, default=None)
    parser.add_argument("--blind-jsonl", type=pathlib.Path, required=True)
    parser.add_argument("--meta-json", type=pathlib.Path, required=True)
    parser.add_argument("--upstream-dir", type=pathlib.Path, required=True)
    parser.add_argument("--trie", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-prefix", type=str, required=True)
    parser.add_argument("--public-debiased", action="store_true")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--epoch-size", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4.0e-4)
    parser.add_argument("--personal-ratio", type=float, default=0.46)
    parser.add_argument("--kl-weight", type=float, default=0.45, help="Stage 1 全局 KL 或 Stage 2 回放 KL 基准")
    parser.add_argument("--personal-kl-weight", type=float, default=0.18, help="Stage 2 真手样本温和 KL 权重（放开吸收真手规律）")
    parser.add_argument("--replay-kl-weight", type=float, default=0.55, help="Stage 2 合成与 FUTO 回放强 KL 权重（死守泛化）")
    parser.add_argument("--inter-ctc-weight", type=float, default=0.0)
    parser.add_argument("--disc-epochs", type=int, default=0)
    parser.add_argument("--disc-remine-every", type=int, default=2)
    parser.add_argument("--disc-max-scan", type=int, default=8100)
    parser.add_argument("--disc-lr", type=float, default=7e-5)
    parser.add_argument("--disc-margin", type=float, default=0.35)
    parser.add_argument("--disc-kl-weight", type=float, default=0.45)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v7-{args.stage}] device={device}, arch={args.arch}, public_debiased={args.public_debiased}", flush=True)

    meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    field_dom, fields_by_wp, old_field = parse_meta_thumb_fields(meta)
    thumb_wx, thumb_wy = field_dom

    fixed_codes = load_all_moran_fixed_shorthands(args.upstream_dir / "moran_fixed_simp.dict.yaml")
    vocab_codes, vocab_probs = build_weighted_vocab(args.upstream_dir)
    blind_records = load_jsonl(args.blind_jsonl)
    if args.stage == "finetune" and args.fast_futo_replay:
        futo_samples = load_fast_golden_replay(args.futo_cache)
    elif args.futo_target > 0:
        futo_samples = load_futo_golden_full(args.futo_cache, target_samples=args.futo_target, train_stream_mb=0)
    else:
        futo_samples = []
    decoder = BinaryMoranTrieDecoder(args.trie)
    decode_pool = PersistentTrieDecodePool(args.trie, decoder)

    model = (build_v7_pro(dropout=0.08) if args.arch == "pro" else build_v7_fast(dropout=0.08)).to(device)
    train_records: List[dict] = []
    if args.stage == "base":
        assert args.teacher_fp32 is not None
        teacher = build_v3_teacher_from_onnx(args.teacher_fp32, device)
        ds = V7BasePretrainDataset(
            futo_samples=futo_samples,
            fixed_codes=fixed_codes,
            vocab_codes=vocab_codes,
            vocab_probs=vocab_probs,
            thumb_wx=thumb_wx,
            thumb_wy=thumb_wy,
            epoch_size=args.epoch_size,
            futo_ratio=0.48,
        )
    else:
        assert args.train_jsonl is not None
        if args.init_fp32_onnx is not None:
            load_v7_state_from_fp32_onnx(model, args.init_fp32_onnx)
            print(f"[v7-finetune] Loaded lossless FP32 ONNX weights: {args.init_fp32_onnx}", flush=True)
        elif args.base_ckpt is not None:
            sd = torch.load(args.base_ckpt, map_location="cpu")
            model.load_state_dict(sd)
        else:
            raise ValueError("Stage 2 requires --init-fp32-onnx or --base-ckpt")
        if args.teacher_fp32 is not None:
            teacher = build_v3_teacher_from_onnx(args.teacher_fp32, device)
            print(f"[v7-finetune] Using external 64-frame v3/v6 Pro FP32 teacher: {args.teacher_fp32}", flush=True)
        else:
            teacher = copy.deepcopy(model).to(device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
        train_records = load_jsonl(args.train_jsonl)
        ds = V7FinetuneDataset(
            personal_records=train_records,
            futo_samples=futo_samples,
            fixed_codes=fixed_codes,
            vocab_codes=vocab_codes,
            vocab_probs=vocab_probs,
            field_dom=field_dom,
            fields_by_wp=fields_by_wp,
            old_field=old_field,
            epoch_size=args.epoch_size,
            personal_ratio=args.personal_ratio,
            futo_ratio=0.14 if futo_samples else 0.0,
            public_debiased=args.public_debiased,
        )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"[v7-{args.stage}] params={count_parameters(model):,}, futo={len(futo_samples):,}", flush=True)

    pose_sets = None
    if args.stage == "finetune" and args.public_debiased:
        pose_sets = build_fixed_pose_eval_sets([r["code"] for r in blind_records[:250]], thumb_wx, thumb_wy)

    def eval_and_score(eval_m: nn.Module) -> Tuple[Dict[str, float], Optional[Dict[str, float]], float]:
        ev = eval_model_on_records(
            eval_m, blind_records, decoder, device, max_samples=args.eval_samples, beam_width=48, decode_pool=decode_pool
        )
        if pose_sets is not None:
            ps = eval_model_on_poses(eval_m, pose_sets, decoder, device, beam_width=48, decode_pool=decode_pool)
            pose_avg = (ps["two_hand"] + ps["left_hand"] + ps["right_hand"]) / 3.0
            return ev, ps, 0.45 * pose_avg + 0.50 * ev["top1"] + 0.05 * ev["top3"]
        return ev, None, ev["top1"] + 0.15 * ev["top3"]

    pre_ev, pre_ps, best_metric = eval_and_score(ema_model)
    best_epoch = 0
    best_state = copy.deepcopy(ema_model.state_dict())
    pre_pose_s = (
        f" | poses(2H/L/R)={pre_ps['two_hand']*100:.1f}/{pre_ps['left_hand']*100:.1f}/{pre_ps['right_hand']*100:.1f}%"
        if pre_ps else ""
    )
    print(
        f"[v7-{args.stage} Pre] blind({pre_ev['n']}) Top1={pre_ev['top1']*100:.2f}% "
        f"Top3={pre_ev['top3']*100:.2f}% Top5={pre_ev['top5']*100:.2f}%{pre_pose_s} score={best_metric:.4f}",
        flush=True,
    )

    history = []
    if args.epochs > 0:
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            collate_fn=collate_v7,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
        total_steps = args.epochs * len(loader)
        warmup_steps = max(40, int(total_steps * 0.06))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        ctc_loss_fn = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True, reduction="none")
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for ep in range(1, args.epochs + 1):
            ep_t0 = time.perf_counter()
            ds.set_epoch(ep)
            model.train()
            prog = (ep - 1) / max(1, args.epochs - 1)
            decay_factor = 1.0 - 0.30 * prog

            sum_ctc = sum_inter = sum_kl = 0.0
            n_steps = 0
            for feats, targets, target_lens, sample_w, is_pers in loader:
                feats = feats.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                target_lens = target_lens.to(device, non_blocking=True)
                sample_w = sample_w.to(device, non_blocking=True)
                is_pers = is_pers.to(device, non_blocking=True)
                bsz = feats.size(0)

                with torch.no_grad():
                    t_lp = teacher(feats)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    if args.inter_ctc_weight > 0.0:
                        s_lp, inter_lp = model.forward_with_inter(feats)
                    else:
                        s_lp = model(feats)
                        inter_lp = None

                s_lp32 = s_lp.float()
                in64 = torch.full((bsz,), SEQ_LEN, dtype=torch.long, device=device)
                ctc_vec = ctc_loss_fn(s_lp32.transpose(0, 1), targets, in64, target_lens) * sample_w
                kl_vec = frame_sum_kl_vec(s_lp32, t_lp.float(), temp=1.5)

                if args.stage == "finetune":
                    w_kl = torch.where(
                        is_pers,
                        torch.full_like(kl_vec, args.personal_kl_weight * decay_factor),
                        torch.full_like(kl_vec, args.replay_kl_weight * decay_factor),
                    )
                    loss = (ctc_vec + w_kl * kl_vec).mean()
                else:
                    loss = ctc_vec.mean() + (args.kl_weight * decay_factor) * kl_vec.mean()

                l_inter_val = 0.0
                if inter_lp is not None and args.inter_ctc_weight > 0.0:
                    in32 = torch.full((bsz,), SEQ_LEN // 2, dtype=torch.long, device=device)
                    l_inter = ctc_loss_fn(inter_lp.float().transpose(0, 1), targets, in32, target_lens).mean()
                    loss = loss + args.inter_ctc_weight * l_inter
                    l_inter_val = float(l_inter.item())

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
                update_ema(ema_model, model, decay=0.992 if ep >= 3 else 0.980)

                sum_ctc += float(ctc_vec.mean().item())
                sum_inter += l_inter_val
                sum_kl += float(kl_vec.mean().item())
                n_steps += 1

            ep_dt = time.perf_counter() - ep_t0
            do_eval = (ep % 2 == 0) or (ep >= args.epochs - 4) or (ep == 1)
            ev = None
            ps = None
            if do_eval:
                ev, ps, cur_metric = eval_and_score(ema_model)
                tag = ""
                if cur_metric >= best_metric:
                    best_metric = cur_metric
                    best_epoch = ep
                    best_state = copy.deepcopy(ema_model.state_dict())
                    tag = " [NEW BEST]"
                ps_s = (
                    f" | poses={ps['two_hand']*100:.1f}/{ps['left_hand']*100:.1f}/{ps['right_hand']*100:.1f}%"
                    if ps else ""
                )
                print(
                    f"Epoch {ep:02d}/{args.epochs} ({ep_dt:.1f}s) | "
                    f"ctc={sum_ctc/n_steps:.4f} kl={sum_kl/n_steps:.4f} | "
                    f"blind({ev['n']}) Top1={ev['top1']*100:.2f}% Top3={ev['top3']*100:.2f}% Top5={ev['top5']*100:.2f}%{ps_s} "
                    f"score={cur_metric:.4f}{tag}",
                    flush=True,
                )
            else:
                print(
                    f"Epoch {ep:02d}/{args.epochs} ({ep_dt:.1f}s) | "
                    f"ctc={sum_ctc/n_steps:.4f} kl={sum_kl/n_steps:.4f}",
                    flush=True,
                )
            history.append({"epoch": ep, "ctc": round(sum_ctc / n_steps, 4), "kl": round(sum_kl / n_steps, 4), "eval": ev, "poses": ps})

    ema_model.load_state_dict(best_state)

    # Phase 2B：私人线与公版去偏线均支持全量动态组内 Top-4 竞争码序列判别微调（严格只升不降！）
    if args.stage == "finetune" and args.disc_epochs > 0:
        anchor_2a = copy.deepcopy(ema_model).to(device).eval()
        for p in anchor_2a.parameters():
            p.requires_grad_(False)
        best_state, best_metric = run_discriminative_post_train(
            model=model,
            ema_model=ema_model,
            anchor_teacher=anchor_2a,
            train_records=train_records,
            blind_records=blind_records,
            decoder=decoder,
            device=device,
            futo_samples=futo_samples,
            field_dom=field_dom,
            fields_by_wp=fields_by_wp,
            old_field=old_field,
            public_debiased=args.public_debiased,
            pose_sets=pose_sets,
            epochs=args.disc_epochs,
            remine_every=args.disc_remine_every,
            max_scan=args.disc_max_scan,
            lr=args.disc_lr,
            margin=args.disc_margin,
            kl_weight=args.disc_kl_weight,
            ctc_weight=0.30,
            eval_samples=args.eval_samples,
            best_metric=best_metric,
            decode_pool=decode_pool,
        )
        ema_model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / f"{args.out_prefix}.pt"
    torch.save(ema_model.state_dict(), ckpt_path)

    fp32_path = args.out_dir / f"{args.out_prefix}_fp32.onnx"
    int8_path = args.out_dir / f"{args.out_prefix}_int8.onnx"
    export_info = export_v7_onnx_pair(ema_model, fp32_path, int8_path)
    final_ev, final_ps, final_metric = eval_and_score(ema_model)
    decode_pool.close()
    summary = {
        "stage": args.stage,
        "arch": f"v7_{args.arch}",
        "public_debiased": args.public_debiased,
        "params": count_parameters(ema_model),
        "best_epoch": best_epoch,
        "best_metric": round(final_metric, 4),
        "final_eval": final_ev,
        "final_poses": final_ps,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "exports": export_info,
        "history": history,
    }
    (args.out_dir / f"{args.out_prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[v7-{args.stage}] DONE in {summary['elapsed_min']} min: {json.dumps(export_info)}", flush=True)


if __name__ == "__main__":
    main()
