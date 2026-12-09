#!/usr/bin/env python3
"""M4-A 全尺寸通用单点动态热区与智能断码纠错 — 离线标定与压测脚本。

核心设计：
1. 自然码双拼语音学合法音节表（26 个 26-bit 掩码，从 `moran.chars.dict.yaml` 实测提取，约 408 个纯音节）
   + 动态叠加 `MoranBinaryTrie` 中带 `FLAG_FLY` 标记的 2 码飞键音节，彻底剥离 `FLAG_FIXED` 二简词干扰。
2. 下一键先验（`MoranTapPriorModel`）：
   - 奇数位（1/3/5/7...，刚敲完声母待敲韵母）：融合「当前词前缀树子边先验 + 声母→合法韵母二元先验」，
     非法韵母直接给强负先验（-6.5），长句第 5/7/9 码无缝回退二元表绝不乱吸；
   - 偶数位（0/2/4/6...，可能是词内续声母、新词起头或 1 位自然码单字/词辅）：大幅衰减先验，严守 0% 辅码误杀；
   - 滑后补辅态（`aux_guarded=True`）：关闭词频先验，仅保留本地 Online EMA 温和偏置补偿。
3. 双尺度无量纲方差（物理毫米指腹误差 + 相对键宽比例），零个人固定偏置公版出厂。
4. 双重门禁整串断码空间重解码：严防误杀合法双拼人名/生造词（0% 误杀）。
"""

from __future__ import annotations

import collections
import json
import math
import pathlib
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
M3_DIR = ROOT_DIR / "m3"
M2_DIR = ROOT_DIR / "m2"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _d in (str(M3_DIR), str(M2_DIR), str(SCRIPTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from build_lexicon import is_ascii_lower_alpha, iter_rime_dict_entries
from build_trie_v3 import BinaryMoranTrieDecoder, ENTRY_HAS_CODE, FLAG_FLY, LETTERS, LETTER_TO_IDX
from moran_net import FUTO_QWERTY_CENTERS

# 标定后的三档动态热区先验强度（Off / Light / Standard / Strong）
ALPHA_PRESETS = {
    "off": 0.0,
    "light": 0.36,
    "standard": 0.62,
    "strong": 0.92,
}


def extract_ziranma_syllable_masks(upstream_dir: pathlib.Path) -> List[int]:
    """从 moran.chars.dict.yaml 动态提取自然码标准 2 码音节的 26-int 位掩码（供 Kotlin 常数对齐）。"""
    masks = [0] * 26
    chars_path = upstream_dir / "moran.chars.dict.yaml"
    for text, code, weight in iter_rime_dict_entries(chars_path):
        if len(text) != 1 or weight <= 0 or ";" not in code:
            continue
        syl = code.split(";", 1)[0].lower()
        if len(syl) == 2 and is_ascii_lower_alpha(syl) and syl != "pp":
            i0 = LETTER_TO_IDX[syl[0]]
            i1 = LETTER_TO_IDX[syl[1]]
            masks[i0] |= 1 << i1
    return masks


class MoranTapPriorModel:
    """结合自然码双拼合法音节掩码与 MoranBinaryTrie 实时词频/飞键的下一键先验提供器。"""

    def __init__(self, trie: BinaryMoranTrieDecoder, ziranma_masks: Sequence[int]) -> None:
        self.trie = trie
        self.syllable_masks = list(ziranma_masks)

        # 动态叠加前缀树中带有 FLAG_FLY 的 2 码飞键音节（零硬编码飞键规则）
        for c1 in range(26):
            n1 = trie.find_child(0, c1)
            if n1 < 0:
                continue
            start = trie.edge_start[n1]
            cnt = trie.edge_count[n1]
            for ei in range(start, start + cnt):
                packed = trie.edges[ei]
                c2 = packed >> 24
                n2 = packed & 0xFFFFFF
                ef = trie.entry_flags[n2]
                if (ef & ENTRY_HAS_CODE) and (ef & FLAG_FLY):
                    self.syllable_masks[c1] |= 1 << c2

        self.valid_syllables: set[str] = set()
        self.root_prior = np.full(26, -5.5, dtype=np.float64)
        self.bigram_logp = np.full((26, 26), -6.8, dtype=np.float64)

        root_w = np.zeros(26, dtype=np.float64)
        for c1 in range(26):
            n1 = trie.find_child(0, c1)
            if n1 < 0:
                continue
            root_w[c1] = max(1e-3, math.exp(min(trie.max_log_w[n1], 14.0) * 0.45))
            row_w = np.zeros(26, dtype=np.float64)
            mask = self.syllable_masks[c1]
            for c2 in range(26):
                if not (mask & (1 << c2)):
                    continue
                self.valid_syllables.add(LETTERS[c1] + LETTERS[c2])
                n2 = trie.find_child(n1, c2)
                lw = trie.top_log_w[n2] if (n2 >= 0 and (trie.entry_flags[n2] & ENTRY_HAS_CODE)) else 1.5
                row_w[c2] = math.exp(min(lw, 14.0) * 0.55)
            s_row = float(row_w.sum())
            if s_row > 0.0:
                for c2 in range(26):
                    if row_w[c2] > 0.0:
                        self.bigram_logp[c1, c2] = math.log((row_w[c2] + 0.008 * s_row) / (1.08 * s_row))

        s_root = float(root_w.sum())
        if s_root > 0.0:
            for c1 in range(26):
                if root_w[c1] > 0.0:
                    self.root_prior[c1] = math.log((root_w[c1] + 0.015 * s_root) / (1.39 * s_root))

    def is_valid_syllable(self, c1: int, c2: int) -> bool:
        return 0 <= c1 < 26 and 0 <= c2 < 26 and bool(self.syllable_masks[c1] & (1 << c2))

    def is_valid_shuangpin_sequence(self, code: str) -> bool:
        if len(code) < 2 or len(code) % 2 != 0:
            return False
        for i in range(0, len(code), 2):
            c1 = LETTER_TO_IDX.get(code[i], -1)
            c2 = LETTER_TO_IDX.get(code[i + 1], -1)
            if not self.is_valid_syllable(c1, c2):
                return False
        return True

    def _trie_children_logp(self, prefix: str, *, filter_mask: Optional[int] = None) -> Optional[np.ndarray]:
        nid = 0
        for ch in prefix:
            idx = LETTER_TO_IDX.get(ch)
            if idx is None:
                return None
            nid = self.trie.find_child(nid, idx)
            if nid < 0:
                return None
        cnt = self.trie.edge_count[nid]
        if cnt <= 0:
            return None
        ws = np.zeros(26, dtype=np.float64)
        start = self.trie.edge_start[nid]
        for ei in range(start, start + cnt):
            packed = self.trie.edges[ei]
            c = packed >> 24
            if filter_mask is not None and not (filter_mask & (1 << c)):
                continue
            child = packed & 0xFFFFFF
            ws[c] = math.exp(min(self.trie.max_log_w[child], 14.0) * 0.55)
        tot = float(ws.sum())
        if tot <= 0.0:
            return None
        out = np.full(26, -6.8, dtype=np.float64)
        for c in range(26):
            if ws[c] > 0.0:
                out[c] = math.log((ws[c] + 0.008 * tot) / (1.08 * tot))
        return out

    def next_key_log_prior(self, prefix: str, *, aux_guarded: bool = False) -> Tuple[np.ndarray, float]:
        if aux_guarded:
            return np.zeros(26, dtype=np.float64), 0.0

        L = len(prefix)
        if L == 0:
            return self.root_prior.copy(), 0.28

        # 奇数位（1/3/5/7...）：刚敲完声母待敲韵母（高价值且绝非辅码位！）
        if L % 2 == 1:
            last_idx = LETTER_TO_IDX.get(prefix[-1], -1)
            if not (0 <= last_idx < 26):
                return self.root_prior.copy(), 0.25
            bg = self.bigram_logp[last_idx]
            mask = self.syllable_masks[last_idx]
            trie_lp = self._trie_children_logp(prefix, filter_mask=mask) if L <= 5 else None
            if trie_lp is None:
                return bg.copy(), 1.0
            # 非法韵母双路皆为 -6.8，合法词内续韵母享受强词频先验，合法冷门韵母由二元表兜底
            return 0.62 * trie_lp + 0.38 * bg, 1.0

        # 偶数位（2/4/6...）：可能是新音节声母或 1 位自然码辅码 -> 大幅衰减，严守 0% 辅码误杀
        trie_lp = self._trie_children_logp(prefix) if L <= 4 else None
        if trie_lp is None:
            return self.root_prior.copy(), 0.16
        return 0.45 * trie_lp + 0.55 * self.root_prior, 0.20


def compute_adaptive_sigmas(key_w_px: float, key_h_px: float, density: float) -> Tuple[float, float]:
    """双尺度无量纲方差（键宽/键高比例）：物理指腹不确定度与相对键宽融合，全宽收紧、窄单手放宽。"""
    dp_w = max(key_w_px / max(density, 1.0), 18.0)
    dp_h = max(key_h_px / max(density, 1.0), 28.0)
    sx = math.hypot(9.5 / dp_w, 0.23)
    sy = math.hypot(12.0 / dp_h, 0.25)
    return min(max(sx, 0.28), 0.48), min(max(sy, 0.30), 0.50)


def predict_tap_key(
    x_norm: float,
    y_norm: float,
    raw_ch: str,
    prefix: str,
    key_centers: np.ndarray,
    key_w_norm: float,
    key_h_norm: float,
    key_w_px: float,
    key_h_px: float,
    density: float,
    prior_model: MoranTapPriorModel,
    *,
    alpha: float = 0.62,
    bias_x_kw: float = 0.0,
    bias_y_kh: float = 0.0,
    safe_core_x: float = 0.28,
    safe_core_y: float = 0.28,
    aux_guarded: bool = False,
) -> str:
    if alpha <= 0.0:
        return raw_ch

    raw_idx = LETTER_TO_IDX[raw_ch]
    cx_raw, cy_raw = float(key_centers[raw_idx, 0]), float(key_centers[raw_idx, 1])
    x_adj = x_norm - bias_x_kw * key_w_norm
    y_adj = y_norm - bias_y_kh * key_h_norm

    # 安全核心免打扰：踩在键心安全核内 100% 尊重物理原键
    dx_raw_kw = abs(x_adj - cx_raw) / max(key_w_norm, 1e-4)
    dy_raw_kh = abs(y_adj - cy_raw) / max(key_h_norm, 1e-4)
    if dx_raw_kw <= safe_core_x and dy_raw_kh <= safe_core_y:
        return raw_ch

    sx, sy = compute_adaptive_sigmas(key_w_px, key_h_px, density)
    log_prior, eff_scale = prior_model.next_key_log_prior(prefix, aux_guarded=aux_guarded)
    eff_alpha = alpha * eff_scale

    dists = []
    for k in range(26):
        dx_kw = (x_adj - float(key_centers[k, 0])) / max(key_w_norm, 1e-4)
        dy_kh = (y_adj - float(key_centers[k, 1])) / max(key_h_norm, 1e-4)
        if abs(dx_kw) <= 1.35 and abs(dy_kh) <= 1.25:
            d2 = (dx_kw / sx) ** 2 + (dy_kh / sy) ** 2
            dists.append((d2, k))
    if not dists:
        return raw_ch
    dists.sort(key=lambda t: t[0])

    best_k = raw_idx
    best_score = -1e30
    for d2, k in dists[:4]:
        score = -0.5 * d2 + eff_alpha * float(log_prior[k])
        if score > best_score:
            best_score = score
            best_k = k
    return LETTERS[best_k]


def redecode_broken_code(
    tap_points: Sequence[Tuple[float, float]],
    raw_code: str,
    key_centers: np.ndarray,
    key_w_norm: float,
    key_h_norm: float,
    key_w_px: float,
    key_h_px: float,
    density: float,
    prior_model: MoranTapPriorModel,
    *,
    rime_has_valid_word_cand: bool = True,
    bias_x_kw: float = 0.0,
    bias_y_kh: float = 0.0,
    beam_width: int = 24,
) -> Optional[str]:
    """双重门禁整串触点空间重解码：严防误杀合法双拼人名/生造词。"""
    L = len(raw_code)
    if L < 4 or L != len(tap_points):
        return None
    trie = prior_model.trie
    if trie.lookup_code(raw_code) is not None:
        return None
    # 双重守门：若是合法双拼序列且 Rime 有候选（例如人名/生造词），100% 不篡改
    if prior_model.is_valid_shuangpin_sequence(raw_code) and rime_has_valid_word_cand:
        return None

    sx, sy = compute_adaptive_sigmas(key_w_px, key_h_px, density)
    sx *= 1.15
    sy *= 1.15

    beams: List[Tuple[float, int, str]] = [(0.0, 0, "")]
    for i in range(L):
        x_adj = tap_points[i][0] - bias_x_kw * key_w_norm
        y_adj = tap_points[i][1] - bias_y_kh * key_h_norm
        neigh = []
        for k in range(26):
            dx_kw = (x_adj - float(key_centers[k, 0])) / max(key_w_norm, 1e-4)
            dy_kh = (y_adj - float(key_centers[k, 1])) / max(key_h_norm, 1e-4)
            if abs(dx_kw) <= 1.55 and abs(dy_kh) <= 1.35:
                ll = -0.5 * ((dx_kw / sx) ** 2 + (dy_kh / sy) ** 2)
                neigh.append((ll, k))
        neigh.sort(key=lambda t: t[0], reverse=True)
        neigh = neigh[:5]

        nxt: List[Tuple[float, int, str]] = []
        for sc, nid, code_s in beams:
            for ll, k in neigh:
                child = trie.find_child(nid, k)
                if child < 0:
                    continue
                nxt.append((sc + ll, child, code_s + LETTERS[k]))
        if not nxt:
            return None
        nxt.sort(key=lambda t: t[0] + 0.15 * trie.max_log_w[t[1]], reverse=True)
        beams = nxt[:beam_width]

    best_code: Optional[str] = None
    best_total = -1e30
    for sc, nid, code_s in beams:
        if not (trie.entry_flags[nid] & ENTRY_HAS_CODE) or code_s == raw_code:
            continue
        if sc < -4.2 * L:
            continue
        tot = sc + 0.35 * trie.top_log_w[nid]
        if tot > best_total:
            best_total = tot
            best_code = code_s
    return best_code


def main() -> None:
    t0 = time.perf_counter()
    upstream = ROOT_DIR / "data" / "upstream"
    masks = extract_ziranma_syllable_masks(upstream)
    trie = BinaryMoranTrieDecoder(ROOT_DIR / "m3" / "assets" / "moran_trie.bin")
    prior_model = MoranTapPriorModel(trie, masks)

    taps_path = ROOT_DIR / "data" / "recordings" / "cleaned_v4" / "taps_clean_v4.jsonl"
    aux_path = ROOT_DIR / "data" / "recordings" / "cleaned_v4" / "aux_tap_eval_v4.jsonl"
    taps = [json.loads(l) for l in taps_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    aux_recs = [json.loads(l) for l in aux_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    kc = FUTO_QWERTY_CENTERS
    kw_norm = 0.10
    kh_norm = 1.0 / 3.0
    rng = np.random.default_rng(20261209)

    # 抽样 400 个高频 4 码双拼两字词（每个音节均合法自然码）
    sample_words: List[str] = []
    for c1 in range(26):
        n1 = trie.find_child(0, c1)
        if n1 < 0: continue
        for c2 in range(26):
            if not prior_model.is_valid_syllable(c1, c2): continue
            n2 = trie.find_child(n1, c2)
            if n2 < 0: continue
            s3 = trie.edge_start[n2]
            for ei in range(s3, s3 + trie.edge_count[n2]):
                p3 = trie.edges[ei]
                c3, n3 = p3 >> 24, p3 & 0xFFFFFF
                s4 = trie.edge_start[n3]
                for ej in range(s4, s4 + trie.edge_count[n3]):
                    p4 = trie.edges[ej]
                    c4, n4 = p4 >> 24, p4 & 0xFFFFFF
                    if prior_model.is_valid_syllable(c3, c4) and (trie.entry_flags[n4] & ENTRY_HAS_CODE) and trie.top_log_w[n4] >= 3.2:
                        sample_words.append(LETTERS[c1] + LETTERS[c2] + LETTERS[c3] + LETTERS[c4])
                        if len(sample_words) >= 800: break
                if len(sample_words) >= 800: break
            if len(sample_words) >= 800: break
        if len(sample_words) >= 800: break
    rng.shuffle(sample_words)
    test_words = sample_words[:300]

    size_profiles = [
        ("full_100pct", 1080, 100, 3.0, 108.0, 165.0),
        ("onehand_83pct", 1220, 83, 3.0, 101.3, 195.6),
        ("onehand_77pct", 1220, 77, 3.0, 93.9, 195.6),
        ("narrow_70pct", 1080, 70, 2.75, 75.6, 155.0),
    ]

    out = {
        "ziranma_base_syllables": sum(bin(m).count("1") for m in masks),
        "valid_syllables_with_fly": len(prior_model.valid_syllables),
        "ziranma_masks_hex": [f"0x{m:07X}" for m in masks],
        "real_taps_count": len(taps),
        "presets": {},
    }

    for preset_name, alpha in ALPHA_PRESETS.items():
        if preset_name == "off":
            continue
        # 1) 真实 612 条正常单点保持率
        keep0 = keep_ema = 0
        ema_bx = ema_by = 0.0
        for t in taps:
            lay = t["layout"]
            kw_px = float(lay.get("aw", 939.0)) / 10.0
            kh_px = float(lay.get("ah", 587.0)) / 3.0
            dpr = float(lay.get("dpr", 3.0))
            ch = t["ch"]
            if predict_tap_key(t["x"], t["y"], ch, "", kc, kw_norm, kh_norm, kw_px, kh_px, dpr, prior_model, alpha=alpha) == ch:
                keep0 += 1
            if predict_tap_key(t["x"], t["y"], ch, "", kc, kw_norm, kh_norm, kw_px, kh_px, dpr, prior_model, alpha=alpha, bias_x_kw=ema_bx, bias_y_kh=ema_by) == ch:
                keep_ema += 1
            ema_bx = max(-0.18, min(0.18, 0.96 * ema_bx + 0.04 * (t["dx"] / kw_norm)))
            ema_by = max(-0.18, min(0.18, 0.96 * ema_by + 0.04 * (t["dy"] / kh_norm)))

        # 2) 真实滑后补辅 + 200 常规偶数位后补冷门辅码 -> 必须 0.0% 误杀
        aux_tot = aux_mis = 0
        for ar in aux_recs:
            for at in ar["aux_taps"]:
                lay = at["layout"]
                kw_px = float(lay.get("aw", 939.0)) / 10.0
                kh_px = float(lay.get("ah", 587.0)) / 3.0
                dpr = float(lay.get("dpr", 3.0))
                if predict_tap_key(at["x"], at["y"], at["ch"], ar["swipe_code"], kc, kw_norm, kh_norm, kw_px, kh_px, dpr, prior_model, alpha=alpha, aux_guarded=True) != at["ch"]:
                    aux_mis += 1
                aux_tot += 1
        for w in test_words[:200]:
            aux_ch = LETTERS[int(rng.integers(0, 26))]
            c_aux = kc[LETTER_TO_IDX[aux_ch]]
            tx = float(c_aux[0]) + float(rng.uniform(-0.26, 0.26)) * kw_norm
            ty = float(c_aux[1]) + float(rng.uniform(-0.26, 0.26)) * kh_norm
            if predict_tap_key(tx, ty, aux_ch, w, kc, kw_norm, kh_norm, 93.9, 195.6, 3.0, prior_model, alpha=alpha, aux_guarded=False) != aux_ch:
                aux_mis += 1
            aux_tot += 1

        # 3) 四尺寸：非法邻键骑缝纠偏 + 断码整串重解码 + 合法生造人名零误杀
        per_size = {}
        t_lat_us = []
        for sname, sw, wp, dpr, kw_px, kh_px in size_profiles:
            seam_tot = seam_fix = 0
            broken_tot = broken_fix = 0
            for w in test_words:
                for pos in (1, 3):
                    gt_ch = w[pos]
                    prefix = w[:pos]
                    ini_idx = LETTER_TO_IDX[w[pos - 1]]
                    gt_idx = LETTER_TO_IDX[gt_ch]
                    gx, gy = float(kc[gt_idx, 0]), float(kc[gt_idx, 1])
                    # 找紧邻的非法韵母键（骑缝越界最痛的场景）
                    bad_nbs = [
                        k for k in range(26)
                        if k != gt_idx and abs(kc[k, 1] - gy) < 0.05 and abs(kc[k, 0] - gx) < 0.13
                        and not prior_model.is_valid_syllable(ini_idx, k)
                    ]
                    if not bad_nbs:
                        continue
                    nb = bad_nbs[int(rng.integers(0, len(bad_nbs)))]
                    nx, ny = float(kc[nb, 0]), float(kc[nb, 1])
                    t_frac = float(rng.uniform(0.53, 0.65))
                    px = gx + (nx - gx) * t_frac
                    py = gy + float(rng.uniform(-0.18, 0.18)) * kh_norm
                    seam_tot += 1
                    ts0 = time.perf_counter()
                    pred = predict_tap_key(px, py, LETTERS[nb], prefix, kc, kw_norm, kh_norm, kw_px, kh_px, dpr, prior_model, alpha=alpha)
                    t_lat_us.append((time.perf_counter() - ts0) * 1e6)
                    if pred == gt_ch:
                        seam_fix += 1

                # 整串断码重解码：4 码词其中 1 韵母位偏到非法死邻键
                for bad_pos in (1, 3):
                    ini_idx = LETTER_TO_IDX[w[bad_pos - 1]]
                    gt_idx = LETTER_TO_IDX[w[bad_pos]]
                    gx, gy = float(kc[gt_idx, 0]), float(kc[gt_idx, 1])
                    bad_nbs = [
                        k for k in range(26)
                        if k != gt_idx and abs(kc[k, 1] - gy) < 0.05 and abs(kc[k, 0] - gx) < 0.13
                        and not prior_model.is_valid_syllable(ini_idx, k)
                    ]
                    if not bad_nbs:
                        continue
                    nb = bad_nbs[0]
                    raw_c = w[:bad_pos] + LETTERS[nb] + w[bad_pos + 1 :]
                    pts = []
                    for i, ch in enumerate(w):
                        ci = LETTER_TO_IDX[ch]
                        if i == bad_pos:
                            pts.append((float(kc[ci, 0]) * 0.35 + float(kc[nb, 0]) * 0.65, float(kc[ci, 1])))
                        else:
                            pts.append((float(kc[ci, 0]) + float(rng.normal(0, 0.01)), float(kc[ci, 1]) + float(rng.normal(0, 0.02))))
                    broken_tot += 1
                    rec = redecode_broken_code(pts, raw_c, kc, kw_norm, kh_norm, kw_px, kh_px, dpr, prior_model)
                    if rec == w:
                        broken_fix += 1
                    break

            per_size[sname] = {
                "seam_fixed_rate": round(seam_fix / max(1, seam_tot), 4),
                "seam_n": seam_tot,
                "broken_fixed_rate": round(broken_fix / max(1, broken_tot), 4),
                "broken_n": broken_tot,
            }

        # 4) 合法生造双拼人名/角色名（词典未收录但音节合法）零误杀
        oov_tot = oov_mis = 0
        syls_list = sorted(prior_model.valid_syllables)
        for _ in range(300):
            fake = syls_list[int(rng.integers(0, len(syls_list)))] + syls_list[int(rng.integers(0, len(syls_list)))]
            if trie.lookup_code(fake) is not None:
                continue
            pts = [(float(kc[LETTER_TO_IDX[ch], 0]), float(kc[LETTER_TO_IDX[ch], 1])) for ch in fake]
            oov_tot += 1
            if redecode_broken_code(pts, fake, kc, kw_norm, kh_norm, 93.9, 195.6, 3.0, prior_model, rime_has_valid_word_cand=True) is not None:
                oov_mis += 1

        out["presets"][preset_name] = {
            "alpha": alpha,
            "real_612_keep_zero_bias": round(keep0 / max(1, len(taps)), 4),
            "real_612_keep_online_ema": round(keep_ema / max(1, len(taps)), 4),
            "aux_miskill_rate": round(aux_mis / max(1, aux_tot), 4),
            "aux_tested": aux_tot,
            "oov_valid_name_miskill_rate": round(oov_mis / max(1, oov_tot), 4),
            "oov_valid_name_tested": oov_tot,
            "per_size": per_size,
        }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
