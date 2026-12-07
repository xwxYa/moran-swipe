#!/usr/bin/env python3
"""魔然词典 Trie 前缀掩码 CTC Beam Search 解码器（与 M1 词典索引完全热解耦）。

直接消费 M1 `scripts/build_lexicon.py` 产出的 `data/moran_swipe_lexicon.json`，
对任意输出逐帧 26 键 + blank 对数概率矩阵 `log_emissions [T, 27]`（或 `[T, 65]`）
执行严格受魔然合法编码前缀树约束的 CTC Prefix Beam Search，并融合魔然真实词频先验。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

LETTERS = "abcdefghijklmnopqrstuvwxyz"
LETTER_TO_IDX = {ch: i for i, ch in enumerate(LETTERS)}
NEG_INF = -1e30

FLAG_FIXED = 1
FLAG_FLY = 2
FLAG_MULTI = 4
FLAG_EXTRA = 8
FLAG_CHAR_AUX = 16


def logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF * 0.5:
        return b
    if b <= NEG_INF * 0.5:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class TrieNode:
    __slots__ = ("children", "entry", "max_log_w")

    def __init__(self) -> None:
        self.children: Dict[int, TrieNode] = {}
        # entry: (code, words_list, top_log_w, flags, fixed_count)
        self.entry: Optional[tuple] = None
        self.max_log_w: float = 0.0


class MoranTrieCtcDecoder:
    """魔然词典前缀树约束 CTC Beam Search 解码器。"""

    def __init__(self, lexicon: dict) -> None:
        self.meta = lexicon.get("meta", {})
        self.root = TrieNode()
        self.num_codes = 0

        for raw in lexicon.get("entries", []):
            code: str = raw[0]
            words = raw[1]
            top_log_w = float(raw[2])
            flags = int(raw[3])
            fixed_count = int(raw[4]) if len(raw) > 4 else 0

            node = self.root
            if top_log_w > node.max_log_w:
                node.max_log_w = top_log_w
            valid = True
            for ch in code:
                idx = LETTER_TO_IDX.get(ch)
                if idx is None:
                    valid = False
                    break
                nxt = node.children.get(idx)
                if nxt is None:
                    nxt = TrieNode()
                    node.children[idx] = nxt
                if top_log_w > nxt.max_log_w:
                    nxt.max_log_w = top_log_w
                node = nxt
            if valid:
                node.entry = (code, words, top_log_w, flags, fixed_count)
                self.num_codes += 1

    def decode(
        self,
        log_emissions: np.ndarray,
        *,
        beam_width: int = 80,
        top_k: int = 8,
        freq_weight: float = 0.45,
        fixed_bonus: float = 0.15,
        length_bonus: float = 0.0,
        char_aux_penalty: float = 0.35,
        topk_chars_per_step: int = 10,
    ) -> List[dict]:
        """对逐帧对数发射概率 `[T, V]`（前 26 列为 a..z，最后一列为 CTC blank）做 Trie 掩码束搜索。"""
        if log_emissions.ndim == 3:
            log_emissions = log_emissions[0]
        T, V = log_emissions.shape
        blank_idx = V - 1

        # beams: node -> (log_p_blank, log_p_non_blank, last_char_idx)
        # 用 id(node) 做键，避免字符串拼接开销
        beams: Dict[int, Tuple[TrieNode, float, float, int]] = {
            id(self.root): (self.root, 0.0, NEG_INF, -1)
        }

        for t in range(T):
            frame = log_emissions[t]
            lp_blank = float(frame[blank_idx])

            # 仅取当前帧概率最高的前 K 个字母做扩展，极速提效
            letter_scores = frame[:26]
            if topk_chars_per_step < 26:
                top_indices = np.argpartition(letter_scores, -topk_chars_per_step)[-topk_chars_per_step:]
                # 过滤极低发射概率的垃圾分支
                max_l = float(letter_scores[top_indices].max())
                active_chars = [
                    (int(c), float(letter_scores[c]))
                    for c in top_indices
                    if float(letter_scores[c]) >= max_l - 10.0
                ]
            else:
                active_chars = [(c, float(letter_scores[c])) for c in range(26)]

            next_beams: Dict[int, List] = {}

            def add_state(node: TrieNode, is_blank: bool, val: float, last_c: int) -> None:
                nid = id(node)
                st = next_beams.get(nid)
                if st is None:
                    if is_blank:
                        next_beams[nid] = [node, val, NEG_INF, last_c]
                    else:
                        next_beams[nid] = [node, NEG_INF, val, last_c]
                else:
                    if is_blank:
                        st[1] = logaddexp(st[1], val)
                    else:
                        st[2] = logaddexp(st[2], val)

            for _nid, (node, pb, pnb, last_c) in beams.items():
                p_total = logaddexp(pb, pnb)

                # 1) 发射 blank：停留在当前 Trie 节点
                add_state(node, True, p_total + lp_blank, last_c)

                # 2) 重复上一个非空字符：不前进 Trie 节点（CTC 折叠）
                if last_c >= 0 and pnb > NEG_INF * 0.5:
                    lp_same = float(letter_scores[last_c])
                    add_state(node, False, pnb + lp_same, last_c)

                # 3) 扩展合法 Trie 子节点（严格前缀掩码）
                children = node.children
                if not children:
                    continue
                for c_idx, lp_c in active_chars:
                    child = children.get(c_idx)
                    if child is None:
                        continue
                    if c_idx == last_c:
                        # 连续同字母编码（如 yxx、wkll）必须经过 blank 才能跨到下一个相同字母
                        if pb > NEG_INF * 0.5:
                            add_state(child, False, pb + lp_c, c_idx)
                    else:
                        add_state(child, False, p_total + lp_c, c_idx)

            # 按 CTC 总分 + 轻度启发式词频上界剪枝，保留 top beam_width
            if len(next_beams) > beam_width:
                scored = []
                for nid, st in next_beams.items():
                    ctc_p = logaddexp(st[1], st[2])
                    prune_score = ctc_p + 0.25 * freq_weight * st[0].max_log_w
                    scored.append((prune_score, nid, st))
                scored.sort(key=lambda x: x[0], reverse=True)
                beams = {nid: (st[0], st[1], st[2], st[3]) for _, nid, st in scored[:beam_width]}
            else:
                beams = {nid: (st[0], st[1], st[2], st[3]) for nid, st in next_beams.items()}

        # 汇总所有落在完整词条节点上的候选并展开排序（严格对齐电脑端魔然固顶顺位）
        word_best: Dict[str, dict] = {}
        for _nid, (node, pb, pnb, _lc) in beams.items():
            if node.entry is None:
                continue
            code, words, top_log_w, flags, fixed_count = node.entry
            ctc_score = logaddexp(pb, pnb)
            if ctc_score <= NEG_INF * 0.5:
                continue

            f_bonus = fixed_bonus if (flags & FLAG_FIXED) else 0.0
            aux_pen = char_aux_penalty if ((flags & FLAG_CHAR_AUX) and not (flags & FLAG_FIXED)) else 0.0
            code_base = ctc_score + freq_weight * top_log_w + f_bonus + length_bonus * len(code) - aux_pen

            fixed_keep = fixed_count if len(code) <= 3 else 0
            prev_fixed = code_base

            for wi, (word, weight) in enumerate(words):
                if wi < fixed_keep:
                    score = code_base - wi * 0.12
                    prev_fixed = score
                else:
                    log_w = math.log10(1.0 + max(1, weight))
                    natural = ctc_score + freq_weight * log_w + f_bonus + length_bonus * len(code) - aux_pen - (wi - fixed_keep + 1) * 0.18
                    score = min(prev_fixed - 0.14 - (wi - fixed_keep) * 0.14, natural) if fixed_keep > 0 else natural

                prev = word_best.get(word)
                if prev is None or score > prev["score"]:
                    word_best[word] = {
                        "word": word,
                        "code": code,
                        "score": float(score),
                        "ctc_score": float(ctc_score),
                        "flags": flags,
                    }

        ranked = sorted(word_best.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]
