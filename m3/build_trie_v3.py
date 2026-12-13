#!/usr/bin/env python3
"""M3 紧凑全量魔然二进制前缀树编译器（`moran_trie.bin`）与同口径验证解码器。

设计目标：
1. 严格只读 `data/upstream/`（或用户指定的 Rime 魔然目录），绝不污染上游词库。
2. 词库编译层与神经网络 100% 热解耦：后续魔然词库更新时，只需 3~6 秒重编 `moran_trie.bin`
   推送至手机即可生效，零代码改动、零模型重训。
3. 完整覆盖：
   - `moran_fixed_simp.dict.yaml` 全部 95,114 个纯字母 2~5 码简写（含 `cx/hm/ejw/smdb/tldw/ptsf/abhx`）
   - `moran.chars.dict.yaml` 全量自然码两码音节（含动态飞键展开）
   - `moran.base` / `moran.words` / `moran.computer` / `moran.moe` / `moran.tencent` 高频 2/3/4 字词全双拼
   - 动态解析 `moran.yaml` + `moran_defs.yaml` 飞键规则（如 `qx->qo`, `xq->xo`, `wz->wk`）
4. 二进制格式 `MRTRIE01`（56 字节小端文件头 + 16 字节定长节点 + 4 字节压缩边表 + UTF-8 首选预览词池），
   在 Android 端以纯原始数组零 GC 加载（<30 ms），单次 CTC 束搜索解码 < 2 ms。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_lexicon import (
    FLAG_CHAR_AUX,
    FLAG_EXTRA,
    FLAG_FIXED,
    FLAG_FLY,
    FLAG_MULTI,
    expand_syllables_with_fly,
    is_ascii_lower_alpha,
    iter_rime_dict_entries,
    parse_enabled_fly_rules,
    scale_char_weight_for_swipe,
)

MAGIC = b"MRTRIE01"
HEADER_FMT = "<8sIIIIII3f3f"  # 8 + 24 + 24 = 56 bytes
HEADER_SIZE = struct.calcsize(HEADER_FMT)
NODE_FMT = "<IBBHHHI"  # 4 + 1 + 1 + 2 + 2 + 2 + 4 = 16 bytes
NODE_SIZE = struct.calcsize(NODE_FMT)
EDGE_FMT = "<I"  # 4 bytes: (char_idx << 24) | child_node_id

ENTRY_HAS_CODE = 0x80
FLAG_SYLLABLE = 0x40  # 魔然 moran.chars 合法两码双拼音节（含动态飞键展开），供开放双拼副轨零硬编码动态加载
FLAG_SHORT4 = 0x20  # 独占 4~5 码简写/成语标记（给温和克制分，防抢常见两字全拼）

LETTERS = "abcdefghijklmnopqrstuvwxyz"
LETTER_TO_IDX = {ch: i for i, ch in enumerate(LETTERS)}
NEG_INF = -1e30

# 默认采用 275 条净洗真手重拟合的 2D 拇指空间畸变场（来自 models/v3/deploy_summary.json）
DEFAULT_DEPLOY_THUMB_WX = (0.026447577260178386, -0.04401073961853, 0.008219223156046765)
DEFAULT_DEPLOY_THUMB_WY = (0.09721697485522848, -0.08758786625810164, -0.0258041132681907)


class _CodeRecord:
    __slots__ = ("code", "preview", "top_weight", "flags", "fixed_preview")

    def __init__(self, code: str, preview: str, top_weight: float, flags: int, fixed_preview: bool = False) -> None:
        self.code = code
        self.preview = preview
        self.top_weight = top_weight
        self.flags = flags
        self.fixed_preview = fixed_preview


def _is_cjk_word(s: str) -> bool:
    if not s:
        return False
    for ch in s:
        o = ord(ch)
        if not (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF):
            return False
    return True


def _load_thumb_field(summary_path: pathlib.Path) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    if summary_path.is_file():
        try:
            d = json.loads(summary_path.read_text(encoding="utf-8"))
            tf = d.get("thumb_field_dominant") or d.get("audit", {}).get("thumb_field", {})
            wx = tf.get("wx")
            wy = tf.get("wy")
            if isinstance(wx, list) and len(wx) == 3 and isinstance(wy, list) and len(wy) == 3:
                return (float(wx[0]), float(wx[1]), float(wx[2])), (float(wy[0]), float(wy[1]), float(wy[2]))
        except Exception:
            pass
    return DEFAULT_DEPLOY_THUMB_WX, DEFAULT_DEPLOY_THUMB_WY


def collect_moran_codes(
    upstream_dir: pathlib.Path,
    *,
    max_2char_base: int = 300000,
    max_3char_base: int = 50000,
    max_4char_base: int = 65000,
    max_extra_words: int = 35000,
) -> Tuple[Dict[str, _CodeRecord], dict]:
    """扫描上游全套魔然词典，聚合完整合法滑行编码表（保留全部 95,114 条简写）。"""
    t0 = time.perf_counter()
    fly_rules = parse_enabled_fly_rules(upstream_dir)
    fly_map: Dict[str, List[str]] = collections.defaultdict(list)
    for src, dst in fly_rules:
        if dst not in fly_map[src]:
            fly_map[src].append(dst)

    stats = collections.Counter()
    records: Dict[str, _CodeRecord] = {}

    def register(
        code: str,
        preview: str,
        weight: float,
        flags: int,
        *,
        is_fixed_primary: bool = False,
        clear_short4_if_regular: bool = False,
    ) -> None:
        if len(code) < 2 or len(code) > 10 or not is_ascii_lower_alpha(code):
            return
        rec = records.get(code)
        if rec is None:
            records[code] = _CodeRecord(code, preview, weight, flags, fixed_preview=is_fixed_primary)
            return
        # 常规词（非独占四码简写）撞码时，清除 FLAG_SHORT4 且以更高权重优先
        if clear_short4_if_regular:
            rec.flags &= ~FLAG_SHORT4
        if not (flags & FLAG_CHAR_AUX):
            rec.flags &= ~FLAG_CHAR_AUX
        rec.flags |= (flags & (FLAG_FIXED | FLAG_FLY | FLAG_MULTI | FLAG_EXTRA | FLAG_SYLLABLE))
        if is_fixed_primary and not rec.fixed_preview:
            rec.preview = preview
            rec.fixed_preview = True
        elif not rec.fixed_preview and weight > rec.top_weight:
            rec.preview = preview
        if weight > rec.top_weight:
            rec.top_weight = weight

    # 1) moran.chars：全量两码音节 + 单字词频索引
    char_syl_freq: Dict[Tuple[str, str], int] = {}
    char_max_freq: Dict[str, int] = {}
    syl_top_char: Dict[str, Tuple[str, int]] = {}

    chars_path = upstream_dir / "moran.chars.dict.yaml"
    if chars_path.exists():
        for text, code, weight in iter_rime_dict_entries(chars_path):
            if len(text) != 1 or weight <= 0 or not code:
                continue
            semi = code.find(";")
            if semi != 2:
                continue
            syl = code[:2].lower()
            if syl == "pp" or not is_ascii_lower_alpha(syl):
                continue
            k = (text, syl)
            if weight > char_syl_freq.get(k, 0):
                char_syl_freq[k] = weight
            if weight > char_max_freq.get(text, 0):
                char_max_freq[text] = weight
            prev = syl_top_char.get(syl)
            if prev is None or weight > prev[1]:
                syl_top_char[syl] = (text, weight)
        for syl, (ch, w) in syl_top_char.items():
            sw = scale_char_weight_for_swipe(w)
            for expanded, is_fly in expand_syllables_with_fly([syl], fly_map):
                fl = FLAG_SYLLABLE | (FLAG_FLY if is_fly else 0)
                register(expanded, ch, sw * (0.92 if is_fly else 1.0), fl, clear_short4_if_regular=True)
                stats["syl_2key"] += 1

    # 2) moran.base：建立全量词频真值表 + 全量 2 字词（含权重 0 温和底权补录）+ 高频 3/4 字词全双拼
    word_freq: Dict[str, int] = {}
    buckets: Dict[int, List[Tuple[int, str, Tuple[str, ...]]]] = {2: [], 3: [], 4: []}
    zero_weight_2char: List[Tuple[str, Tuple[str, ...]]] = []

    base_path = upstream_dir / "moran.base.dict.yaml"
    if base_path.exists():
        for text, code, weight in iter_rime_dict_entries(base_path):
            if not text or not code:
                continue
            if weight > word_freq.get(text, 0):
                word_freq[text] = weight
            wlen = len(text)
            if wlen not in buckets:
                continue
            if weight <= 0 and wlen != 2:
                continue
            if not _is_cjk_word(text):
                continue
            parts = code.split()
            if len(parts) != wlen:
                continue
            syls = []
            ok = True
            for p in parts:
                s = p.split(";", 1)[0].lower()
                if len(s) != 2 or not is_ascii_lower_alpha(s):
                    ok = False
                    break
                syls.append(s)
            if ok:
                if weight > 0:
                    buckets[wlen].append((weight, text, tuple(syls)))
                elif wlen == 2:
                    zero_weight_2char.append((text, tuple(syls)))

    limits = {2: max_2char_base, 3: max_3char_base, 4: max_4char_base}
    for wlen, lim in limits.items():
        rows = buckets[wlen]
        rows.sort(key=lambda x: x[0], reverse=True)
        for w, text, syls in rows[:lim]:
            for expanded, is_fly in expand_syllables_with_fly(syls, fly_map):
                fl = (FLAG_FLY if is_fly else 0) | (FLAG_MULTI if wlen >= 3 else 0)
                register(expanded, text, float(w) * (0.92 if is_fly else 1.0), fl, clear_short4_if_regular=True)
                stats[f"base_{wlen}char"] += 1

    # 补录 moran.base 中权重为 0 的合法两字词（如 落手 loub），仅补未收录码并给温和极低底权 8.0，绝不抢占高频词
    for text, syls in zero_weight_2char:
        for expanded, is_fly in expand_syllables_with_fly(syls, fly_map):
            if expanded not in records:
                fl = FLAG_FLY if is_fly else 0
                register(expanded, text, 8.0 * (0.92 if is_fly else 1.0), fl, clear_short4_if_regular=True)
                stats["base_2char_zero_added"] += 1

    # 3) 扩展词库（words / computer / moe / tencent）：补充词频表 + 精选高价值新词与四字成语
    extra_candidates: List[Tuple[float, str, Tuple[str, ...]]] = []
    extra_specs = [
        ("moran.words.dict.yaml", 1.15),
        ("moran.computer.dict.yaml", 1.10),
        ("moran.moe.dict.yaml", 0.90),
        ("moran.tencent.dict.yaml", 0.75),
    ]
    for fname, scale in extra_specs:
        epath = upstream_dir / fname
        if not epath.exists():
            continue
        for text, code, weight in iter_rime_dict_entries(epath):
            if not text or not code:
                continue
            eff_w = max(weight, 50)
            if eff_w > word_freq.get(text, 0):
                word_freq[text] = eff_w
            wlen = len(text)
            if wlen < 2 or wlen > 4 or not _is_cjk_word(text):
                continue
            parts = code.split()
            if len(parts) != wlen:
                continue
            syls = []
            ok = True
            for p in parts:
                s = p.split(";", 1)[0].lower()
                if len(s) != 2 or not is_ascii_lower_alpha(s):
                    ok = False
                    break
                syls.append(s)
            if ok:
                extra_candidates.append((eff_w * scale, text, tuple(syls)))

    extra_candidates.sort(key=lambda x: x[0], reverse=True)
    extra_added = 0
    for w, text, syls in extra_candidates:
        if extra_added >= max_extra_words:
            break
        base_code = "".join(syls)
        if base_code in records and records[base_code].top_weight >= w:
            continue
        for expanded, is_fly in expand_syllables_with_fly(syls, fly_map):
            fl = FLAG_EXTRA | (FLAG_FLY if is_fly else 0) | (FLAG_MULTI if len(text) >= 3 else 0)
            register(expanded, text, w * (0.92 if is_fly else 1.0), fl, clear_short4_if_regular=True)
        extra_added += 1
    stats["extra_words_added"] = extra_added

    # 4) moran_fixed_simp.dict.yaml：完整收录全部 95,114 个纯字母 2~5 码简写（零删减！）
    fixed_path = upstream_dir / "moran_fixed_simp.dict.yaml"
    fixed_seen_first: set[str] = set()
    if fixed_path.exists():
        for text, raw_code, _weight in iter_rime_dict_entries(fixed_path):
            code = raw_code.strip().lower()
            if len(code) < 2 or len(code) > 6 or not is_ascii_lower_alpha(code) or not text:
                continue
            is_first = code not in fixed_seen_first
            fixed_seen_first.add(code)

            if len(code) <= 3:
                # 1~3 码严格遵循电脑端固顶首词（如 uh->上, ys->用, cx->操作系统, hm->还没有, yxx->一些, ejw->二进制文件）
                if len(text) == 1:
                    raw_cw = char_syl_freq.get((text, code[:2]), char_max_freq.get(text, 200))
                    est_w = scale_char_weight_for_swipe(raw_cw)
                    is_aux_char = (len(code) == 3)
                    fl = FLAG_FIXED | (FLAG_CHAR_AUX if is_aux_char else 0)
                else:
                    est_w = float(max(word_freq.get(text, 0), 3000 if len(code) == 2 else 1500))
                    fl = FLAG_FIXED
                register(code, text, est_w, fl, is_fixed_primary=is_first, clear_short4_if_regular=(len(code) == 2))
                stats[f"fixed_{len(code)}key"] += 1
            else:
                # 4~6 码全量简写与成语（如 smdb/tldw/ptsf/abhx）：全部保留在树中
                # 若该码未被高频两字全双拼占据，则标记 FLAG_SHORT4 给克制先验分，防抢常见两字词
                existed_regular = (code in records) and not (records[code].flags & FLAG_SHORT4)
                wf = float(word_freq.get(text, 0))
                if existed_regular:
                    # 重码：保持已有常规词（Rime 会按魔然规则自动排首）
                    stats["fixed_4plus_collide"] += 1
                else:
                    # 独占简写/四码成语：用温和压缩后的词频（上限约对应 log10=3.4），既能滑准必出又不压常规高频两字词
                    est_w = min(2500.0, max(120.0, wf ** 0.55 if wf > 0 else 280.0))
                    fl = FLAG_FIXED | FLAG_SHORT4
                    register(code, text, est_w, fl, is_fixed_primary=is_first)
                    stats["fixed_4plus_unique"] += 1

    elapsed = time.perf_counter() - t0
    meta = {
        "fly_rules": fly_rules,
        "total_codes": len(records),
        "elapsed_s": round(elapsed, 2),
        "stats": dict(stats),
    }
    return records, meta


def compile_binary_trie(
    records: Dict[str, _CodeRecord],
    out_path: pathlib.Path,
    thumb_wx: Tuple[float, float, float] = DEFAULT_DEPLOY_THUMB_WX,
    thumb_wy: Tuple[float, float, float] = DEFAULT_DEPLOY_THUMB_WY,
) -> dict:
    """将全量编码表编译为紧凑平面二进制 `MRTRIE01` 文件。"""
    t0 = time.perf_counter()

    # 1) 构建内存 Trie（按字典序插入以优化局部性）
    # 每个节点: [children_dict, entry_flags, top_log_w_q16, max_log_w_q16, preview_bytes]
    nodes: List[list] = [[{}, 0, 0, 0, b""]]

    for code in sorted(records.keys()):
        rec = records[code]
        top_log_w = math.log10(1.0 + max(1.0, rec.top_weight))
        top_q16 = max(1, min(65535, int(round(top_log_w * 1000.0))))

        nid = 0
        if top_q16 > nodes[0][3]:
            nodes[0][3] = top_q16
        for ch in code:
            c_idx = LETTER_TO_IDX[ch]
            nxt = nodes[nid][0].get(c_idx)
            if nxt is None:
                nxt = len(nodes)
                nodes[nid][0][c_idx] = nxt
                nodes.append([{}, 0, 0, 0, b""])
            nid = nxt
            if top_q16 > nodes[nid][3]:
                nodes[nid][3] = top_q16

        nodes[nid][1] = ENTRY_HAS_CODE | (rec.flags & 0x7F)
        nodes[nid][2] = top_q16
        nodes[nid][4] = rec.preview.encode("utf-8")[:255]

    # 2) BFS 重排节点顺序（让同层热门浅节点紧挨在数组最前端，大幅提升手机 CPU 缓存命中率）
    old_to_new = [-1] * len(nodes)
    bfs_order: List[int] = [0]
    old_to_new[0] = 0
    head = 0
    while head < len(bfs_order):
        u = bfs_order[head]
        head += 1
        for c_idx in sorted(nodes[u][0].keys()):
            v = nodes[u][0][c_idx]
            if old_to_new[v] < 0:
                old_to_new[v] = len(bfs_order)
                bfs_order.append(v)

    num_nodes = len(bfs_order)
    edges_packed: List[int] = []
    str_pool = bytearray()
    node_blob = bytearray(num_nodes * NODE_SIZE)

    for new_id, old_id in enumerate(bfs_order):
        ch_map, e_flags, top_q16, max_q16, prev_bytes = nodes[old_id]
        edge_start = len(edges_packed)
        edge_count = len(ch_map)
        for c_idx in sorted(ch_map.keys()):
            child_new = old_to_new[ch_map[c_idx]]
            edges_packed.append(((c_idx & 0xFF) << 24) | (child_new & 0xFFFFFF))

        if prev_bytes:
            prev_off = len(str_pool)
            prev_len = len(prev_bytes)
            str_pool.extend(prev_bytes)
        else:
            prev_off = 0
            prev_len = 0

        struct.pack_into(
            NODE_FMT,
            node_blob,
            new_id * NODE_SIZE,
            edge_start,
            edge_count,
            e_flags,
            prev_len,
            top_q16,
            max_q16,
            prev_off,
        )

    edge_blob = struct.pack(f"<{len(edges_packed)}I", *edges_packed)
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        num_nodes,
        len(edges_packed),
        len(records),
        len(str_pool),
        0,
        0,
        thumb_wx[0],
        thumb_wx[1],
        thumb_wx[2],
        thumb_wy[0],
        thumb_wy[1],
        thumb_wy[2],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header)
        fh.write(node_blob)
        fh.write(edge_blob)
        fh.write(str_pool)

    file_bytes = out_path.stat().st_size
    return {
        "out_path": str(out_path),
        "num_nodes": num_nodes,
        "num_edges": len(edges_packed),
        "num_codes": len(records),
        "str_pool_bytes": len(str_pool),
        "file_bytes": file_bytes,
        "file_mb": round(file_bytes / (1024 * 1024), 2),
        "pack_s": round(time.perf_counter() - t0, 2),
        "thumb_wx": list(thumb_wx),
        "thumb_wy": list(thumb_wy),
    }


class BinaryMoranTrieDecoder:
    """与 Android Kotlin 版 1:1 逻辑对齐的 `MRTRIE01` 二进制前缀树 CTC 解码器。"""

    def __init__(self, bin_path: pathlib.Path) -> None:
        raw = bin_path.read_bytes()
        magic, num_nodes, num_edges, num_codes, str_bytes, _r0, _r1, wx0, wx1, wx2, wy0, wy1, wy2 = struct.unpack_from(
            HEADER_FMT, raw, 0
        )
        if magic != MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        self.num_nodes = num_nodes
        self.num_edges = num_edges
        self.num_codes = num_codes
        self.thumb_wx = (wx0, wx1, wx2)
        self.thumb_wy = (wy0, wy1, wy2)

        off = HEADER_SIZE
        node_end = off + num_nodes * NODE_SIZE
        edge_end = node_end + num_edges * 4
        str_end = edge_end + str_bytes

        # 拆成平面数组，完全镜像 Kotlin 原始数组实现
        self.edge_start = [0] * num_nodes
        self.edge_count = [0] * num_nodes
        self.entry_flags = [0] * num_nodes
        self.preview_len = [0] * num_nodes
        self.top_log_w = [0.0] * num_nodes
        self.max_log_w = [0.0] * num_nodes
        self.preview_off = [0] * num_nodes

        for i in range(num_nodes):
            es, ec, ef, pl, tq, mq, po = struct.unpack_from(NODE_FMT, raw, off + i * NODE_SIZE)
            self.edge_start[i] = es
            self.edge_count[i] = ec
            self.entry_flags[i] = ef
            self.preview_len[i] = pl
            self.top_log_w[i] = tq / 1000.0
            self.max_log_w[i] = mq / 1000.0
            self.preview_off[i] = po

        self.edges = struct.unpack_from(f"<{num_edges}I", raw, node_end)
        self.str_pool = raw[edge_end:str_end]

        # 动态从根节点 2 层扫描 FLAG_SYLLABLE，零硬编码构建开放双拼音节转移表（兼容老版无此位的前缀树）
        self.syl_next: List[List[int]] = [[] for _ in range(26)]
        self.syl_logw: List[float] = [3.0] * 676
        self.num_syllables = 0
        s0 = self.edge_start[0]
        c0 = self.edge_count[0]
        for i in range(c0):
            p1 = self.edges[s0 + i]
            ch1 = p1 >> 24
            n1 = p1 & 0xFFFFFF
            s1 = self.edge_start[n1]
            c1 = self.edge_count[n1]
            for j in range(c1):
                p2 = self.edges[s1 + j]
                ch2 = p2 >> 24
                n2 = p2 & 0xFFFFFF
                ef2 = self.entry_flags[n2]
                if (ef2 & ENTRY_HAS_CODE) and (ef2 & FLAG_SYLLABLE):
                    self.syl_next[ch1].append(ch2)
                    self.syl_logw[ch1 * 26 + ch2] = max(2.5, self.top_log_w[n2])
                    self.num_syllables += 1

    def find_child(self, node_id: int, char_idx: int) -> int:
        start = self.edge_start[node_id]
        count = self.edge_count[node_id]
        lo = start
        hi = start + count - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            packed = self.edges[mid]
            c = packed >> 24
            if c == char_idx:
                return packed & 0xFFFFFF
            if c < char_idx:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    def lookup_code(self, code: str) -> Optional[dict]:
        nid = 0
        for ch in code:
            c_idx = LETTER_TO_IDX.get(ch)
            if c_idx is None:
                return None
            nid = self.find_child(nid, c_idx)
            if nid < 0:
                return None
        ef = self.entry_flags[nid]
        if not (ef & ENTRY_HAS_CODE):
            return None
        po = self.preview_off[nid]
        pl = self.preview_len[nid]
        preview = self.str_pool[po : po + pl].decode("utf-8") if pl > 0 else ""
        return {
            "code": code,
            "preview": preview,
            "top_log_w": self.top_log_w[nid],
            "flags": ef & 0x7F,
        }

    def _decode_open_syllables(
        self,
        log_emissions: np.ndarray,
        *,
        beam_width: int = 32,
        max_len: int = 8,
        topk_chars_per_step: int = 8,
    ) -> List[Tuple[str, float]]:
        """开放自然码双拼音节 CTC 束搜索（4~8 键偶数长度合法双拼音节自由拼接），1:1 对齐 Kotlin 版。"""
        if self.num_syllables <= 0:
            return []
        T, V = log_emissions.shape
        blank_idx = V - 1

        def logaddexp(a: float, b: float) -> float:
            if a <= NEG_INF * 0.5:
                return b
            if b <= NEG_INF * 0.5:
                return a
            if a > b:
                return a + math.log1p(math.exp(b - a))
            return b + math.log1p(math.exp(a - b))

        beams: Dict[str, List[float]] = {"": [0.0, NEG_INF, -1]}
        for t in range(T):
            frame = log_emissions[t]
            lp_blank = float(frame[blank_idx])
            if lp_blank > -0.015:
                for st in beams.values():
                    p_tot = logaddexp(st[0], st[1])
                    st[0] = p_tot + lp_blank
                    st[1] = NEG_INF
                continue

            letter_scores = frame[:26]
            order = sorted(range(26), key=lambda c: float(letter_scores[c]), reverse=True)
            k_lim = min(topk_chars_per_step, 26)
            max_l = float(letter_scores[order[0]])
            active_chars = [
                (c, float(letter_scores[c]))
                for c in order[:k_lim]
                if float(letter_scores[c]) >= max_l - 9.0
            ]

            next_beams: Dict[str, List[float]] = {}

            def add_open(code_k: str, is_blank: bool, val: float, last_c: int) -> None:
                st = next_beams.get(code_k)
                if st is None:
                    if is_blank:
                        next_beams[code_k] = [val, NEG_INF, last_c]
                    else:
                        next_beams[code_k] = [NEG_INF, val, last_c]
                else:
                    if is_blank:
                        st[0] = logaddexp(st[0], val)
                    else:
                        st[1] = logaddexp(st[1], val)

            for code_s, st in beams.items():
                pb, pnb, last_c = st[0], st[1], int(st[2])
                p_total = logaddexp(pb, pnb)
                add_open(code_s, True, p_total + lp_blank, last_c)
                if last_c >= 0 and pnb > NEG_INF * 0.5:
                    add_open(code_s, False, pnb + float(letter_scores[last_c]), last_c)
                clen = len(code_s)
                if clen >= max_len:
                    continue
                if (clen & 1) == 0:
                    for c_idx, lp_c in active_chars:
                        if not self.syl_next[c_idx]:
                            continue
                        nk = code_s + LETTERS[c_idx]
                        if c_idx == last_c:
                            if pb > NEG_INF * 0.5:
                                add_open(nk, False, pb + lp_c, c_idx)
                        else:
                            add_open(nk, False, p_total + lp_c, c_idx)
                else:
                    prev_c = LETTER_TO_IDX[code_s[-1]]
                    allowed = self.syl_next[prev_c]
                    for c_idx, lp_c in active_chars:
                        if c_idx not in allowed:
                            continue
                        nk = code_s + LETTERS[c_idx]
                        if c_idx == last_c:
                            if pb > NEG_INF * 0.5:
                                add_open(nk, False, pb + lp_c, c_idx)
                        else:
                            add_open(nk, False, p_total + lp_c, c_idx)

            if len(next_beams) > beam_width:
                scored = sorted(
                    next_beams.items(),
                    key=lambda kv: logaddexp(kv[1][0], kv[1][1]),
                    reverse=True,
                )[:beam_width]
                beams = dict(scored)
            else:
                beams = next_beams

        out: List[Tuple[str, float]] = []
        for code_s, st in beams.items():
            clen = len(code_s)
            if clen >= 4 and (clen & 1) == 0:
                sc = logaddexp(st[0], st[1])
                if sc > NEG_INF * 0.5:
                    out.append((code_s, sc))
        out.sort(key=lambda x: x[1], reverse=True)
        return out[:6]

    def decode(
        self,
        log_emissions: np.ndarray,
        *,
        start_xy: Optional[Tuple[float, float]] = None,
        end_xy: Optional[Tuple[float, float]] = None,
        key_centers: Optional[np.ndarray] = None,
        beam_width: int = 80,
        top_k: int = 6,
        freq_weight: float = 0.85,
        fixed_bonus: float = 0.05,
        char_aux_penalty: float = 0.35,
        short4_penalty: float = 0.35,
        endpoint_weight: float = 0.35,
        topk_chars_per_step: int = 10,
        enable_open_syllable: bool = True,
        open_oov_offset: float = -0.5,
        open_top1_ctc_margin: float = 1.5,
    ) -> List[dict]:
        """执行前缀树掩码 CTC Beam Search + 2D 拇指畸变场起终点软重排，返回 Top-K 魔然编码。"""
        if log_emissions.ndim == 3:
            log_emissions = log_emissions[0]
        T, V = log_emissions.shape
        blank_idx = V - 1

        def logaddexp(a: float, b: float) -> float:
            if a <= NEG_INF * 0.5:
                return b
            if b <= NEG_INF * 0.5:
                return a
            if a > b:
                return a + math.log1p(math.exp(b - a))
            return b + math.log1p(math.exp(a - b))

        # beams: node_id -> (pb, pnb, last_c, code_str)
        beams: Dict[int, Tuple[float, float, int, str]] = {0: (0.0, NEG_INF, -1, "")}

        for t in range(T):
            frame = log_emissions[t]
            lp_blank = float(frame[blank_idx])
            letter_scores = frame[:26]

            # 选当前帧 topk_chars_per_step 个非空字母（与 Kotlin 版对齐：排序取前 K 并按 max-10 截断）
            order = sorted(range(26), key=lambda c: float(letter_scores[c]), reverse=True)
            k_lim = min(topk_chars_per_step, 26)
            max_l = float(letter_scores[order[0]])
            active_chars = [
                (c, float(letter_scores[c]))
                for c in order[:k_lim]
                if float(letter_scores[c]) >= max_l - 10.0
            ]

            next_beams: Dict[int, list] = {}

            def add_state(nid: int, is_blank: bool, val: float, last_c: int, code_s: str) -> None:
                st = next_beams.get(nid)
                if st is None:
                    if is_blank:
                        next_beams[nid] = [val, NEG_INF, last_c, code_s]
                    else:
                        next_beams[nid] = [NEG_INF, val, last_c, code_s]
                else:
                    if is_blank:
                        st[0] = logaddexp(st[0], val)
                    else:
                        st[1] = logaddexp(st[1], val)

            for nid, (pb, pnb, last_c, code_s) in beams.items():
                p_total = logaddexp(pb, pnb)
                # 1) blank
                add_state(nid, True, p_total + lp_blank, last_c, code_s)
                # 2) repeat last non-blank
                if last_c >= 0 and pnb > NEG_INF * 0.5:
                    add_state(nid, False, pnb + float(letter_scores[last_c]), last_c, code_s)
                # 3) advance Trie edge
                if self.edge_count[nid] == 0:
                    continue
                for c_idx, lp_c in active_chars:
                    child = self.find_child(nid, c_idx)
                    if child < 0:
                        continue
                    if c_idx == last_c:
                        if pb > NEG_INF * 0.5:
                            add_state(child, False, pb + lp_c, c_idx, code_s + LETTERS[c_idx])
                    else:
                        add_state(child, False, p_total + lp_c, c_idx, code_s + LETTERS[c_idx])

            if len(next_beams) > beam_width:
                scored = []
                for nid, st in next_beams.items():
                    ctc_p = logaddexp(st[0], st[1])
                    prune_score = ctc_p + 0.25 * freq_weight * self.max_log_w[nid]
                    scored.append((prune_score, nid, st))
                scored.sort(key=lambda x: x[0], reverse=True)
                beams = {nid: (st[0], st[1], st[2], st[3]) for _, nid, st in scored[:beam_width]}
            else:
                beams = {nid: (st[0], st[1], st[2], st[3]) for nid, st in next_beams.items()}

        # 汇总完整编码候选
        cands: List[dict] = []
        for nid, (pb, pnb, _lc, code_s) in beams.items():
            ef = self.entry_flags[nid]
            if not (ef & ENTRY_HAS_CODE) or not code_s:
                continue
            ctc_score = logaddexp(pb, pnb)
            if ctc_score <= NEG_INF * 0.5:
                continue
            flags = ef & 0x7F
            f_bonus = fixed_bonus if (flags & FLAG_FIXED) else 0.0
            aux_pen = char_aux_penalty if ((flags & FLAG_CHAR_AUX) and not (flags & FLAG_FIXED)) else 0.0
            s4_pen = short4_penalty if (flags & FLAG_SHORT4) else 0.0
            score = ctc_score + freq_weight * self.top_log_w[nid] + f_bonus - aux_pen - s4_pen

            po = self.preview_off[nid]
            pl = self.preview_len[nid]
            preview = self.str_pool[po : po + pl].decode("utf-8") if pl > 0 else code_s
            cands.append(
                {
                    "code": code_s,
                    "preview": preview,
                    "score": float(score),
                    "ctc_score": float(ctc_score),
                    "flags": flags,
                }
            )

        cands.sort(key=lambda x: x["score"], reverse=True)
        cands = cands[: max(top_k, 16)]

        # 2D 拇指空间畸变场起终点软几何重排
        if endpoint_weight > 0.0 and start_xy is not None and end_xy is not None and key_centers is not None and cands:
            sx, sy = start_xy
            ex, ey = end_xy
            wx0, wx1, wx2 = self.thumb_wx
            wy0, wy1, wy2 = self.thumb_wy
            for c in cands:
                code = c["code"]
                c0 = key_centers[LETTER_TO_IDX[code[0]]]
                c1 = key_centers[LETTER_TO_IDX[code[-1]]]
                p0x = float(c0[0]) + (wx0 + wx1 * float(c0[0]) + wx2 * float(c0[1]))
                p0y = float(c0[1]) + (wy0 + wy1 * float(c0[0]) + wy2 * float(c0[1]))
                p1x = float(c1[0]) + (wx0 + wx1 * float(c1[0]) + wx2 * float(c1[1]))
                p1y = float(c1[1]) + (wy0 + wy1 * float(c1[0]) + wy2 * float(c1[1]))
                d0 = math.hypot((sx - p0x) / 0.09, (sy - p0y) / 0.17)
                d1 = math.hypot((ex - p1x) / 0.09, (ey - p1y) / 0.17)
                c["score"] = float(c["score"] - endpoint_weight * (d0 + d1))
            cands.sort(key=lambda x: x["score"], reverse=True)

        # 双轨门控开放双拼融合：仅在声学碾压树内最优时竞逐 Top-1；备选区最多占 1 格防刷屏
        if enable_open_syllable and self.num_syllables > 0:
            open_raw = self._decode_open_syllables(log_emissions)
            if open_raw:
                existing_codes = {c["code"] for c in cands}
                tree_best_ctc = max((c["ctc_score"] for c in cands[:3]), default=-99.0)
                top1_score = cands[0]["score"] if cands else -99.0
                open_top1_cand: Optional[dict] = None
                open_alt_cand: Optional[dict] = None
                has_ep = (
                    endpoint_weight > 0.0
                    and start_xy is not None
                    and end_xy is not None
                    and key_centers is not None
                )
                sx, sy = start_xy if has_ep else (0.0, 0.0)
                ex, ey = end_xy if has_ep else (0.0, 0.0)
                wx0, wx1, wx2 = self.thumb_wx
                wy0, wy1, wy2 = self.thumb_wy

                for ocode, octc in open_raw:
                    if ocode in existing_codes:
                        continue
                    n_syl = len(ocode) // 2
                    avg_sw = sum(
                        self.syl_logw[LETTER_TO_IDX[ocode[i]] * 26 + LETTER_TO_IDX[ocode[i + 1]]]
                        for i in range(0, len(ocode), 2)
                    ) / n_syl
                    len_pen = 0.25 * (n_syl - 2)
                    ep_pen = 0.0
                    if has_ep:
                        c0 = key_centers[LETTER_TO_IDX[ocode[0]]]
                        c1 = key_centers[LETTER_TO_IDX[ocode[-1]]]
                        p0x = float(c0[0]) + (wx0 + wx1 * float(c0[0]) + wx2 * float(c0[1]))
                        p0y = float(c0[1]) + (wy0 + wy1 * float(c0[0]) + wy2 * float(c0[1]))
                        p1x = float(c1[0]) + (wx0 + wx1 * float(c1[0]) + wx2 * float(c1[1]))
                        p1y = float(c1[1]) + (wy0 + wy1 * float(c1[0]) + wy2 * float(c1[1]))
                        d0 = math.hypot((sx - p0x) / 0.09, (sy - p0y) / 0.17)
                        d1 = math.hypot((ex - p1x) / 0.09, (ey - p1y) / 0.17)
                        ep_pen = endpoint_weight * (d0 + d1)
                    raw_score = octc + open_oov_offset + 0.15 * (avg_sw - 5.0) - len_pen - ep_pen
                    can_beat_top1 = (octc >= tree_best_ctc + open_top1_ctc_margin)
                    final_score = raw_score if can_beat_top1 else min(raw_score, top1_score - 0.05)
                    item = {
                        "code": ocode,
                        "preview": ocode,
                        "score": float(final_score),
                        "ctc_score": float(octc),
                        "flags": FLAG_SYLLABLE,
                    }
                    if can_beat_top1 and final_score > top1_score:
                        if open_top1_cand is None or final_score > open_top1_cand["score"]:
                            if open_top1_cand is not None and (
                                open_alt_cand is None or open_top1_cand["score"] > open_alt_cand["score"]
                            ):
                                open_alt_cand = open_top1_cand
                            open_top1_cand = item
                        elif open_alt_cand is None or final_score > open_alt_cand["score"]:
                            open_alt_cand = item
                    else:
                        if open_alt_cand is None or final_score > open_alt_cand["score"]:
                            open_alt_cand = item

                if open_top1_cand is not None:
                    cands.append(open_top1_cand)
                if open_alt_cand is not None:
                    # 仅保留至多 1 个开放备选，且若已在 Top-1 霸榜则只给它留作 Top-2 备选
                    if open_top1_cand is None or open_alt_cand["code"] != open_top1_cand["code"]:
                        cands.append(open_alt_cand)
                cands.sort(key=lambda x: x["score"], reverse=True)

        return cands[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="编译 M3 全量魔然二进制前缀树 moran_trie.bin")
    parser.add_argument("--upstream", type=pathlib.Path, default=ROOT_DIR / "data" / "upstream")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT_DIR / "m3" / "assets" / "moran_trie.bin")
    parser.add_argument("--summary", type=pathlib.Path, default=ROOT_DIR / "models" / "v3" / "deploy_summary.json")
    parser.add_argument(
        "--neutral-thumb",
        action="store_true",
        help="将文件头 6 参数 2D 拇指畸变场归零，生成面向所有用户的中立通用版前缀树",
    )
    args = parser.parse_args()

    wx, wy = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) if args.neutral_thumb else _load_thumb_field(args.summary)
    records, meta = collect_moran_codes(args.upstream)
    pack = compile_binary_trie(records, args.out, thumb_wx=wx, thumb_wy=wy)

    # 快速冒烟体检：核查代表性简写、四码成语、双拼成语、飞键与两字词
    dec = BinaryMoranTrieDecoder(args.out)
    probes = [
        "cx", "hm", "fs", "ejw", "smdb", "tldw", "tmlodiwh",
        "ptsf", "pitbsjfa", "abhx", "uizl", "ynwk", "wkll", "qoui", "yxx", "ui", "aj",
    ]
    probe_res = {p: dec.lookup_code(p) for p in probes}
    print(json.dumps({"collect": meta, "pack": pack, "probes": probe_res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
