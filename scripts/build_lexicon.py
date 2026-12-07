#!/usr/bin/env python3
"""只读编译魔然 Rime 词库与飞键配置为轻量滑行 + 点按全量辅助码索引 JSON。

特性：
1. 严格只读上游/快照目录，绝不修改任何源词库文件。
2. 从 moran.yaml + moran_defs.yaml 动态解析已启用的飞键规则（如 qx->qo, xq->xo, wz->wk）。
3. 融合 moran.chars（全量单字真实词频与两位自然码辅助码）、moran_fixed_simp（1~3 码电脑端固顶原始顺序）、
   moran.base（词组真实词频）及扩展词库。
4. 双层输出：
   - entries：轻量高速滑行几何表（同码排序严格对齐电脑端魔然，单字使用真实词频，并精选高频三码单字如 lzs/ciy）。
   - fixed_tap + tap_chars：1:1 复刻电脑端魔然点按兜底表，支持全量 7,680+ 通用汉字 2/3/4 码辅助码实时筛选。
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import itertools
import json
import math
import pathlib
import re
import time
from typing import Dict, Iterable, List, Sequence, Tuple

FLAG_FIXED = 1
FLAG_FLY = 2
FLAG_MULTI = 4
FLAG_EXTRA = 8
FLAG_CHAR_AUX = 16

FLY_REF_RE = re.compile(r"moran_defs:/fly/([A-Za-z0-9_]+)")
FLY_DERIVE_RE = re.compile(r"derive/([a-z]+);/([a-z]+);/")


def is_ascii_lower_alpha(s: str) -> bool:
    return bool(s) and s.isascii() and s.isalpha() and s.islower()


def parse_enabled_fly_rules(upstream_dir: pathlib.Path) -> List[Tuple[str, str]]:
    """动态解析 moran.yaml 启用的飞键引用及 moran_defs.yaml 中对应衍生规则。"""
    moran_yaml = upstream_dir / "moran.yaml"
    defs_yaml = upstream_dir / "moran_defs.yaml"
    if not moran_yaml.exists() or not defs_yaml.exists():
        return []

    enabled_names: List[str] = []
    in_user_sentence_top = False
    for raw in moran_yaml.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^\s{2}user_sentence_top\s*:", raw):
            in_user_sentence_top = True
            continue
        if in_user_sentence_top:
            if re.match(r"^\s{2}[A-Za-z0-9_]+\s*:", raw):
                in_user_sentence_top = False
                continue
            code_part = raw.split("#", 1)[0]
            m = FLY_REF_RE.search(code_part)
            if m:
                enabled_names.append(m.group(1))

    if not enabled_names:
        return []

    fly_defs: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    in_fly = False
    current_rule = None
    for raw in defs_yaml.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^fly\s*:", raw):
            in_fly = True
            current_rule = None
            continue
        if in_fly:
            if not raw.startswith(" "):
                in_fly = False
                continue
            m_name = re.match(r"^\s{2}([A-Za-z0-9_]+)\s*:", raw)
            if m_name:
                current_rule = m_name.group(1)
                continue
            if current_rule:
                m_drv = FLY_DERIVE_RE.search(raw)
                if m_drv:
                    fly_defs[current_rule].append((m_drv.group(1), m_drv.group(2)))

    rules: List[Tuple[str, str]] = []
    seen = set()
    for name in enabled_names:
        for pair in fly_defs.get(name, []):
            if pair not in seen:
                seen.add(pair)
                rules.append(pair)
    return rules


def expand_syllables_with_fly(
    syllables: Sequence[str],
    fly_map: Dict[str, List[str]],
    max_variants: int = 8,
) -> List[Tuple[str, bool]]:
    """对音节序列按飞键规则展开，返回 [(连续键盘码, 是否为飞键衍生)]。"""
    base_code = "".join(syllables)
    choices: List[List[str]] = []
    has_fly = False
    for syl in syllables:
        alts = fly_map.get(syl)
        if alts:
            has_fly = True
            choices.append([syl, *alts])
        else:
            choices.append([syl])

    if not has_fly:
        return [(base_code, False)]

    out: List[Tuple[str, bool]] = []
    seen = set()
    for combo in itertools.product(*choices):
        code = "".join(combo)
        if code in seen:
            continue
        seen.add(code)
        out.append((code, code != base_code))
        if len(out) >= max_variants:
            break
    return out


def iter_rime_dict_entries(path: pathlib.Path) -> Iterable[Tuple[str, str, int]]:
    """高速流式读取 Rime *.dict.yaml，按头部 columns 产出 (text, code, weight)。"""
    columns: List[str] = []
    in_header = False
    in_columns = False
    text_idx, code_idx, weight_idx = 0, 1, 2

    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if s == "---":
                in_header = True
                continue
            if s == "...":
                break
            if in_header:
                if s.startswith("columns:"):
                    in_columns = True
                    continue
                if in_columns:
                    if s.startswith("-"):
                        columns.append(s[1:].strip())
                    elif s and not s.startswith("#"):
                        in_columns = False

        if columns:
            col_map = {col: idx for idx, col in enumerate(columns)}
            text_idx = col_map.get("text", -1)
            code_idx = col_map.get("code", -1)
            weight_idx = col_map.get("weight", -1)

        for raw in fh:
            if not raw or raw[0] == "#" or raw[0] == "\n" or raw[0] == "\r":
                continue
            line = raw.rstrip("\r\n")
            if not line or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            plen = len(parts)
            text = parts[text_idx] if 0 <= text_idx < plen else ""
            code = parts[code_idx] if 0 <= code_idx < plen else ""
            w_str = parts[weight_idx] if 0 <= weight_idx < plen else ""
            weight = int(w_str) if (w_str and w_str.isdigit()) else 0
            yield text, code, weight


def scale_char_weight_for_swipe(raw_char_w: int) -> float:
    """将 moran.chars 单字词频柔和压缩到合理跨码尺度，避免普通单字跨键霸凌两字词。"""
    if raw_char_w <= 0:
        return 300.0
    return min(120000.0, float(raw_char_w) ** 0.80)


def build_lexicon(
    upstream_dir: pathlib.Path,
    *,
    max_2char_base: int = 24000,
    max_3char_base: int = 8000,
    max_4char_base: int = 2500,
    max_fixed_3key: int = 6000,
    max_fixed_3key_chars: int = 2200,
    min_3key_char_weight: int = 18000,
    max_fixed_4char_short: int = 2500,
    min_fixed_4key_2char_freq: int = 30,
    max_extra_words: int = 3000,
    max_words_per_code: int = 6,
) -> dict:
    t0 = time.perf_counter()

    fly_rules = parse_enabled_fly_rules(upstream_dir)
    fly_map: Dict[str, List[str]] = collections.defaultdict(list)
    for src, dst in fly_rules:
        if dst not in fly_map[src]:
            fly_map[src].append(dst)

    chars_path = upstream_dir / "moran.chars.dict.yaml"
    fixed_path = upstream_dir / "moran_fixed_simp.dict.yaml"
    base_path = upstream_dir / "moran.base.dict.yaml"
    words_path = upstream_dir / "moran.words.dict.yaml"
    computer_path = upstream_dir / "moran.computer.dict.yaml"
    moe_path = upstream_dir / "moran.moe.dict.yaml"

    stats = collections.Counter()

    # 0) 扫描 moran.chars：全量常用汉字的双拼、两位辅助码与真实单字词频
    tap_chars_raw: Dict[str, List[Tuple[str, str, int]]] = collections.defaultdict(list)
    char_syl_freq: Dict[Tuple[str, str], int] = {}
    char_max_freq: Dict[str, int] = {}
    char_best_syl: Dict[str, Tuple[int, str]] = {}

    if chars_path.exists():
        for text, code, weight in iter_rime_dict_entries(chars_path):
            if len(text) != 1 or not code:
                continue
            semi = code.find(";")
            if semi != 2:
                continue
            syl = code[:2].lower()
            aux = code[3:].lower()
            if syl == "pp" or not is_ascii_lower_alpha(syl) or len(aux) != 2 or not is_ascii_lower_alpha(aux):
                continue
            if weight <= 0:
                continue
            tap_chars_raw[syl].append((text, aux, weight))
            key = (text, syl)
            if weight > char_syl_freq.get(key, 0):
                char_syl_freq[key] = weight
            if weight > char_max_freq.get(text, 0):
                char_max_freq[text] = weight
            prev_best = char_best_syl.get(text)
            if prev_best is None or weight > prev_best[0]:
                char_best_syl[text] = (weight, syl)
            stats["moran_chars_kept"] += 1

    # 按单字真实词频降序整理 tap_chars（同字多套辅助码合并成数组或并列保留供点按过滤）
    tap_chars: Dict[str, list] = {}
    for syl, rows in tap_chars_raw.items():
        rows.sort(key=lambda item: (-item[2], item[0]))
        # 聚合同一音节下同一汉字的多套辅助码（如 累: st|ts），紧凑又完整
        merged: Dict[str, List] = {}
        order: List[str] = []
        for ch, aux, w in rows:
            if ch not in merged:
                merged[ch] = [ch, aux, w]
                order.append(ch)
            else:
                if aux not in merged[ch][1].split("|"):
                    merged[ch][1] += "|" + aux
                if w > merged[ch][2]:
                    merged[ch][2] = w
        tap_chars[syl] = [merged[ch] for ch in order]

    # 1) 单遍扫描 moran.base：建立真实词组词频表 + 收集 2/3/4 字高频词
    word_freq: Dict[str, int] = {}
    base_by_len: Dict[int, List[Tuple[int, str, Tuple[str, ...]]]] = {2: [], 3: [], 4: []}
    char_syl_counts: Dict[str, Dict[str, int]] = {}

    if base_path.exists():
        for text, code, weight in iter_rime_dict_entries(base_path):
            if not text:
                continue
            prev_w = word_freq.get(text)
            if prev_w is None or weight > prev_w:
                word_freq[text] = weight
            if not code or weight <= 0:
                continue
            n = len(text)
            if n not in base_by_len:
                continue
            raw_tokens = code.split(" ")
            if len(raw_tokens) != n:
                continue
            syls_list: List[str] = []
            valid = True
            for tok in raw_tokens:
                semi = tok.find(";")
                sy = tok[:semi] if semi >= 0 else tok
                if len(sy) != 2 or not (sy.isascii() and sy.isalpha()):
                    valid = False
                    break
                syls_list.append(sy.lower())
            if not valid:
                continue
            syls = tuple(syls_list)
            base_by_len[n].append((weight, text, syls))

            if weight >= 10:
                for ch, sy in zip(text, syls):
                    cdict = char_syl_counts.get(ch)
                    if cdict is None:
                        char_syl_counts[ch] = {sy: weight}
                    else:
                        cdict[sy] = cdict.get(sy, 0) + weight

    char_syl_map: Dict[str, str] = {
        ch: max(cdict.items(), key=lambda kv: kv[1])[0]
        for ch, cdict in char_syl_counts.items()
    }
    for ch, (_w, sy) in char_best_syl.items():
        if ch not in char_syl_map:
            char_syl_map[ch] = sy

    # 滑行编码桶：code -> {text: [weight, flags, fixed_rank]}
    buckets: Dict[str, Dict[str, List]] = collections.defaultdict(dict)

    def add_candidate(code: str, text: str, weight: float, flags: int, fixed_rank: int = 999999) -> None:
        if len(code) < 2 or not is_ascii_lower_alpha(code):
            return
        bucket = buckets[code]
        prev = bucket.get(text)
        if prev is None:
            bucket[text] = [weight, flags, fixed_rank]
        else:
            if weight > prev[0]:
                prev[0] = weight
            prev[1] |= flags
            if fixed_rank < prev[2]:
                prev[2] = fixed_rank

    # 2) 解析 moran_fixed_simp：
    #    - 1~3 码全部原序收入 fixed_tap（1:1 复刻电脑端固顶排序与三码单字音形）
    #    - 滑行表同步吸纳二简（使用真实单字/词组词频）、多字三简、以及高频单字三码（如 lzs 累、ciy 词）
    singles: Dict[str, List[str]] = collections.defaultdict(list)
    fixed_tap: Dict[str, List[str]] = collections.defaultdict(list)
    fixed_3key_multi_rows: List[Tuple[int, int, str, str]] = []
    fixed_3key_char_rows: List[Tuple[int, int, str, str]] = []
    fixed_4char_rows: List[Tuple[int, int, str, str]] = []
    fixed_order_counter: Dict[str, int] = collections.Counter()

    if fixed_path.exists():
        for text, code, _ in iter_rime_dict_entries(fixed_path):
            c = code.lower()
            if not text or not is_ascii_lower_alpha(c):
                continue

            rank = fixed_order_counter[c]
            fixed_order_counter[c] += 1
            clen = len(c)

            if clen == 1:
                if text not in singles[c]:
                    singles[c].append(text)
                if text not in fixed_tap[c]:
                    fixed_tap[c].append(text)
                stats["singles_entries"] += 1
                continue

            if clen in (2, 3):
                if text not in fixed_tap[c]:
                    fixed_tap[c].append(text)

            freq = word_freq.get(text, 0)

            if clen == 2:
                if len(text) == 1:
                    if text not in char_syl_map:
                        char_syl_map[text] = c
                    raw_cw = char_syl_freq.get((text, c), char_max_freq.get(text, 0))
                    eff_w = scale_char_weight_for_swipe(raw_cw) if raw_cw > 0 else 1500.0
                else:
                    eff_w = float(max(freq, 4000))
                add_candidate(c, text, eff_w, FLAG_FIXED, rank)
                stats["fixed_2key"] += 1

                # 对 2 键纯双拼单字展开飞键（如 wz->wk、qx->qo、xq->xo）
                if len(text) == 1 and c in fly_map:
                    for alt in fly_map[c]:
                        add_candidate(alt, text, eff_w, FLAG_FIXED | FLAG_FLY, rank)
                        stats["fly_expanded_entries"] += 1
            elif clen == 3:
                if len(text) >= 2:
                    fixed_3key_multi_rows.append((freq, rank, text, c))
                elif len(text) == 1:
                    # 收集高频单字三码音形（如 lzs 累、ciy 词），兼顾点按全量与滑行高频单字
                    raw_cw = char_syl_freq.get((text, c[:2]), char_max_freq.get(text, 0))
                    if raw_cw >= min_3key_char_weight:
                        fixed_3key_char_rows.append((raw_cw, rank, text, c))
            elif clen == 4:
                if len(text) == 2:
                    if freq >= min_fixed_4key_2char_freq:
                        # 电脑端 4 码默认动词模式：不赋予 fixed 强制压过 base 词频的 rank
                        add_candidate(c, text, float(freq), FLAG_FIXED)
                        stats["fixed_4key_2char"] += 1
                elif len(text) >= 4:
                    if freq >= 1200:
                        fixed_4char_rows.append((freq, rank, text, c))

    # 补充 2 键高频单字（来自 moran.chars，排在 fixed_tap 固顶单字之后，让滑行 lz 也能看到 雷/泪/累、ci 看到 次/刺/词）
    for syl, rows in tap_chars.items():
        for ch, _aux, raw_w in rows[:max_words_per_code]:
            if raw_w < 15000:
                continue
            eff_w = scale_char_weight_for_swipe(raw_w)
            add_candidate(syl, ch, eff_w, 0)
            if syl in fly_map:
                for alt in fly_map[syl]:
                    add_candidate(alt, ch, eff_w, FLAG_FLY)

    fixed_3key_multi_rows.sort(key=lambda item: (-(item[0] if item[0] > 0 else 100), item[1]))
    for freq, rank, text, c in fixed_3key_multi_rows[:max_fixed_3key]:
        eff_w = float(max(freq, 1200 if rank == 0 else 400))
        add_candidate(c, text, eff_w, FLAG_FIXED, rank)
        stats["fixed_3key_multi"] += 1

    # 精选高频单字三码音形进入滑行表（保守词频不干扰两字双拼，直划 lzs/ciy 仍可稳定命中）
    fixed_3key_char_rows.sort(key=lambda item: (-item[0], item[1]))
    for raw_cw, rank, text, c in fixed_3key_char_rows[:max_fixed_3key_chars]:
        eff_w = min(4500.0, max(600.0, float(raw_cw) ** 0.58))
        add_candidate(c, text, eff_w, FLAG_CHAR_AUX, rank)
        stats["fixed_3key_chars"] += 1

    fixed_4char_rows.sort(key=lambda item: (-item[0], item[1]))
    for freq, rank, text, c in fixed_4char_rows[:max_fixed_4char_short]:
        add_candidate(c, text, freq * 0.65, FLAG_FIXED | FLAG_MULTI)
        stats["fixed_4key_4char_short"] += 1

    # 3) 收录 moran.base 高频 2/3/4 字全双拼词，并自动按飞键展开
    quotas = {2: max_2char_base, 3: max_3char_base, 4: max_4char_base}
    for char_len, limit in quotas.items():
        rows = base_by_len[char_len]
        rows.sort(key=lambda item: -item[0])
        seen_text_syls = set()
        kept = 0
        for weight, text, syls in rows:
            key = (text, syls)
            if key in seen_text_syls:
                continue
            seen_text_syls.add(key)
            kept += 1
            if kept > limit:
                break

            base_flag = 0 if char_len == 2 else FLAG_MULTI
            for code, is_fly in expand_syllables_with_fly(syls, fly_map):
                flags = base_flag | (FLAG_FLY if is_fly else 0)
                add_candidate(code, text, float(weight), flags)
                if is_fly:
                    stats["fly_expanded_entries"] += 1
            stats[f"base_{char_len}char_kept"] += 1

    # 4) 补充高频扩展词库（moran.words / moran.computer / moran.moe）的 2~3 字词
    extra_added = 0

    def add_extra_dict(path: pathlib.Path, default_weight: float, cap: int) -> None:
        nonlocal extra_added
        if not path.exists() or cap <= 0:
            return
        local_added = 0
        for text, code, weight in iter_rime_dict_entries(path):
            if local_added >= cap:
                break
            if not text or not (2 <= len(text) <= 3):
                continue
            if code:
                syls = tuple(tok.split(";", 1)[0].lower() for tok in code.split())
            else:
                syls = tuple(char_syl_map.get(ch, "") for ch in text)
            if len(syls) != len(text) or not all(len(s) == 2 and is_ascii_lower_alpha(s) for s in syls):
                continue
            base_code = "".join(syls)
            if text in buckets.get(base_code, {}):
                continue
            eff_w = float(max(weight, word_freq.get(text, 0), default_weight))
            for expanded_code, is_fly in expand_syllables_with_fly(syls, fly_map):
                flags = FLAG_EXTRA | (FLAG_MULTI if len(text) >= 3 else 0) | (FLAG_FLY if is_fly else 0)
                add_candidate(expanded_code, text, eff_w, flags)
            local_added += 1
            extra_added += 1

    if max_extra_words > 0:
        add_extra_dict(words_path, 120.0, max_extra_words // 2)
        add_extra_dict(computer_path, 80.0, max_extra_words // 4)
        add_extra_dict(moe_path, 60.0, max_extra_words // 4)
    stats["extra_words_added"] = extra_added

    # 5) 聚合滑行编码桶：
    #    - 2~3 码严格遵守电脑端 moran_fixed_simp 固顶顺位优先（fixed_rank 升序），随后按真实词频降序
    #    - 4+ 码遵守电脑端默认动词模式：按真实词频降序
    entries: List[list] = []
    total_word_mappings = 0
    for code, cand_map in buckets.items():
        if len(code) <= 3:
            ranked = sorted(
                cand_map.items(),
                key=lambda kv: (kv[1][2], -kv[1][0], len(kv[0]), kv[0]),
            )[:max_words_per_code]
        else:
            ranked = sorted(
                cand_map.items(),
                key=lambda kv: (-kv[1][0], kv[1][2], len(kv[0]), kv[0]),
            )[:max_words_per_code]

        words_compact = []
        bucket_flags = 0
        max_w = 1.0
        fixed_count = 0
        for text, (w, flg, rk) in ranked:
            words_compact.append([text, int(round(w))])
            bucket_flags |= flg
            if rk < 999999:
                fixed_count += 1
            if w > max_w:
                max_w = w
            total_word_mappings += 1

        top_log_w = round(math.log10(1.0 + max(1.0, max_w)), 4)
        entries.append([code, words_compact, top_log_w, bucket_flags, fixed_count])

    entries.sort(key=lambda item: (-item[2], item[0]))
    elapsed = round(time.perf_counter() - t0, 3)

    return {
        "meta": {
            "version": 2,
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "build_seconds": elapsed,
            "upstream_dir": str(upstream_dir),
            "fly_rules": [[s, d] for s, d in fly_rules],
            "unique_codes": len(entries),
            "total_word_mappings": total_word_mappings,
            "fixed_tap_codes": len(fixed_tap),
            "tap_char_syllables": len(tap_chars),
            "stats": dict(stats),
        },
        "singles": dict(sorted(singles.items())),
        "fixed_tap": dict(fixed_tap),
        "tap_chars": tap_chars,
        "entries": entries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="编译魔然只读词库为滑行与辅助码点按统一索引 JSON")
    parser.add_argument(
        "--upstream",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "data" / "upstream",
        help="上游或快照词库目录（严格只读）",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "data" / "moran_swipe_lexicon.json",
        help="输出滑行词典索引 JSON 路径",
    )
    parser.add_argument("--max-2char", type=int, default=24000, help="moran.base 高频两字词配额")
    parser.add_argument("--max-3char", type=int, default=8000, help="moran.base 高频三字词配额")
    parser.add_argument("--max-4char", type=int, default=2500, help="moran.base 高频四字词配额")
    parser.add_argument("--max-fixed-3key", type=int, default=6000, help="多字三简词配额")
    parser.add_argument("--max-fixed-3key-chars", type=int, default=2200, help="高频单字三码音形滑行配额")
    parser.add_argument("--max-fixed-4short", type=int, default=2500, help="高频四字简码配额")
    parser.add_argument("--min-fixed-2char-freq", type=int, default=30, help="简码表四码两字词最低词频")
    parser.add_argument("--max-extra", type=int, default=3000, help="扩展词库补充配额")
    args = parser.parse_args(argv)

    lexicon = build_lexicon(
        args.upstream,
        max_2char_base=args.max_2char,
        max_3char_base=args.max_3char,
        max_4char_base=args.max_4char,
        max_fixed_3key=args.max_fixed_3key,
        max_fixed_3key_chars=args.max_fixed_3key_chars,
        max_fixed_4char_short=args.max_fixed_4short,
        min_fixed_4key_2char_freq=args.min_fixed_2char_freq,
        max_extra_words=args.max_extra,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(lexicon, ensure_ascii=False, separators=(",", ":"))
    args.output.write_text(text, encoding="utf-8")

    meta = lexicon["meta"]
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"[moran-swipe] 编译完成：{meta['unique_codes']} 滑行码 / "
        f"{meta['fixed_tap_codes']} 固顶码 / "
        f"{meta['tap_char_syllables']} 单字音节，"
        f"飞键 {meta['fly_rules']}，体积 {size_mb:.2f} MB，耗时 {meta['build_seconds']}s -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
