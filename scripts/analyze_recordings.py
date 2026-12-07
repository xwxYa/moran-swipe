#!/usr/bin/env python3
"""分析 data/recordings/sessions.jsonl 中的真手指滑行轨迹与 M1 验收表现。"""

from __future__ import annotations

import collections
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECORDINGS = ROOT / "data" / "recordings" / "sessions.jsonl"

QWERTY_ROWS = [
    ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
    ["a", "s", "d", "f", "g", "h", "j", "k", "l"],
    ["z", "x", "c", "v", "b", "n", "m"],
]


def collapse_code(code: str) -> str:
    out = []
    for ch in code:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def approx_centers(aspect: float, key_width: float) -> dict[str, tuple[float, float]]:
    # 对应 style.css 中的 gap=4px, row-1 padding 5%, row-2 两侧各 1.45 flex 功能键
    step_x = (key_width + 4.0) / max(key_width, 1.0)
    step_y = aspect + 8.0 / max(key_width, 1.0)
    centers: dict[str, tuple[float, float]] = {}
    for c_idx, ch in enumerate(QWERTY_ROWS[0]):
        centers[ch] = (0.5 + c_idx * step_x, 0.5 * aspect)
    for c_idx, ch in enumerate(QWERTY_ROWS[1]):
        centers[ch] = (1.0 * step_x + c_idx * step_x, 0.5 * aspect + step_y)
    for c_idx, ch in enumerate(QWERTY_ROWS[2]):
        centers[ch] = (1.95 * step_x + c_idx * step_x, 0.5 * aspect + 2 * step_y)
    return centers


def summarize(title: str, data: list[dict]) -> None:
    n = len(data)
    if n == 0:
        print(f"=== {title}: 空 ===")
        return
    t1 = sum(1 for r in data if r.get("hit_top1"))
    t3 = sum(1 for r in data if r.get("hit_top3"))
    ms = sorted(float(r.get("decode_ms", 0)) for r in data)
    p50 = ms[n // 2]
    p95 = ms[min(n - 1, int(n * 0.95))]
    durs = sorted(r["points"][-1]["t"] for r in data if r.get("points"))
    dur_p50 = durs[len(durs) // 2] if durs else 0

    print(f"\n=== {title} (n={n}) ===")
    print(
        f"  总计: Top-1={t1}/{n} ({t1/n*100:.1f}%) | "
        f"Top-3={t3}/{n} ({t3/n*100:.1f}%) | "
        f"真机解码 P50={p50:.1f}ms P95={p95:.1f}ms | 划词耗时中位={dur_p50}ms"
    )

    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for r in data:
        by_cat[r.get("target_cat", "unknown")].append(r)
    for cat, items in by_cat.items():
        c1 = sum(1 for r in items if r.get("hit_top1"))
        c3 = sum(1 for r in items if r.get("hit_top3"))
        print(
            f"  [{cat:8s}] n={len(items):2d}: "
            f"Top-1={c1:2d}/{len(items):2d} ({c1/len(items)*100:5.1f}%) | "
            f"Top-3={c3:2d}/{len(items):2d} ({c3/len(items)*100:5.1f}%)"
        )

    # 粗略统计手指落点偏差（基于最后一轮真实布局）
    dx_s, dy_s, dx_e, dy_e = [], [], [], []
    for r in data:
        pts = r.get("points") or []
        code = collapse_code(r.get("target_code", ""))
        lay = r.get("layout") or {}
        if len(pts) < 2 or len(code) < 2:
            continue
        centers = approx_centers(float(lay.get("aspect", 1.6)), float(lay.get("key_width", 35.0)))
        if code[0] in centers and code[-1] in centers:
            sx, sy = centers[code[0]]
            ex, ey = centers[code[-1]]
            dx_s.append(pts[0]["x"] - sx)
            dy_s.append(pts[0]["y"] - sy)
            dx_e.append(pts[-1]["x"] - ex)
            dy_e.append(pts[-1]["y"] - ey)
    if dx_s:
        mean = lambda a: sum(a) / len(a)
        rms = lambda a, b: math.sqrt(sum(x * x + y * y for x, y in zip(a, b)) / len(a))
        print(
            f"  起终点偏差(近似键宽): 起点均偏=({mean(dx_s):+.2f}, {mean(dy_s):+.2f}) RMS={rms(dx_s, dy_s):.2f} | "
            f"终点均偏=({mean(dx_e):+.2f}, {mean(dy_e):+.2f}) RMS={rms(dx_e, dy_e):.2f}"
        )

    misses = [(i + 1, r) for i, r in enumerate(data) if not r.get("hit_top1")]
    print(f"  --- 未中 Top-1 详情 ({len(misses)} 条) ---")
    for idx, r in misses:
        cands = ", ".join(
            f"{c['word']}({c['code']}:{c['score']})" for c in (r.get("top_candidates") or [])[:3]
        )
        pts = r.get("points") or []
        dur = pts[-1]["t"] if pts else 0
        print(
            f"  #{idx:02d} [{r.get('target_cat')}] "
            f"{r.get('target_word')}[{r.get('target_code')}] "
            f"rank={r.get('hit_rank')} pts={len(pts):2d} dur={dur:4d}ms -> {cands}"
        )


def main() -> int:
    if not RECORDINGS.exists():
        print("暂无录制文件:", RECORDINGS)
        return 1

    rows = [json.loads(line) for line in RECORDINGS.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"总录制条数: {len(rows)}")

    eval_rows = [r for r in rows if r.get("mode") == "eval"]
    # 找出最后一轮从第 1 词 (就是 je) 开始的完整记录
    last_start = 0
    for i, r in enumerate(eval_rows):
        if r.get("target_word") == "就是" and r.get("target_code") == "je":
            last_start = i
    final_run = eval_rows[last_start:]

    # 若中间使用过“重划”，同词连续出现只取最后一次作为正式有效一轮
    dedup_final: list[dict] = []
    for r in final_run:
        key = (r.get("target_word"), r.get("target_code"))
        if dedup_final and (dedup_final[-1].get("target_word"), dedup_final[-1].get("target_code")) == key:
            dedup_final[-1] = r
        else:
            dedup_final.append(r)

    summarize("最后一轮正式验收（去重重划后）", dedup_final)
    if len(final_run) != len(dedup_final):
        summarize("最后一轮原始全部尝试（含重划）", final_run)
    if len(eval_rows) > len(final_run):
        summarize("历史全部验收录制合计", eval_rows)

    free_rows = [r for r in rows if r.get("mode") == "free"]
    if free_rows:
        valid = [r for r in free_rows if not r.get("rejected_by_backspace") and r.get("selected_word")]
        direct = [r for r in valid if r.get("selected_rank") == 0 and not r.get("user_corrected")]
        corrected = [r for r in valid if r.get("user_corrected")]
        rejected = [r for r in free_rows if r.get("rejected_by_backspace")]
        n_f = len(free_rows)
        ms = sorted(float(r.get("decode_ms", 0)) for r in free_rows)
        p50 = ms[n_f // 2]
        print(f"\n=== 自由打字真实文章样本 (总滑行={n_f}) ===")
        print(
            f"  有效正样本={len(valid)} (首位直出={len(direct)} [{len(direct)/n_f*100:.1f}%], "
            f"候选修正={len(corrected)} [{len(corrected)/n_f*100:.1f}%]) | "
            f"退格作废={len(rejected)} [{len(rejected)/n_f*100:.1f}%] | 解码 P50={p50:.1f}ms"
        )
        sample_text = "".join(r.get("selected_word", "") for r in valid[-40:])
        print(f"  最近上屏词流: {sample_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
