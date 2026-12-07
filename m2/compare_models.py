#!/usr/bin/env python3
"""统一 v2 词典同口径对比：M1 SHARK2 vs M2-A FUTO 零训练 vs M2-B MoranSwipeNet。"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "m2"))

from trie_ctc import MoranTrieCtcDecoder

LEXICON_PATH = ROOT / "data" / "moran_swipe_lexicon.json"
RECORDINGS_PATH = ROOT / "data" / "recordings" / "sessions.jsonl"


def load_splits():
    rows = [json.loads(l) for l in RECORDINGS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev_rows = [r for r in rows if r.get("mode") == "eval" and len(r.get("points") or []) >= 2]
    s = 0
    for i, r in enumerate(ev_rows):
        if r.get("target_word") == "就是" and r.get("target_code") == "je":
            s = i
    ev60 = []
    for r in ev_rows[s:]:
        k = (r.get("target_word"), r.get("target_code"))
        if ev60 and (ev60[-1].get("target_word"), ev60[-1].get("target_code")) == k:
            ev60[-1] = r
        else:
            ev60.append(r)
    free141 = [
        r for r in rows
        if r.get("mode") == "free"
        and not r.get("rejected_by_backspace")
        and r.get("selected_word")
        and len(r.get("points") or []) >= 2
    ]
    return ev60, free141


def eval_shark2_v2(ev60, free141):
    """通过 Node.js 在完全相同的 v2 词典上重放 M1 SHARK2。"""
    js = r"""
import fs from 'node:fs';
import { Shark2Decoder } from './web/shark2.js';
const lex = JSON.parse(fs.readFileSync('./data/moran_swipe_lexicon.json','utf-8'));
const input = JSON.parse(fs.readFileSync(0,'utf-8'));
const cache = new Map();
function getDec(lay) {
  const kw = lay.key_width || 33, asp = lay.aspect || 1.6;
  const key = kw.toFixed(1)+'_'+asp.toFixed(2);
  if (cache.has(key)) return cache.get(key);
  const gapX = 4/kw, gapY = 8/kw, stepX = 1+gapX, stepY = asp+gapY;
  const kbW = 10 + 9*gapX;
  const centers = {};
  ['qwertyuiop','asdfghjkl','zxcvbnm'].forEach((row, ri) => {
    for (let i=0;i<row.length;i++) {
      const x = ri===0 ? 0.5+i*stepX : ri===1 ? 0.5*kbW+(i-4)*stepX : 0.5*kbW+(i-3)*stepX;
      centers[row[i]] = { x, y: 0.5*asp + ri*stepY };
    }
  });
  const dec = new Shark2Decoder(lex, centers);
  cache.set(key, dec);
  return dec;
}
function run(list, tkey) {
  let w1=0, w3=0, c1=0, c3=0;
  for (const r of list) {
    const dec = getDec(r.layout || {});
    const cands = dec.decode(r.points, 6);
    const tgt = r[tkey];
    const rank = cands.findIndex(c => c.word === tgt);
    if (rank === 0) w1++;
    if (rank >= 0 && rank < 3) w3++;
    // 键码级命中：只要 Top-1 / Top-3 命中的那个编码在词典里包含目标词（消除同码多词/单字固顶歧义）
    const okCode = (idx) => idx < cands.length && (dec.exactMap.get(cands[idx].code)?.[1] || []).some(p => p[0] === tgt);
    if (okCode(0)) c1++;
    if ([0,1,2].some(okCode)) c3++;
  }
  return { n: list.length, w1, w3, c1, c3 };
}
console.log(JSON.stringify({ ev60: run(input.ev60, 'target_word'), free141: run(input.free141, 'selected_word') }));
"""
    p = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        input=json.dumps({"ev60": ev60, "free141": free141}),
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(p.stdout)


def eval_emits(decoder: MoranTrieCtcDecoder, exact_words: dict, ev60, free141, npz_path: pathlib.Path, fw: float, fb: float):
    d = np.load(npz_path)
    def run(list_s, emits, tkey):
        w1 = w3 = c1 = c3 = 0
        for r, lp in zip(list_s, emits):
            cands = decoder.decode(lp, beam_width=80, top_k=6, freq_weight=fw, fixed_bonus=fb)
            tgt = r[tkey]
            rank = next((i for i, c in enumerate(cands) if c["word"] == tgt), -1)
            if rank == 0: w1 += 1
            if 0 <= rank < 3: w3 += 1
            # 编码桶包含目标词即视为编码正确命中
            ok_code = lambda idx: idx < len(cands) and tgt in exact_words.get(cands[idx]["code"], ())
            if ok_code(0): c1 += 1
            if any(ok_code(i) for i in range(3)): c3 += 1
        return {"n": len(list_s), "w1": w1, "w3": w3, "c1": c1, "c3": c3}
    return {
        "ev60": run(ev60, d["emits_60"], "target_word"),
        "free141": run(free141, d["emits_free"], "selected_word"),
    }


def fmt(res):
    n = res["n"]
    return f"词T1={res['w1']/n*100:5.1f}% 词T3={res['w3']/n*100:5.1f}% | 码T1={res['c1']/n*100:5.1f}% 码T3={res['c3']/n*100:5.1f}%"


def main():
    lex = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    dec = MoranTrieCtcDecoder(lex)
    exact_words = {e[0]: {w[0] for w in e[1]} for e in lex["entries"]}
    ev60, free141 = load_splits()

    rows = [
        ("M1 SHARK2 (v2词典同口径)", eval_shark2_v2(ev60, free141)),
        ("M2-A FUTO 零训练 (INT8, 1.0MB)", eval_emits(dec, exact_words, ev60, free141, ROOT / "data" / "recordings" / "futo_int8_cache.npz", 1.10, 0.20)),
        ("M2-B MoranSwipeNet v1 (零泄露, 2.9MB)", eval_emits(dec, exact_words, ev60, free141, ROOT / "models" / "v1" / "moran_net_blind_emits.npz", 1.05, 0.0)),
    ]
    extra_candidates = [
        ("M2-B MoranSwipeNet v2-Base (污染底座对照)", ROOT / "models" / "v2" / "v2_base_emits.npz", 0.95, 0.0),
        ("M2-B MoranSwipeNet v2-Personal (严隔60词)", ROOT / "models" / "v2" / "v2_personal_emits.npz", 0.95, 0.0),
        ("M2-B v3-Large-Base (7.7M全量黄金 零个人微调)", ROOT / "models" / "v3" / "v3_large_base_emits.npz", 0.85, 0.05),
        ("M2-B v3-Large 超级大老师 (7.7MB 严隔60词)", ROOT / "models" / "v3" / "v3_large_emits.npz", 0.85, 0.05),
        ("M2-B v3-Pro 主力蒸馏端侧 (2.86MB 严隔60词)", ROOT / "models" / "v3" / "v3_pro_emits.npz", 0.85, 0.05),
        ("M2-B v3-Tiny 超轻蒸馏端侧 (0.68MB 严隔60词)", ROOT / "models" / "v3" / "v3_tiny_emits.npz", 0.85, 0.05),
    ]
    for label, npz_p, fw, fb in extra_candidates:
        if npz_p.exists():
            rows.append((label, eval_emits(dec, exact_words, ev60, free141, npz_p, fw, fb)))
    print("=== 统一 v2 魔然词典同口径对比 (eval_60 / free_141) ===")
    for name, r in rows:
        print(f"\n[{name}]")
        print(f"  正式 60 词:   {fmt(r['ev60'])}")
        print(f"  真实文章 141: {fmt(r['free141'])}")


if __name__ == "__main__":
    main()
