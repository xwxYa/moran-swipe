/**
 * moran-swipe SHARK2 几何折线匹配引擎（零依赖 ES Module，浏览器与 Node.js 共用）
 *
 * 核心通道：
 * 1. 起终点空间桶剪枝（26x26 索引，每次仅精算相邻邻域内的候选码）
 * 2. 位置通道（Location Channel，端点加权 32 点等弧长均方根距离）
 * 3. 形状通道（Shape Channel，平移缩放归一化 32 点均方根距离，抗整体拇指偏移）
 * 4. 顶点贴近度（Vertex Proximity，抗快速滑行相位错位与中间键切角）
 * 5. 路径总长比值 + 魔然真实对数词频融合 + 同词多码自动去重
 */

export const RESAMPLE_N = 32;

export const QWERTY_ROWS = [
  ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
  ["a", "s", "d", "f", "g", "h", "j", "k", "l"],
  ["z", "x", "c", "v", "b", "n", "m"],
];

export const ROW_OFFSETS = [0.0, 0.5, 1.5];

export const ZRM_HINTS = {
  q: "iu", w: "ia/ua", e: "e", r: "uan/er", t: "ue", y: "ing/uai", u: "sh/u", i: "ch/i", o: "uo/o", p: "un",
  a: "a", s: "ong", d: "iang", f: "en", g: "eng", h: "ang", j: "an", k: "ao", l: "ai",
  z: "ei", x: "ie", c: "iao", v: "zh/ui", b: "ou", n: "in", m: "ian",
};

export const FLAG_FIXED = 1;
export const FLAG_FLY = 2;
export const FLAG_MULTI = 4;
export const FLAG_EXTRA = 8;
export const FLAG_CHAR_AUX = 16;

/**
 * 构建默认标准 QWERTY 归一化键位中心（以键宽 = 1.0 为单位）
 * @param {number} aspect 键高与键宽之比（手机竖屏常见 1.3 ~ 1.45）
 */
export function buildDefaultKeyCenters(aspect = 1.35) {
  const centers = {};
  for (let r = 0; r < QWERTY_ROWS.length; r++) {
    const row = QWERTY_ROWS[r];
    const xOff = ROW_OFFSETS[r];
    const y = (r + 0.5) * aspect;
    for (let c = 0; c < row.length; c++) {
      centers[row[c]] = { x: xOff + c + 0.5, y };
    }
  }
  return centers;
}

/** 合并相邻重复字母（滑行轨迹上连续同键不产生额外位移） */
export function collapseCode(code) {
  let out = "";
  let prev = "";
  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if (ch !== prev) {
      out += ch;
      prev = ch;
    }
  }
  return out;
}

/** 将原始点列等弧长重采样为 N 个点，输出扁平 Float32Array(2*N) 与总弧长 */
export function resamplePolyline(pts, n = RESAMPLE_N) {
  const out = new Float32Array(n * 2);
  const count = pts.length;
  if (count === 0) {
    return { loc: out, pathLen: 0, chordLen: 0 };
  }
  if (count === 1) {
    for (let i = 0; i < n; i++) {
      out[i * 2] = pts[0].x;
      out[i * 2 + 1] = pts[0].y;
    }
    return { loc: out, pathLen: 0, chordLen: 0 };
  }

  const cum = new Float64Array(count);
  let total = 0;
  for (let i = 1; i < count; i++) {
    const dx = pts[i].x - pts[i - 1].x;
    const dy = pts[i].y - pts[i - 1].y;
    total += Math.hypot(dx, dy);
    cum[i] = total;
  }

  const chordLen = Math.hypot(
    pts[count - 1].x - pts[0].x,
    pts[count - 1].y - pts[0].y,
  );

  if (total < 1e-6) {
    for (let i = 0; i < n; i++) {
      out[i * 2] = pts[0].x;
      out[i * 2 + 1] = pts[0].y;
    }
    return { loc: out, pathLen: 0, chordLen: 0 };
  }

  const step = total / (n - 1);
  let seg = 1;
  out[0] = pts[0].x;
  out[1] = pts[0].y;

  for (let i = 1; i < n - 1; i++) {
    const target = i * step;
    while (seg < count - 1 && cum[seg] < target) {
      seg++;
    }
    const segStart = cum[seg - 1];
    const segLen = cum[seg] - segStart;
    const t = segLen > 1e-9 ? (target - segStart) / segLen : 0;
    out[i * 2] = pts[seg - 1].x + (pts[seg].x - pts[seg - 1].x) * t;
    out[i * 2 + 1] = pts[seg - 1].y + (pts[seg].y - pts[seg - 1].y) * t;
  }

  out[(n - 1) * 2] = pts[count - 1].x;
  out[(n - 1) * 2 + 1] = pts[count - 1].y;

  return { loc: out, pathLen: total, chordLen };
}

/** 形状通道归一化：平移至质心并按最大包围盒边长缩放到单位尺度 */
export function normalizeShape(loc, n = RESAMPLE_N) {
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let sumX = 0, sumY = 0;

  for (let i = 0; i < n; i++) {
    const x = loc[i * 2];
    const y = loc[i * 2 + 1];
    sumX += x;
    sumY += y;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  const cx = sumX / n;
  const cy = sumY / n;
  const span = Math.max(maxX - minX, maxY - minY, 0.25);
  const inv = 1.0 / span;

  const shape = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    shape[i * 2] = (loc[i * 2] - cx) * inv;
    shape[i * 2 + 1] = (loc[i * 2 + 1] - cy) * inv;
  }
  return shape;
}

/** 构造位置通道端点加重权重表（首尾最准，中间容忍切角） */
function buildPointWeights(n = RESAMPLE_N) {
  const w = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const u = i / (n - 1);
    const edgeBoost = 1.0 + 1.2 * Math.pow(Math.abs(2 * u - 1), 3);
    w[i] = edgeBoost;
    sum += edgeBoost;
  }
  for (let i = 0; i < n; i++) {
    w[i] /= sum;
  }
  return w;
}

const POINT_WEIGHTS = buildPointWeights(RESAMPLE_N);

/** 默认可调超参数（经高/中频双集离线基准测试调优） */
export const DEFAULT_PARAMS = {
  startRadius: 2.05,
  endRadius: 2.05,
  minEndpointKeys: 6,
  // 几何与词频融合权重（平衡高频快滑容错与中低频词防抢跑）
  wLocation: 1.05,
  wShape: 9.50,
  wEndpoint: 1.05,
  wVertex: 0.80,
  wConvex: 0.35,      // 轻度二次凸项：放大远偏假候选代价，保护精准中频词
  wLengthUnder: 0.75, // 用户切角比模板短时温和惩罚
  wLengthOver: 2.85,  // 用户滑得很长却去配短模板时重罚
  wDir: 0.60,
  wFreq: 0.55,        // 魔然对数词频 log10(1+w) 权重
  fixedBonus: 0.10,   // 简码命中轻微加分
  duplicatePenalty: 0.04, // 含相邻同键码轻微让位（仍稳保 Top-3）
  keyRadiusTolerance: 0.18, // 顶点贴近容差（键宽内轻度免罚）
};

export class Shark2Decoder {
  /**
   * @param {object} lexicon build_lexicon.py 输出的词典 JSON 对象
   * @param {Record<string, {x:number, y:number}>} [keyCenters] 归一化键位中心（单位：键宽）
   * @param {Partial<typeof DEFAULT_PARAMS>} [params]
   */
  constructor(lexicon, keyCenters = buildDefaultKeyCenters(), params = {}) {
    this.meta = lexicon.meta || {};
    this.singles = lexicon.singles || {};
    this.fixedTap = lexicon.fixed_tap || {};
    this.tapChars = lexicon.tap_chars || {};
    this.rawEntries = lexicon.entries || [];
    this.params = { ...DEFAULT_PARAMS, ...params };

    // 飞键反向映射（如 qo -> [qx], xo -> [xq], wk -> [wz]），供点按单字与辅助码过滤兼容飞键
    this.flyReverse = {};
    const rules = this.meta.fly_rules || [];
    for (let i = 0; i < rules.length; i++) {
      const [src, dst] = rules[i];
      if (!this.flyReverse[dst]) this.flyReverse[dst] = [];
      if (!this.flyReverse[dst].includes(src)) this.flyReverse[dst].push(src);
    }

    // 点按精确查询表与轻量前缀索引
    this.exactMap = new Map();
    for (let i = 0; i < this.rawEntries.length; i++) {
      const e = this.rawEntries[i];
      this.exactMap.set(e[0], e);
    }

    // 全量 7,680 常用汉字自然码双辅助码查表（供「先滑输词，再辅助码精调 Smart Aux-First」毫秒级筛选）
    this.charAuxMap = new Map();
    const sylKeys = Object.keys(this.tapChars);
    for (let si = 0; si < sylKeys.length; si++) {
      const rows = this.tapChars[sylKeys[si]];
      for (let ri = 0; ri < rows.length; ri++) {
        const ch = rows[ri][0];
        const parts = String(rows[ri][1] || "").split("|");
        let list = this.charAuxMap.get(ch);
        if (!list) {
          list = [];
          this.charAuxMap.set(ch, list);
        }
        for (let pi = 0; pi < parts.length; pi++) {
          const a = parts[pi];
          if (a && !list.includes(a)) list.push(a);
        }
      }
    }

    this.keyCenters = null;
    this.keyList = [];
    this.buckets = null; // 26 * 26 起终点分桶
    this.setLayout(keyCenters);
  }

  /** 更新键盘布局并重建所有编码模板（切换横竖屏或键盘尺寸变化时调用） */
  setLayout(keyCenters) {
    this.keyCenters = keyCenters;
    this.keyList = Object.keys(keyCenters).map((ch) => ({
      ch,
      idx: ch.charCodeAt(0) - 97,
      x: keyCenters[ch].x,
      y: keyCenters[ch].y,
    }));

    const buckets = new Array(26 * 26);
    for (let i = 0; i < buckets.length; i++) buckets[i] = [];

    // 同一去重几何路径（例如 yxx 与 yx）可共享重采样计算
    const geomCache = new Map();

    for (let i = 0; i < this.rawEntries.length; i++) {
      const entry = this.rawEntries[i];
      const code = entry[0];
      const collapsed = collapseCode(code);
      if (collapsed.length < 2) continue;

      const sIdx = collapsed.charCodeAt(0) - 97;
      const eIdx = collapsed.charCodeAt(collapsed.length - 1) - 97;
      if (sIdx < 0 || sIdx >= 26 || eIdx < 0 || eIdx >= 26) continue;

      let geom = geomCache.get(collapsed);
      if (!geom) {
        const verts = new Array(collapsed.length);
        let valid = true;
        for (let k = 0; k < collapsed.length; k++) {
          const pt = keyCenters[collapsed[k]];
          if (!pt) {
            valid = false;
            break;
          }
          verts[k] = pt;
        }
        if (!valid) continue;

        const { loc, pathLen, chordLen } = resamplePolyline(verts, RESAMPLE_N);
        const shape = normalizeShape(loc, RESAMPLE_N);
        const vx = new Float32Array(verts.length);
        const vy = new Float32Array(verts.length);
        for (let k = 0; k < verts.length; k++) {
          vx[k] = verts[k].x;
          vy[k] = verts[k].y;
        }
        const dx = verts[verts.length - 1].x - verts[0].x;
        const dy = verts[verts.length - 1].y - verts[0].y;
        const dNorm = Math.hypot(dx, dy) || 1;
        geom = {
          loc,
          shape,
          pathLen,
          chordLen,
          vx,
          vy,
          dirX: dx / dNorm,
          dirY: dy / dNorm,
        };
        geomCache.set(collapsed, geom);
      }

      buckets[sIdx * 26 + eIdx].push({
        code,
        collapsed,
        hasDup: collapsed.length < code.length,
        words: entry[1],
        topLogW: entry[2],
        flags: entry[3],
        fixedCount: entry[4] || 0,
        geom,
      });
    }

    this.buckets = buckets;
  }

  /** 根据归一化坐标找最近的按键（用于单点识别） */
  nearestKey(x, y) {
    let bestCh = "";
    let bestD2 = Infinity;
    for (let i = 0; i < this.keyList.length; i++) {
      const k = this.keyList[i];
      const dx = x - k.x;
      const dy = y - k.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestCh = k.ch;
      }
    }
    return bestCh;
  }

  /** 收集某个双拼音节（含飞键源音节）下的单字辅助码列表 */
  _getCharsForSyllable(syl) {
    const out = [];
    const seen = new Set();
    const sources = [syl, ...(this.flyReverse[syl] || [])];
    for (let si = 0; si < sources.length; si++) {
      const list = this.tapChars[sources[si]];
      if (!list) continue;
      for (let i = 0; i < list.length; i++) {
        const row = list[i];
        if (!seen.has(row[0])) {
          seen.add(row[0]);
          out.push(row);
        }
      }
    }
    if (sources.length > 1) {
      out.sort((a, b) => b[2] - a[2]);
    }
    return out;
  }

  /**
   * 1:1 复刻电脑端魔然点按查词：
   * - 1~3 码：moran_fixed_simp 固顶原序最前 -> moran.chars 单字与实时辅助码筛选 -> 高频前缀补全
   * - 4 码：moran.base 词组（动词模式词频优先）+ moran.chars 双辅助码精确单字
   * - 5 码且以 o 结尾（YYXXo）：魔然全码强筛单字
   */
  lookupTap(buffer, topK = 16) {
    const code = (buffer || "").toLowerCase();
    if (!code) return [];
    const results = [];
    const seen = new Set();

    const push = (word, matchedCode, flags, source, auxHint = "") => {
      if (seen.has(word)) return;
      seen.add(word);
      results.push({
        word,
        code: matchedCode,
        auxHint,
        score: 100 - results.length,
        flags,
        source,
      });
    };

    const len = code.length;

    // 1) 1 码：一简主选与次选（k -> 可/可以, m -> 没/没有, l -> 了, g -> 个/感觉），
    //    随后按单字真实词频补全该声母开头的全量高频单字（对齐电脑端单字母翻页体验）
    if (len === 1) {
      const list = this.fixedTap[code] || this.singles[code] || [];
      for (let i = 0; i < list.length; i++) {
        push(list[i], code, FLAG_FIXED, "single");
      }
      const initialChars = [];
      const sylKeys = Object.keys(this.tapChars);
      for (let si = 0; si < sylKeys.length; si++) {
        const syl = sylKeys[si];
        if (syl[0] !== code) continue;
        const rows = this.tapChars[syl];
        for (let ri = 0; ri < rows.length && ri < 12; ri++) {
          initialChars.push([rows[ri][0], rows[ri][1], rows[ri][2], syl]);
        }
      }
      initialChars.sort((a, b) => b[2] - a[2]);
      for (let i = 0; i < initialChars.length && results.length < topK; i++) {
        const [ch, auxStr, _w, syl] = initialChars[i];
        push(ch, syl, 0, "tap-initial", String(auxStr || "").split("|")[0]);
      }
      return results.slice(0, topK);
    }

    // 2) 2 码：先出电脑端 fixed_tap 固顶原序（如 uh->上/伤害, ys->用/意思, lz->类, ci->此），再按 moran.chars 真实词频补全全量单字
    if (len === 2) {
      const fixedList = this.fixedTap[code] || [];
      for (let i = 0; i < fixedList.length; i++) {
        push(fixedList[i], code, FLAG_FIXED, "tap-fixed");
      }
      const chars = this._getCharsForSyllable(code);
      for (let i = 0; i < chars.length && results.length < topK; i++) {
        const [ch, auxStr] = chars[i];
        push(ch, code, 0, "tap-char", auxStr.split("|")[0]);
      }
      const exact = this.exactMap.get(code);
      if (exact) {
        for (let i = 0; i < exact[1].length && results.length < topK; i++) {
          push(exact[1][i][0], code, exact[3], "tap-exact");
        }
      }
      return results.slice(0, topK);
    }

    // 3) 3 码：先出 fixed_tap 固顶（含 lzs->累, ciy->词, uiy->识, yxx->一些），
    //    再按「主辅助码优先、异形备选次之」实时筛选 moran.chars（如 uiy -> 识/试/诗/誓/式）
    if (len === 3) {
      const fixedList = this.fixedTap[code] || [];
      for (let i = 0; i < fixedList.length; i++) {
        push(fixedList[i], code, FLAG_FIXED, "tap-fixed");
      }
      const syl = code.slice(0, 2);
      const aux1 = code[2];
      const chars = this._getCharsForSyllable(syl);
      const primaryHits = [];
      const secondaryHits = [];
      for (let i = 0; i < chars.length; i++) {
        const [ch, auxStr] = chars[i];
        const auxParts = String(auxStr || "").split("|");
        if (auxParts[0] && auxParts[0][0] === aux1) {
          primaryHits.push([ch, auxParts[0]]);
        } else {
          const alt = auxParts.slice(1).find((a) => a[0] === aux1);
          if (alt) secondaryHits.push([ch, alt]);
        }
      }
      for (let i = 0; i < primaryHits.length && results.length < topK; i++) {
        push(primaryHits[i][0], code, FLAG_CHAR_AUX, "tap-char-aux1", primaryHits[i][1]);
      }
      for (let i = 0; i < secondaryHits.length && results.length < topK; i++) {
        push(secondaryHits[i][0], code, FLAG_CHAR_AUX, "tap-char-aux1", secondaryHits[i][1]);
      }
      const exact = this.exactMap.get(code);
      if (exact) {
        for (let i = 0; i < exact[1].length && results.length < topK; i++) {
          push(exact[1][i][0], code, exact[3], "tap-exact");
        }
      }
    }

    // 4) 5 码全码单字强筛（YYXXo，贴合 moran.yaml generate_code）
    if (len === 5 && code[4] === "o") {
      const syl = code.slice(0, 2);
      const aux2 = code.slice(2, 4);
      const chars = this._getCharsForSyllable(syl);
      for (let i = 0; i < chars.length && results.length < topK; i++) {
        const [ch, auxStr] = chars[i];
        if (auxStr.split("|").includes(aux2)) {
          push(ch, code, FLAG_CHAR_AUX, "tap-char-aux2", aux2);
        }
      }
      return results.slice(0, topK);
    }

    // 5) 4+ 码：精确词组与 4 码双辅助码单字（如 uiyu->试, lzst->累, ciys->词）按实用高频合理排序
    if (len >= 4) {
      const exact = this.exactMap.get(code);
      const exactWords = exact ? exact[1] : [];
      const charAux2Hits = [];
      if (len === 4) {
        const syl = code.slice(0, 2);
        const aux2 = code.slice(2, 4);
        const chars = this._getCharsForSyllable(syl);
        for (let i = 0; i < chars.length; i++) {
          const [ch, auxStr, cw] = chars[i];
          const parts = String(auxStr || "").split("|");
          if (parts.includes(aux2)) {
            charAux2Hits.push({ ch, aux2, cw: cw || 0, primary: parts[0] === aux2 });
          }
        }
      }
      // 动词模式默认高词频词组在前，但当 4 码精确双辅码单字极高频而同码词组低频（如 uiyu: 试 vs 食欲），让精准高频单字紧跟首位或置顶
      const topWordFreq = exactWords.length > 0 ? exactWords[0][1] : 0;
      const topCharPrimary = charAux2Hits.find((h) => h.primary);
      if (topCharPrimary && topCharPrimary.cw >= 200000 && topWordFreq < 15000) {
        push(topCharPrimary.ch, code, FLAG_CHAR_AUX, "tap-char-aux2", topCharPrimary.aux2);
      }
      for (let i = 0; i < exactWords.length && results.length < topK; i++) {
        push(exactWords[i][0], code, exact[3], "tap-exact");
      }
      for (let i = 0; i < charAux2Hits.length && results.length < topK; i++) {
        const h = charAux2Hits[i];
        push(h.ch, code, FLAG_CHAR_AUX, "tap-char-aux2", h.aux2);
      }
    }

    // 6) 若精确候选不足，补充高频前缀匹配
    if (results.length < topK) {
      for (let i = 0; i < this.rawEntries.length && results.length < topK; i++) {
        const entry = this.rawEntries[i];
        const eCode = entry[0];
        if (eCode.length > len && eCode.startsWith(code)) {
          for (let wi = 0; wi < entry[1].length && results.length < topK; wi++) {
            push(entry[1][wi][0], eCode, entry[3], "tap-prefix");
          }
        }
      }
    }

    return results.slice(0, topK);
  }

  /**
   * 检查单个汉字是否匹配 1~2 位自然码辅助码前缀，返回 { code, primary }（区分主辅码与异形备选）
   */
  _matchCharAux(ch, aux) {
    const list = this.charAuxMap.get(ch);
    if (!list) return null;
    if (list[0] && list[0].startsWith(aux)) {
      return { code: list[0], primary: true };
    }
    for (let i = 1; i < list.length; i++) {
      if (list[i].startsWith(aux)) return { code: list[i], primary: false };
    }
    return null;
  }

  /**
   * 「先滑输词，再辅助码精调（Smart Aux-First）」过滤器：
   * - 场景 A（首位滑行候选是 2 键纯音节，如滑 ui / py / lz 后点辅码）：
   *   直接置顶该音节的电脑端三码固顶字 + 主辅助码单字（如 滑 ui 点 y -> 识/试/诗/誓，滑 py 点 u -> 屏），
   *   绝不被展开的多字词把单字挤出首屏！
   * - 场景 B（首位滑行候选是多字词，如滑 uizl 后点 b）：
   *   优先按候选词首字主辅码 -> 末字主辅码 -> 异形辅码筛选（如 滑 uizl 点 b -> 实在 跃居首位）！
   * - 返回空数组即无缝锁定当前词并将该单点字母转为新一简字。
   */
  filterSwipeByAux(baseCandidates, auxBuffer, topK = 32) {
    const aux = (auxBuffer || "").toLowerCase();
    if (!aux || !baseCandidates || baseCandidates.length === 0) return [];

    const out = [];
    const seen = new Set();
    const push = (word, code, flags, score, auxHint) => {
      if (seen.has(word)) return;
      seen.add(word);
      out.push({
        word,
        code,
        flags,
        score,
        auxHint,
        source: "swipe-aux",
      });
    };

    const appendSyllableAuxChars = (syl, baseScore) => {
      // 1) 若是 1 位辅助码，优先出电脑端 fixed_tap[syl + aux] 固顶（如 uiy -> 识, lzs -> 累, ciy -> 词）
      if (aux.length === 1) {
        const fixedList = this.fixedTap[syl + aux] || [];
        for (let fi = 0; fi < fixedList.length && out.length < topK; fi++) {
          const w = fixedList[fi];
          const m = Array.from(w).length === 1 ? this._matchCharAux(w, aux) : null;
          push(w, `${syl}+${aux}`, FLAG_FIXED, baseScore + 3.0 - fi * 0.05, m ? m.code : aux);
        }
      }
      // 2) 再按「主辅助码优先、异形备选次之」输出该音节全量匹配单字（如 ui + y -> 试/诗/誓 在 式(gy|yg) 之前！）
      const chars = this._getCharsForSyllable(syl);
      const secChars = [];
      for (let ci = 0; ci < chars.length && out.length < topK; ci++) {
        const [ch, auxStr] = chars[ci];
        const parts = String(auxStr || "").split("|");
        if (parts[0] && parts[0].startsWith(aux)) {
          push(ch, `${syl}+${aux}`, FLAG_CHAR_AUX, baseScore + 2.5 - 0.02 * ci, parts[0]);
        } else {
          const alt = parts.slice(1).find((a) => a.startsWith(aux));
          if (alt) secChars.push([ch, alt, ci]);
        }
      }
      for (let si = 0; si < secChars.length && out.length < topK; si++) {
        const [ch, alt, ci] = secChars[si];
        push(ch, `${syl}+${aux}`, FLAG_CHAR_AUX, baseScore + 1.5 - 0.02 * ci, alt);
      }
    };

    const top0 = baseCandidates[0];
    const topIs2KeySyl = Boolean(top0 && top0.code && top0.code.length === 2);

    // 场景 A：刚滑出 2 键纯音节（如 ui / py / lz），先把该音节单字辅码精调结果置顶，绝不被多字词霸屏！
    if (topIs2KeySyl) {
      appendSyllableAuxChars(top0.code, top0.score ?? 10);
    }

    // 展开当前滑行候选池（含 Top-5 同码桶词条），按首字主辅码 -> 末字主辅码 -> 异形辅码筛选
    const expanded = [];
    const expSeen = new Set();
    for (let i = 0; i < baseCandidates.length; i++) {
      const c = baseCandidates[i];
      if (!expSeen.has(c.word)) {
        expSeen.add(c.word);
        expanded.push({ word: c.word, code: c.code, flags: c.flags || 0, baseScore: c.score ?? (50 - i) });
      }
      if (i < 5 && c.code) {
        const entry = this.exactMap.get(c.code);
        if (entry) {
          const words = entry[1];
          for (let wi = 0; wi < words.length && wi < 12; wi++) {
            const w = words[wi][0];
            if (!expSeen.has(w)) {
              expSeen.add(w);
              expanded.push({
                word: w,
                code: c.code,
                flags: entry[3] || 0,
                baseScore: (c.score ?? (50 - i)) - 0.15 * (wi + 1),
              });
            }
          }
        }
      }
    }

    const pFirst = [];
    const pLast = [];
    const sAny = [];
    for (let i = 0; i < expanded.length; i++) {
      const item = expanded[i];
      const chars = Array.from(item.word);
      if (chars.length === 0) continue;
      const mFirst = this._matchCharAux(chars[0], aux);
      if (mFirst && mFirst.primary) {
        pFirst.push({ ...item, auxHint: mFirst.code });
        continue;
      }
      const mLast = chars.length >= 2 ? this._matchCharAux(chars[chars.length - 1], aux) : null;
      if (mLast && mLast.primary) {
        pLast.push({ ...item, auxHint: `·${mLast.code}` });
        continue;
      }
      if (mFirst) {
        sAny.push({ ...item, auxHint: mFirst.code });
      } else if (mLast) {
        sAny.push({ ...item, auxHint: `·${mLast.code}` });
      }
    }

    for (let i = 0; i < pFirst.length && out.length < topK; i++) {
      const it = pFirst[i];
      push(it.word, `${it.code}+${aux}`, it.flags, it.baseScore + 2.0, it.auxHint);
    }
    for (let i = 0; i < pLast.length && out.length < topK; i++) {
      const it = pLast[i];
      push(it.word, `${it.code}+${aux}`, it.flags, it.baseScore + 1.0, it.auxHint);
    }
    for (let i = 0; i < sAny.length && out.length < topK; i++) {
      const it = sAny[i];
      push(it.word, `${it.code}+${aux}`, it.flags, it.baseScore + 0.5, it.auxHint);
    }

    // 补充其余 Top-3 候选中的 2 键纯双拼音节单字（防前 3 名次选是目标音节）
    const checkedSyls = new Set(topIs2KeySyl ? [top0.code] : []);
    for (let i = 0; i < Math.min(3, baseCandidates.length) && out.length < topK; i++) {
      const c = baseCandidates[i];
      const syl = c.code && c.code.length === 2 ? c.code : "";
      if (!syl || checkedSyls.has(syl)) continue;
      checkedSyls.add(syl);
      appendSyllableAuxChars(syl, c.score ?? 10);
    }

    return out.slice(0, topK);
  }

  /**
   * 解码一条滑行轨迹，返回 Top-K 去重候选词
   * @param {Array<{x:number, y:number, t?:number}>} points 已归一化到与 keyCenters 同尺度的点列
   * @param {number} [topK=8]
   */
  decode(points, topK = 8) {
    if (!points || points.length < 2 || !this.buckets) {
      return [];
    }

    const p = this.params;
    const { loc: uLoc, pathLen: uLen, chordLen: uChord } = resamplePolyline(points, RESAMPLE_N);
    if (uLen < 0.25) {
      const k = this.nearestKey(points[0].x, points[0].y);
      return this.lookupTap(k, topK);
    }
    const uShape = normalizeShape(uLoc, RESAMPLE_N);

    const sx = uLoc[0];
    const sy = uLoc[1];
    const ex = uLoc[(RESAMPLE_N - 1) * 2];
    const ey = uLoc[(RESAMPLE_N - 1) * 2 + 1];
    const udx = ex - sx;
    const udy = ey - sy;
    const udNorm = Math.hypot(udx, udy) || 1;
    const uDirX = udx / udNorm;
    const uDirY = udy / udNorm;

    // 1) 起终点空间邻域筛选
    const startCands = [];
    const endCands = [];
    for (let i = 0; i < this.keyList.length; i++) {
      const k = this.keyList[i];
      const sd = Math.hypot(sx - k.x, sy - k.y);
      const ed = Math.hypot(ex - k.x, ey - k.y);
      startCands.push({ idx: k.idx, d: sd });
      endCands.push({ idx: k.idx, d: ed });
    }
    startCands.sort((a, b) => a.d - b.d);
    endCands.sort((a, b) => a.d - b.d);

    const sKeys = [];
    for (let i = 0; i < startCands.length; i++) {
      if (startCands[i].d <= p.startRadius || i < p.minEndpointKeys) {
        sKeys.push(startCands[i]);
      } else {
        break;
      }
    }
    const eKeys = [];
    for (let i = 0; i < endCands.length; i++) {
      if (endCands[i].d <= p.endRadius || i < p.minEndpointKeys) {
        eKeys.push(endCands[i]);
      } else {
        break;
      }
    }

    // 判断用户轨迹是否接近纯直线（2 键短滑特征）
    const uStraightness = uChord / Math.max(uLen, 1e-4);

    // 2) 遍历命中的起终点桶，维护候选编码池
    const scoredCodes = [];
    let minKeepScore = -Infinity;
    const poolLimit = Math.max(topK * 4, 24);

    for (let si = 0; si < sKeys.length; si++) {
      const sk = sKeys[si];
      const baseRow = sk.idx * 26;
      const sDist2 = sk.d * sk.d;

      for (let ei = 0; ei < eKeys.length; ei++) {
        const ek = eKeys[ei];
        const bucket = this.buckets[baseRow + ek.idx];
        if (!bucket || bucket.length === 0) continue;

        const epDist = Math.sqrt(0.5 * (sDist2 + ek.d * ek.d));
        const epPenalty = p.wEndpoint * epDist;

        for (let bi = 0; bi < bucket.length; bi++) {
          const item = bucket[bi];
          const g = item.geom;

          // 路径总长误差（提前剪枝明显不匹配的长度）
          const lenDiff = uLen - g.pathLen;
          const denom = Math.max(uLen, g.pathLen, 0.8);
          let lenPenalty;
          if (lenDiff < 0) {
            // 用户切角导致实滑略短于折线
            const relShort = -lenDiff / denom;
            if (relShort > 0.68) continue;
            lenPenalty = p.wLengthUnder * relShort;
          } else {
            const relLong = lenDiff / denom;
            if (relLong > 0.65) continue;
            lenPenalty = p.wLengthOver * relLong;
          }

          // 位置通道：加权均方根距离
          const tLoc = g.loc;
          let locSum2 = 0;
          for (let j = 0; j < RESAMPLE_N; j++) {
            const dx = uLoc[j * 2] - tLoc[j * 2];
            const dy = uLoc[j * 2 + 1] - tLoc[j * 2 + 1];
            locSum2 += POINT_WEIGHTS[j] * (dx * dx + dy * dy);
          }
          const dLoc = Math.sqrt(locSum2);

          // 形状通道：单位框归一化均方根距离
          const tShape = g.shape;
          let shapeSum2 = 0;
          for (let j = 0; j < RESAMPLE_N; j++) {
            const dx = uShape[j * 2] - tShape[j * 2];
            const dy = uShape[j * 2 + 1] - tShape[j * 2 + 1];
            shapeSum2 += dx * dx + dy * dy;
          }
          const dShape = Math.sqrt(shapeSum2 / RESAMPLE_N);

          // 顶点贴近度：检查每个中间转折键到用户轨迹的最近距离
          let dVertex = 0;
          const vCount = g.vx.length;
          if (vCount > 2) {
            let vSum = 0;
            for (let vi = 1; vi < vCount - 1; vi++) {
              const kvx = g.vx[vi];
              const kvy = g.vy[vi];
              let bestD2 = Infinity;
              for (let j = 0; j < RESAMPLE_N; j++) {
                const dx = uLoc[j * 2] - kvx;
                const dy = uLoc[j * 2 + 1] - kvy;
                const d2 = dx * dx + dy * dy;
                if (d2 < bestD2) bestD2 = d2;
              }
              const d = Math.max(0, Math.sqrt(bestD2) - p.keyRadiusTolerance);
              vSum += d;
            }
            dVertex = vSum / (vCount - 2);
          }

          // 首尾方向夹角惩罚（对近直线与首尾向量偏移敏感）
          const dirCos = Math.max(-1, Math.min(1, uDirX * g.dirX + uDirY * g.dirY));
          const dirPenalty = p.wDir * (1.0 - dirCos) * (0.5 + 0.5 * uStraightness);

          // 综合几何代价（越小越好）：线性主项 + 轻度二次凸项抑制远偏高频词抢跑
          const geomCost =
            p.wLocation * dLoc +
            p.wShape * dShape +
            p.wConvex * (dLoc * dLoc + 18.0 * dShape * dShape) +
            epPenalty +
            p.wVertex * dVertex +
            lenPenalty +
            dirPenalty +
            (item.hasDup ? p.duplicatePenalty : 0);

          const fixedBonus = (item.flags & FLAG_FIXED) ? p.fixedBonus : 0;
          const topScore = -geomCost + p.wFreq * item.topLogW + fixedBonus;

          if (scoredCodes.length < poolLimit || topScore > minKeepScore) {
            scoredCodes.push({
              item,
              geomCost,
              dLoc,
              dShape,
              dVertex,
              epDist,
              fixedBonus,
              topScore,
            });
            if (scoredCodes.length > poolLimit * 2) {
              scoredCodes.sort((a, b) => b.topScore - a.topScore);
              scoredCodes.length = poolLimit;
              minKeepScore = scoredCodes[poolLimit - 1].topScore;
            }
          }
        }
      }
    }

    scoredCodes.sort((a, b) => b.topScore - a.topScore);
    if (scoredCodes.length > poolLimit) scoredCodes.length = poolLimit;

    // 3) 展开编码桶内候选词并按词条文本去重（仅对真实 fixed 固顶项维持电脑端原始顺位，后续单字回归自身词频防挤占前三）
    const wordBest = new Map();
    for (let i = 0; i < scoredCodes.length; i++) {
      const sc = scoredCodes[i];
      const { item, geomCost, fixedBonus, topScore } = sc;
      const words = item.words;
      const fixedKeep = item.code.length <= 3 ? item.fixedCount : 0;
      let prevFixedScore = topScore;

      for (let wi = 0; wi < words.length; wi++) {
        const [word, weight] = words[wi];
        let score;
        if (wi < fixedKeep) {
          score = topScore - wi * 0.10;
          prevFixedScore = score;
        } else {
          const logW = Math.log10(1 + Math.max(1, weight));
          const natural = -geomCost + p.wFreq * logW - (wi - fixedKeep + 1) * 0.18;
          score = fixedKeep > 0 ? Math.min(prevFixedScore - 0.12 - (wi - fixedKeep) * 0.14, natural) : natural;
        }
        const prev = wordBest.get(word);
        if (!prev || score > prev.score) {
          wordBest.set(word, {
            word,
            code: item.code,
            weight,
            score,
            geomCost,
            dLoc: sc.dLoc,
            dShape: sc.dShape,
            flags: item.flags,
            source: "swipe",
          });
        }
      }
    }

    const finalList = Array.from(wordBest.values());
    finalList.sort((a, b) => b.score - a.score);
    return finalList.slice(0, topK);
  }
}
