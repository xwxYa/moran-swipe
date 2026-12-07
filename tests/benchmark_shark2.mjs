#!/usr/bin/env node
/**
 * SHARK2 离线回归测试与三档真实拇指轨迹仿真基准评测
 * 用法：node tests/benchmark_shark2.mjs
 */

import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import {
  Shark2Decoder,
  buildDefaultKeyCenters,
  collapseCode,
  FLAG_FLY,
} from "../web/shark2.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const LEXICON_PATH = path.join(ROOT, "data", "moran_swipe_lexicon.json");

// 可复现伪随机数生成器（Mulberry32）
function makeRng(seed = 20261206) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * 模拟真手指拇指滑行轨迹：
 * 1) 整体手掌系统漂移 (shiftX, shiftY)
 * 2) 每个按键中心高斯落点误差 (jitter)
 * 3) 中间转折键 Chaikin 切角圆润化 (cornerCut，模拟快速偷懒连滑)
 * 4) 轻度弓形拇指弧度偏移 (arc)
 */
function simulateThumbSwipe(code, centers, cfg, rng) {
  const collapsed = collapseCode(code);
  const raw = [];
  const shiftX = (rng() * 2 - 1) * cfg.shift;
  const shiftY = (rng() * 2 - 1) * cfg.shift;

  for (let i = 0; i < collapsed.length; i++) {
    const c = centers[collapsed[i]];
    const epScale = i === 0 || i === collapsed.length - 1 ? 0.72 : 1.0;
    raw.push({
      x: c.x + shiftX + randn(rng) * cfg.jitter * epScale,
      y: c.y + shiftY + randn(rng) * cfg.jitter * epScale,
    });
  }

  // 对中间顶点做切角平滑（类似人类拇指在中间键未停顿直接圆角掠过）
  let pts = raw;
  if (pts.length >= 3 && cfg.cornerCut > 0) {
    const smooth = [pts[0]];
    const cut = cfg.cornerCut;
    for (let i = 1; i < pts.length - 1; i++) {
      const prev = pts[i - 1];
      const curr = pts[i];
      const next = pts[i + 1];
      const pBefore = {
        x: curr.x * (1 - cut) + prev.x * cut,
        y: curr.y * (1 - cut) + prev.y * cut,
      };
      const pAfter = {
        x: curr.x * (1 - cut) + next.x * cut,
        y: curr.y * (1 - cut) + next.y * cut,
      };
      // 二次贝塞尔采样 5 点穿过切角圆弧
      for (let s = 0; s <= 4; s++) {
        const t = s / 4;
        const u = 1 - t;
        smooth.push({
          x: u * u * pBefore.x + 2 * u * t * curr.x + t * t * pAfter.x,
          y: u * u * pBefore.y + 2 * u * t * curr.y + t * t * pAfter.y,
        });
      }
    }
    smooth.push(pts[pts.length - 1]);
    pts = smooth;
  }

  // 密集线性插值并叠加微小手指弓形抖动
  const dense = [];
  const arcMag = randn(rng) * cfg.arc;
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const segLen = Math.hypot(dx, dy);
    const steps = Math.max(4, Math.round(segLen * 6));
    const nx = segLen > 1e-4 ? -dy / segLen : 0;
    const ny = segLen > 1e-4 ? dx / segLen : 0;
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      const bow = Math.sin(Math.PI * t) * arcMag;
      dense.push({
        x: a.x + dx * t + nx * bow + randn(rng) * 0.02,
        y: a.y + dy * t + ny * bow + randn(rng) * 0.02,
      });
    }
  }
  dense.push(pts[pts.length - 1]);
  return dense;
}

// 1) 加载真实编译好的词典
assert.ok(fs.existsSync(LEXICON_PATH), `词典不存在: ${LEXICON_PATH}`);
const lexicon = JSON.parse(fs.readFileSync(LEXICON_PATH, "utf-8"));
const centers = buildDefaultKeyCenters(1.35);

const tBuild0 = performance.now();
const decoder = new Shark2Decoder(lexicon, centers);
const tBuildMs = performance.now() - tBuild0;

// 2) 基础功能断言：一简单点、二简、三简、飞键精确解码
assert.equal(decoder.lookupTap("w")[0].word, "我");
assert.equal(decoder.lookupTap("u")[0].word, "是");
assert.equal(decoder.lookupTap("n")[0].word, "你");
assert.equal(decoder.lookupTap("je")[0].word, "就是");
assert.equal(decoder.lookupTap("yxx")[0].word, "一些");
assert.equal(decoder.lookupTap("ynwk")[0].word, "因为");

// 构造四类评测集（全部基于用户魔然真实词库）
const shortCases = [
  ["je", "就是"], ["du", "但是"], ["yg", "一个"], ["yxx", "一些"], ["vg", "这个"],
  ["veg", "这个"], ["sm", "什么"], ["rg", "如果"], ["xz", "现在"], ["vd", "知道"],
  ["yw", "因为"], ["aj", "安静"], ["al", "案例"], ["ap", "安排"], ["aq", "安全"],
  ["bmi", "编程"], ["bug", "不过"], ["deh", "的话"], ["bzj", "背景"], ["ky", "可以"],
  ["wm", "我们"], ["tm", "他们"], ["zj", "自己"], ["sh", "时候"], ["wt", "问题"],
  ["xh", "喜欢"], ["jd", "觉得"], ["yj", "已经"], ["fc", "非常"], ["js", "就是"],
].filter(([c, w]) => {
  const e = decoder.exactMap.get(c);
  return e && e[1].some((pair) => pair[0] === w);
});

const twoCharCases = [
  ["jqui", "就是"], ["djui", "但是"], ["yige", "一个"], ["vege", "这个"], ["keyi", "可以"],
  ["womf", "我们"], ["ynwz", "因为"], ["ziji", "自己"], ["mzyb", "没有"], ["tamf", "他们"],
  ["xmzl", "现在"], ["yixx", "一些"], ["yijy", "已经"], ["wfti", "问题"], ["fzih", "非常"],
  ["yygl", "应该"], ["ufme", "什么"], ["xihr", "喜欢"], ["jtde", "觉得"], ["ubji", "手机"],
  ["vidk", "知道"], ["jntm", "今天"], ["uihb", "时候"], ["dmnk", "电脑"], ["igxu", "程序"],
  ["myqm", "面前"], ["rugc", "如果"], ["rugo", "如果"], ["klnf", "可能"], ["kenf", "可能"],
  ["kliu", "开始"], ["klui", "开始"], ["gzjo", "感觉"], ["gjje", "感觉"], ["gjjt", "感觉"],
  ["uijm", "时间"], ["difh", "地方"], ["gsvo", "工作"], ["ufhh", "生活"], ["ufho", "生活"],
  ["pgyb", "朋友"], ["dajw", "大家"], ["uijx", "世界"], ["gujx", "关系"],
  ["grxi", "关系"], ["xtyk", "需要"], ["xuyk", "需要"], ["fauh", "发现"], ["faxm", "发现"],
  ["jxyk", "重要"], ["vsyk", "重要"], ["bmhu", "变化"], ["bmhw", "变化"], ["myti", "明天"],
  ["mytm", "明天"], ["uuru", "输入"], ["hwxy", "滑行"], ["udpn", "双拼"], ["fzjm", "飞键"],
].filter(([c, w]) => {
  const e = decoder.exactMap.get(c);
  return e && e[1].some((pair) => pair[0] === w);
});

// 从词典中自动抽取高频 4 键两字词补齐到 80 个，避免手工偏置
const seenTwo = new Set(twoCharCases.map(([c]) => c));
for (const entry of lexicon.entries) {
  if (twoCharCases.length >= 80) break;
  const [code, words] = entry;
  if (code.length === 4 && words[0][0].length === 2 && collapseCode(code).length >= 3 && !seenTwo.has(code)) {
    twoCharCases.push([code, words[0][0]]);
    seenTwo.add(code);
  }
}

// 飞键词测试集：手选 + 词典自动抽样最高频 30 条飞键词
const flyCases = [];
const seenFly = new Set();
for (const [c, w] of [["ynwk", "因为"], ["qoui", "切实"], ["xoxi", "休息"], ["wkufme", "为什么"]]) {
  const e = decoder.exactMap.get(c);
  if (e && e[1].some((pair) => pair[0] === w)) {
    flyCases.push([c, w]);
    seenFly.add(c);
  }
}
for (const entry of lexicon.entries) {
  if (flyCases.length >= 35) break;
  const [code, words, , flags] = entry;
  if ((flags & FLAG_FLY) && code.length >= 4 && collapseCode(code).length >= 3 && !seenFly.has(code)) {
    flyCases.push([code, words[0][0]]);
    seenFly.add(code);
  }
}

// 三字词（6 键）自动抽样最高频 30 条
const threeCharCases = [];
for (const entry of lexicon.entries) {
  if (threeCharCases.length >= 30) break;
  const [code, words] = entry;
  if (code.length === 6 && words[0][0].length === 3 && collapseCode(code).length >= 5) {
    threeCharCases.push([code, words[0][0]]);
  }
}

// 中频两字词抽样（词频 200~2500，防止词频权重过高欺负日常实词）
const midFreqCases = [];
let midStep = 0;
for (const entry of lexicon.entries) {
  const [code, words] = entry;
  const w = words[0][1];
  if (code.length === 4 && words[0][0].length === 2 && collapseCode(code).length >= 3 && w >= 200 && w <= 2500) {
    midStep++;
    if (midStep % 220 === 0) midFreqCases.push([code, words[0][0]]);
    if (midFreqCases.length >= 40) break;
  }
}

const suites = [
  { name: "2~3键简码", cases: shortCases },
  { name: "4键高频两字", cases: twoCharCases },
  { name: "4键中频两字", cases: midFreqCases },
  { name: "飞键衍生词", cases: flyCases },
  { name: "6键三字双拼", cases: threeCharCases },
];

const levels = [
  { name: "L1_规整手势", jitter: 0.18, shift: 0.14, cornerCut: 0.18, arc: 0.08, trials: 3 },
  { name: "L2_日常快滑", jitter: 0.32, shift: 0.28, cornerCut: 0.34, arc: 0.14, trials: 3 },
  { name: "L3_重度飘移", jitter: 0.44, shift: 0.40, cornerCut: 0.44, arc: 0.20, trials: 3 },
];

console.log(`=== SHARK2 离线基准测试 ===`);
console.log(`模板构建耗时: ${tBuildMs.toFixed(1)} ms | 词典唯一编码: ${lexicon.meta.unique_codes}`);
console.log(`评测规模: ${suites.map((s) => `${s.name}=${s.cases.length}`).join(", ")}\n`);

const rng = makeRng(20261206);
const latencies = [];
const l2Misses = [];

for (const lv of levels) {
  let tot = 0, top1 = 0, top3 = 0, top5 = 0;
  const suiteSummary = [];

  for (const suite of suites) {
    let st = 0, s1 = 0, s3 = 0;
    for (const [code, target] of suite.cases) {
      for (let k = 0; k < lv.trials; k++) {
        const traj = simulateThumbSwipe(code, centers, lv, rng);
        const t0 = performance.now();
        const cands = decoder.decode(traj, 6);
        latencies.push(performance.now() - t0);

        const rank = cands.findIndex((c) => c.word === target);
        st++; tot++;
        if (rank === 0) { s1++; top1++; }
        if (rank >= 0 && rank < 3) { s3++; top3++; }
        if (rank >= 0 && rank < 5) { top5++; }

        if (lv.name === "L2_日常快滑" && (rank < 0 || rank >= 1) && l2Misses.length < 18) {
          l2Misses.push({
            suite: suite.name,
            code,
            target,
            rank,
            top3: cands.slice(0, 3).map((c) => `${c.word}(${c.code}:${c.score.toFixed(2)})`),
          });
        }
      }
    }
    suiteSummary.push(
      `${suite.name}: Top1=${((s1 / st) * 100).toFixed(1)}% / Top3=${((s3 / st) * 100).toFixed(1)}%`,
    );
  }

  console.log(
    `[${lv.name}] 总计 Top1=${((top1 / tot) * 100).toFixed(1)}% | Top3=${((top3 / tot) * 100).toFixed(1)}% | Top5=${((top5 / tot) * 100).toFixed(1)}%`,
  );
  console.log("   " + suiteSummary.join("  |  "));

  if (lv.name === "L1_规整手势") {
    assert.ok(top1 / tot >= 0.85, `L1 Top-1 过低: ${(top1 / tot * 100).toFixed(1)}%`);
    assert.ok(top3 / tot >= 0.95, `L1 Top-3 过低: ${(top3 / tot * 100).toFixed(1)}%`);
  }
}

latencies.sort((a, b) => a - b);
const p50 = latencies[Math.floor(latencies.length * 0.5)];
const p95 = latencies[Math.floor(latencies.length * 0.95)];
console.log(`\n单次解码延迟 (${latencies.length} 次): P50=${p50.toFixed(2)} ms | P95=${p95.toFixed(2)} ms`);

if (l2Misses.length) {
  console.log("\n[L2_日常快滑 典型错例诊断]:");
  for (const m of l2Misses.slice(0, 12)) {
    console.log(`  (${m.suite}) ${m.target}[${m.code}] rank=${m.rank} -> ${m.top3.join(", ")}`);
  }
}
