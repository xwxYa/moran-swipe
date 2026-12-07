import {
  Shark2Decoder,
  QWERTY_ROWS,
  ZRM_HINTS,
  FLAG_FIXED,
  FLAG_FLY,
  buildDefaultKeyCenters,
} from "./shark2.js";

const FLY_KEY_SET = new Set(["q", "x", "w", "z", "o", "k"]);
const EVAL_STORAGE_KEY = "moran_swipe_eval_progress_v1";
const HAND_STORAGE_KEY = "moran_swipe_hand_mode_v1";
const ENGINE_STORAGE_KEY = "moran_swipe_engine_v2";
const HAND_MODES = [
  { id: "right", label: "右手" },
  { id: "full", label: "全宽" },
  { id: "left", label: "左手" },
];

/** M1 60 词真机验收词表（覆盖高频两字双拼、2~3键简码、魔然飞键、多字高频词） */
const EVAL_WORDLIST = [
  // 2~3 键高频简码（15）
  { cat: "2~3键简码", word: "就是", code: "je", hint: "je（二简）" },
  { cat: "2~3键简码", word: "但是", code: "du", hint: "du（二简）" },
  { cat: "2~3键简码", word: "一个", code: "yg", hint: "yg（二简）" },
  { cat: "2~3键简码", word: "一些", code: "yxx", hint: "yxx（三简）" },
  { cat: "2~3键简码", word: "这个", code: "vg", hint: "vg / veg" },
  { cat: "2~3键简码", word: "什么", code: "sm", hint: "sm（二简）" },
  { cat: "2~3键简码", word: "如果", code: "rg", hint: "rg（二简）" },
  { cat: "2~3键简码", word: "现在", code: "xz", hint: "xz（二简）" },
  { cat: "2~3键简码", word: "知道", code: "vd", hint: "vd（二简）" },
  { cat: "2~3键简码", word: "因为", code: "yw", hint: "yw（二简）" },
  { cat: "2~3键简码", word: "编程", code: "bmi", hint: "bmi（三简）" },
  { cat: "2~3键简码", word: "不过", code: "bug", hint: "bug（三简）" },
  { cat: "2~3键简码", word: "安排", code: "ap", hint: "ap（二简）" },
  { cat: "2~3键简码", word: "安全", code: "aq", hint: "aq（二简）" },
  { cat: "2~3键简码", word: "安静", code: "aj", hint: "aj（二简）" },

  // 4 键主力两字自然码双拼（24）
  { cat: "4键两字双拼", word: "就是", code: "jqui", hint: "jq ui" },
  { cat: "4键两字双拼", word: "但是", code: "djui", hint: "dj ui" },
  { cat: "4键两字双拼", word: "一个", code: "yige", hint: "yi ge" },
  { cat: "4键两字双拼", word: "这个", code: "vege", hint: "ve ge" },
  { cat: "4键两字双拼", word: "可以", code: "keyi", hint: "ke yi" },
  { cat: "4键两字双拼", word: "我们", code: "womf", hint: "wo mf" },
  { cat: "4键两字双拼", word: "没有", code: "mzyb", hint: "mz yb" },
  { cat: "4键两字双拼", word: "他们", code: "tamf", hint: "ta mf" },
  { cat: "4键两字双拼", word: "现在", code: "xmzl", hint: "xm zl" },
  { cat: "4键两字双拼", word: "已经", code: "yijy", hint: "yi jy" },
  { cat: "4键两字双拼", word: "问题", code: "wfti", hint: "wf ti" },
  { cat: "4键两字双拼", word: "非常", code: "fzih", hint: "fz ih" },
  { cat: "4键两字双拼", word: "应该", code: "yygl", hint: "yy gl" },
  { cat: "4键两字双拼", word: "什么", code: "ufme", hint: "uf me" },
  { cat: "4键两字双拼", word: "喜欢", code: "xihr", hint: "xi hr" },
  { cat: "4键两字双拼", word: "觉得", code: "jtde", hint: "jt de" },
  { cat: "4键两字双拼", word: "手机", code: "ubji", hint: "ub ji" },
  { cat: "4键两字双拼", word: "知道", code: "vidk", hint: "vi dk" },
  { cat: "4键两字双拼", word: "今天", code: "jntm", hint: "jn tm" },
  { cat: "4键两字双拼", word: "电脑", code: "dmnk", hint: "dm nk" },
  { cat: "4键两字双拼", word: "程序", code: "igxu", hint: "ig xu" },
  { cat: "4键两字双拼", word: "时间", code: "uijm", hint: "ui jm" },
  { cat: "4键两字双拼", word: "感觉", code: "gjjt", hint: "gj jt" },
  { cat: "4键两字双拼", word: "朋友", code: "pgyb", hint: "pg yb" },

  // 飞键专项（15：wz->wk, qx->qo, xq->xo）
  { cat: "魔然飞键", word: "因为", code: "ynwk", hint: "yn wk（wz→wk）" },
  { cat: "魔然飞键", word: "而且", code: "erqo", hint: "er qo（qx→qo）" },
  { cat: "魔然飞键", word: "作为", code: "zowk", hint: "zo wk（wz→wk）" },
  { cat: "魔然飞键", word: "并且", code: "byqo", hint: "by qo（qx→qo）" },
  { cat: "魔然飞键", word: "为了", code: "wkle", hint: "wk le（wz→wk）" },
  { cat: "魔然飞键", word: "成为", code: "igwk", hint: "ig wk（wz→wk）" },
  { cat: "魔然飞键", word: "认为", code: "rfwk", hint: "rf wk（wz→wk）" },
  { cat: "魔然飞键", word: "未来", code: "wkll", hint: "wk ll（wz→wk）" },
  { cat: "魔然飞键", word: "位置", code: "wkvi", hint: "wk vi（wz→wk）" },
  { cat: "魔然飞键", word: "行为", code: "xywk", hint: "xy wk（wz→wk）" },
  { cat: "魔然飞键", word: "优秀", code: "ybxo", hint: "yb xo（xq→xo）" },
  { cat: "魔然飞键", word: "一切", code: "yiqo", hint: "yi qo（qx→qo）" },
  { cat: "魔然飞键", word: "休息", code: "xoxi", hint: "xo xi（xq→xo）" },
  { cat: "魔然飞键", word: "切实", code: "qoui", hint: "qo ui（qx→qo）" },
  { cat: "魔然飞键", word: "为什么", code: "wkufme", hint: "wk uf me（飞键）" },

  // 多字高频词（6）
  { cat: "多字双拼", word: "不知道", code: "buvidk", hint: "bu vi dk" },
  { cat: "多字双拼", word: "输入法", code: "uurufa", hint: "uu ru fa" },
  { cat: "多字双拼", word: "计算机", code: "jisrji", hint: "ji sr ji" },
  { cat: "多字双拼", word: "有没有", code: "ybmzyb", hint: "yb mz yb" },
  { cat: "多字双拼", word: "怎么了", code: "zfmele", hint: "zf me le" },
  { cat: "多字双拼", word: "是因为", code: "uiynwk", hint: "ui yn wk（飞键）" },
];

const $ = (id) => document.getElementById(id);

const state = {
  decoder: null,
  mode: "free", // 'free' | 'eval'
  recording: false,
  recordingsCount: 0,
  showHints: true,
  autoCommitSwipe: true,
  handMode: "right", // 'right' | 'full' | 'left'

  // 解码引擎列表（本地 SHARK2 + 后端热扫描到的 ONNX 端侧神经模型）
  engine: "shark2",
  availableEngines: [{ id: "shark2", label: "SHARK2", short: "SHARK2", neural: false }],
  swipeSeq: 0,

  // 自由打字状态
  committedText: "",
  lastCommittedLen: 0, // 支持滑完自动上屏后点其他候选或点辅助码一键替换
  tapBuffer: "",
  auxBuffer: "", // Smart Aux-First：滑完词后单点字母进入辅助码精调态
  swipeBaseCandidates: [],
  candidates: [],
  lastSwipePayload: null,
  freeStats: {
    startMs: 0,
    swipes: 0,
    directTop1: 0,
    corrected: 0,
    rejected: 0,
    taps: 0,
  },

  // 60 词验收状态
  evalIdx: 0,
  evalRecords: [], // { cat, word, code, rank, top1, top3, ms }

  // 键盘真实布局（像素 + 归一化）
  layout: {
    wrapRect: null,
    keyWidth: 36,
    keyHeight: 52,
    aspect: 1.44,
    centersPx: {},
    centersNorm: buildDefaultKeyCenters(1.35),
    originX: 0,
    originY: 0,
  },

  // 当前触控手势状态
  pointer: {
    active: false,
    id: null,
    startKey: "",
    isFnKey: false,
    startTime: 0,
    maxDispPx: 0,
    pathLenPx: 0,
    points: [], // { px, py, x, y, t }
  },
  fadingTrails: [],
};

// ---------------- 1. 键盘 DOM 渲染与真实物理坐标测量 ----------------

function renderKeyboard() {
  const kb = $("keyboard");
  kb.innerHTML = "";

  // 三行 26 字母
  QWERTY_ROWS.forEach((row, rIdx) => {
    const rowEl = document.createElement("div");
    rowEl.className = `kb-row row-${rIdx}`;
    if (rIdx === 2) {
      // 第 3 行左侧占位小功能键（符号/切换）
      const leftPad = document.createElement("div");
      leftPad.className = "key fn-key";
      leftPad.dataset.fn = "comma";
      leftPad.textContent = "，";
      rowEl.appendChild(leftPad);
    }

    for (const ch of row) {
      const k = document.createElement("div");
      k.className = "key letter-key" + (FLY_KEY_SET.has(ch) ? " fly-key" : "");
      k.dataset.key = ch;
      k.innerHTML = `<span class="key-main">${ch.toUpperCase()}</span><span class="key-hint">${ZRM_HINTS[ch] || ""}</span>`;
      rowEl.appendChild(k);
    }

    if (rIdx === 2) {
      const bk = document.createElement("div");
      bk.className = "key fn-key";
      bk.dataset.fn = "backspace";
      bk.textContent = "⌫";
      rowEl.appendChild(bk);
    }
    kb.appendChild(rowEl);
  });

  // 第 4 行功能栏：句号 + 空格 + 问号 + 回车
  const fnRow = document.createElement("div");
  fnRow.className = "kb-row row-fn";
  fnRow.innerHTML = `
    <div class="key punct-key" data-fn="period">。</div>
    <div class="key punct-key" data-fn="question">？</div>
    <div class="key space-key" data-fn="space">空格 / 上屏首位</div>
    <div class="key fn-key" data-fn="enter">换行</div>
  `;
  kb.appendChild(fnRow);
}

function syncKeyboardLayout() {
  const wrap = $("keyboardWrap");
  const canvas = $("trailCanvas");
  const wrapRect = wrap.getBoundingClientRect();
  if (wrapRect.width === 0 || wrapRect.height === 0) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(wrapRect.width * dpr);
  canvas.height = Math.round(wrapRect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const keyEls = wrap.querySelectorAll(".letter-key");
  let sumW = 0;
  let sumH = 0;
  let minLeft = Infinity;
  let minTop = Infinity;
  const centersPx = {};

  keyEls.forEach((el) => {
    const ch = el.dataset.key;
    const r = el.getBoundingClientRect();
    const cx = r.left - wrapRect.left + r.width / 2;
    const cy = r.top - wrapRect.top + r.height / 2;
    centersPx[ch] = { x: cx, y: cy, w: r.width, h: r.height };
    sumW += r.width;
    sumH += r.height;
    if (r.left - wrapRect.left < minLeft) minLeft = r.left - wrapRect.left;
    if (r.top - wrapRect.top < minTop) minTop = r.top - wrapRect.top;
  });

  const count = keyEls.length || 26;
  const keyWidth = sumW / count;
  const keyHeight = sumH / count;
  const centersNorm = {};
  for (const ch of Object.keys(centersPx)) {
    const c = centersPx[ch];
    centersNorm[ch] = {
      x: (c.x - minLeft) / keyWidth,
      y: (c.y - minTop) / keyWidth,
    };
  }

  state.layout = {
    wrapRect,
    keyWidth,
    keyHeight,
    aspect: keyHeight / Math.max(keyWidth, 1),
    originX: minLeft,
    originY: minTop,
    centersPx,
    centersNorm,
  };

  if (state.decoder) {
    state.decoder.setLayout(centersNorm);
  }
}

function pxToNorm(px, py) {
  const { originX, originY, keyWidth } = state.layout;
  return {
    x: (px - originX) / keyWidth,
    y: (py - originY) / keyWidth,
  };
}

// ---------------- 2. 荧光轨迹 Canvas 动画 ----------------

function drawTrails() {
  const canvas = $("trailCanvas");
  const ctx = canvas.getContext("2d");
  const { wrapRect } = state.layout;
  if (!wrapRect) return;

  ctx.clearRect(0, 0, wrapRect.width, wrapRect.height);
  const now = performance.now();

  // 绘制渐隐历史轨迹
  state.fadingTrails = state.fadingTrails.filter((tr) => now - tr.endTime < 280);
  for (const tr of state.fadingTrails) {
    const alpha = Math.max(0, 1 - (now - tr.endTime) / 280);
    renderPolyline(ctx, tr.points, alpha * 0.75);
  }

  // 绘制当前正在滑行的实时轨迹
  if (state.pointer.active && state.pointer.points.length >= 2) {
    renderPolyline(ctx, state.pointer.points, 0.95);
  }

  if (state.pointer.active || state.fadingTrails.length > 0) {
    requestAnimationFrame(drawTrails);
  }
}

function renderPolyline(ctx, pts, alpha) {
  if (pts.length < 2) return;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // 柔和发光外层
  ctx.beginPath();
  ctx.moveTo(pts[0].px, pts[0].py);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i].px, pts[i].py);
  }
  ctx.strokeStyle = `rgba(77, 208, 255, ${(alpha * 0.28).toFixed(3)})`;
  ctx.lineWidth = 12;
  ctx.stroke();

  // 核心丝滑渐变尾迹
  const n = pts.length;
  for (let i = 1; i < n; i++) {
    const ratio = i / n;
    ctx.beginPath();
    ctx.moveTo(pts[i - 1].px, pts[i - 1].py);
    ctx.lineTo(pts[i].px, pts[i].py);
    ctx.strokeStyle = `rgba(120, 230, 255, ${(alpha * (0.25 + 0.75 * ratio)).toFixed(3)})`;
    ctx.lineWidth = 2.5 + 4.5 * ratio;
    ctx.stroke();
  }
  ctx.restore();
}

// ---------------- 3. 候选与输出文本状态管理 ----------------

function renderOutput() {
  const el = $("outputText");
  if (!state.committedText) {
    el.innerHTML = `<span class="placeholder">单点一简（w我 u是 n你），连滑出词（je就是 yxx一些 ynwk因为）…</span>`;
    return;
  }
  if (state.lastCommittedLen > 0 && state.lastCommittedLen <= state.committedText.length) {
    const head = state.committedText.slice(0, -state.lastCommittedLen);
    const tail = state.committedText.slice(-state.lastCommittedLen);
    el.innerHTML = `${escapeHtml(head)}<span class="last-word">${escapeHtml(tail)}</span>`;
  } else {
    el.textContent = state.committedText;
  }
  el.scrollTop = el.scrollHeight;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

function renderCandidates() {
  const pill = $("composingPill");
  const list = $("candList");
  if (state.tapBuffer) {
    pill.textContent = state.tapBuffer;
    pill.classList.remove("hidden", "aux-mode");
  } else if (state.auxBuffer) {
    pill.textContent = `辅+${state.auxBuffer}`;
    pill.classList.remove("hidden");
    pill.classList.add("aux-mode");
  } else {
    pill.classList.add("hidden");
    pill.classList.remove("aux-mode");
  }

  list.innerHTML = "";
  if (!state.candidates || state.candidates.length === 0) {
    list.innerHTML = `<span class="cand-empty">候选词区</span>`;
    return;
  }

  state.candidates.forEach((cand, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cand-btn" + (idx === 0 ? " primary" : "");
    const isFly = Boolean(cand.flags & FLAG_FLY);
    const isFix = cand.source === "tap-fixed" || cand.source === "single";
    const subLabel = cand.auxHint
      ? `${cand.auxHint}`
      : cand.code
        ? `${cand.code}${isFly ? "✈" : isFix ? "⚡" : ""}`
        : "";
    const codeTag = subLabel ? `<span class="cand-code${isFly ? " fly" : ""}">${subLabel}</span>` : "";
    btn.innerHTML = `<span>${escapeHtml(cand.word)}</span>${codeTag}`;
    btn.addEventListener("click", () => onSelectCandidate(cand, idx));
    list.appendChild(btn);
  });
}

function updateFreeStatsDisplay(extraMetric = "") {
  const s = state.freeStats;
  const charCount = Array.from(state.committedText.replace(/\s+/g, "")).length;
  let speedStr = "";
  if (s.startMs > 0 && charCount >= 4) {
    const mins = Math.max((performance.now() - s.startMs) / 60000, 1 / 60);
    speedStr = ` · ${Math.round(charCount / mins)}字/分`;
  }
  const finishedSwipes = s.directTop1 + s.corrected + s.rejected;
  const hitStr = finishedSwipes > 0 ? ` · 直出${Math.round((s.directTop1 / finishedSwipes) * 100)}%` : "";
  const left = charCount > 0 ? `${charCount}字${speedStr}${hitStr}` : $("dictStatus").dataset.base || $("dictStatus").textContent;
  $("dictStatus").textContent = left;
  if (extraMetric) {
    $("debugMetric").textContent = extraMetric;
  }
}

function flushTapBufferIfNeeded() {
  if (!state.tapBuffer) return;
  if (!state.freeStats.startMs) state.freeStats.startMs = performance.now();
  if (state.candidates.length > 0) {
    const top = state.candidates[0];
    state.committedText += top.word;
    state.lastCommittedLen = 0;
  } else {
    state.committedText += state.tapBuffer;
    state.lastCommittedLen = 0;
  }
  state.freeStats.taps += 1;
  state.tapBuffer = "";
  renderOutput();
  updateFreeStatsDisplay();
}

function onSelectCandidate(cand, idx) {
  if (state.mode === "eval") {
    // 验收模式下点选候选可手动确认并记录修正后的标签
    if (state.lastSwipePayload) {
      saveRecording({
        ...state.lastSwipePayload,
        selected_word: cand.word,
        selected_code: cand.code,
        selected_rank: idx,
        user_corrected: true,
      });
      state.lastSwipePayload = null;
    }
    return;
  }

  if (state.tapBuffer) {
    if (!state.freeStats.startMs) state.freeStats.startMs = performance.now();
    state.committedText += cand.word;
    state.freeStats.taps += 1;
    state.tapBuffer = "";
    state.auxBuffer = "";
    state.swipeBaseCandidates = [];
    state.lastCommittedLen = 0;
    state.candidates = [];
  } else if (state.autoCommitSwipe && state.lastCommittedLen > 0) {
    // 替换刚刚自动上屏的滑行词（含辅码精调后的选词）
    state.committedText = state.committedText.slice(0, -state.lastCommittedLen) + cand.word;
    state.lastCommittedLen = cand.word.length;
    const usedAux = Boolean(state.auxBuffer);
    state.auxBuffer = "";
    state.swipeBaseCandidates = [];
    if (idx === 0 && !usedAux) state.freeStats.directTop1 += 1;
    else state.freeStats.corrected += 1;
    // 若开启录制，把用户修正后的真实词补记为有效样本
    if (state.recording && state.lastSwipePayload) {
      saveRecording({
        ...state.lastSwipePayload,
        selected_word: cand.word,
        selected_code: cand.code,
        selected_rank: idx,
        user_corrected: idx !== 0 || usedAux,
        rejected_by_backspace: false,
      });
      state.lastSwipePayload = null;
    }
  } else {
    if (!state.freeStats.startMs) state.freeStats.startMs = performance.now();
    state.committedText += cand.word;
    state.lastCommittedLen = 0;
    const usedAux = Boolean(state.auxBuffer);
    state.auxBuffer = "";
    state.swipeBaseCandidates = [];
    if (idx === 0 && !usedAux) state.freeStats.directTop1 += 1;
    else state.freeStats.corrected += 1;
    if (state.recording && state.lastSwipePayload) {
      saveRecording({
        ...state.lastSwipePayload,
        selected_word: cand.word,
        selected_code: cand.code,
        selected_rank: idx,
        user_corrected: idx !== 0 || usedAux,
        rejected_by_backspace: false,
      });
      state.lastSwipePayload = null;
    }
  }
  renderOutput();
  renderCandidates();
  updateFreeStatsDisplay();
}

function handleFunctionKey(fn) {
  if (fn === "backspace") {
    if (state.auxBuffer) {
      // 辅助码精调态按退格：优先退掉一位辅助码并还原候选池与上屏词
      state.auxBuffer = state.auxBuffer.slice(0, -1);
      const nextCands = state.auxBuffer
        ? state.decoder.filterSwipeByAux(state.swipeBaseCandidates, state.auxBuffer, 32)
        : state.swipeBaseCandidates.slice();
      state.candidates = nextCands;
      if (state.autoCommitSwipe && state.lastCommittedLen > 0 && nextCands[0]) {
        state.committedText = state.committedText.slice(0, -state.lastCommittedLen) + nextCands[0].word;
        state.lastCommittedLen = nextCands[0].word.length;
      }
    } else if (state.tapBuffer) {
      state.tapBuffer = state.tapBuffer.slice(0, -1);
      state.candidates = state.tapBuffer && state.decoder ? state.decoder.lookupTap(state.tapBuffer, 60) : [];
    } else if (state.committedText) {
      if (state.lastCommittedLen > 0) {
        // 一键退掉刚刚滑出的整词，并将该条待定轨迹显式标为退格作废（绝不污染正样本）
        state.committedText = state.committedText.slice(0, -state.lastCommittedLen);
        state.lastCommittedLen = 0;
        state.swipeBaseCandidates = [];
        state.candidates = [];
        if (state.lastSwipePayload) {
          state.freeStats.rejected += 1;
          if (state.recording) {
            saveRecording({
              ...state.lastSwipePayload,
              selected_word: null,
              selected_code: null,
              selected_rank: -1,
              rejected_by_backspace: true,
            });
          }
          state.lastSwipePayload = null;
        }
      } else {
        const arr = Array.from(state.committedText);
        arr.pop();
        state.committedText = arr.join("");
      }
    }
    renderOutput();
    renderCandidates();
    updateFreeStatsDisplay();
    return;
  }

  if (fn === "space") {
    if (state.tapBuffer) {
      flushTapBufferIfNeeded();
      state.candidates = [];
      renderCandidates();
    } else if (!state.autoCommitSwipe && state.candidates.length > 0) {
      onSelectCandidate(state.candidates[0], 0);
    } else if (state.autoCommitSwipe && state.lastCommittedLen > 0) {
      // 直出模式下刚滑完词（或刚辅码精调完）拍空格 = 确认锁定当前词，不往中文误插半角空格
      commitPendingFreeRecording();
      state.lastCommittedLen = 0;
      state.auxBuffer = "";
      state.swipeBaseCandidates = [];
      state.candidates = [];
      renderOutput();
      renderCandidates();
      updateFreeStatsDisplay();
    } else {
      commitPendingFreeRecording();
      state.committedText += " ";
      state.lastCommittedLen = 0;
      state.auxBuffer = "";
      state.swipeBaseCandidates = [];
      renderOutput();
      updateFreeStatsDisplay();
    }
    return;
  }

  const punctMap = { comma: "，", period: "。", question: "？", enter: "\n" };
  if (punctMap[fn]) {
    commitPendingFreeRecording();
    flushTapBufferIfNeeded();
    state.committedText += punctMap[fn];
    state.lastCommittedLen = 0;
    state.auxBuffer = "";
    state.swipeBaseCandidates = [];
    state.candidates = [];
    renderOutput();
    renderCandidates();
    updateFreeStatsDisplay();
  }
}

// ---------------- 4. 触控手势处理：单点 vs 滑行 ----------------

function getKeyElementAt(clientX, clientY) {
  const el = document.elementFromPoint(clientX, clientY);
  return el ? el.closest(".key") : null;
}

function setKeyActive(el, active) {
  document.querySelectorAll(".key.active").forEach((k) => k.classList.remove("active"));
  if (el && active) el.classList.add("active");
}

function bindKeyboardEvents() {
  const wrap = $("keyboardWrap");

  wrap.addEventListener("pointerdown", (e) => {
    if (state.pointer.active) return;
    e.preventDefault();
    try { wrap.setPointerCapture(e.pointerId); } catch {}

    if (!state.layout.wrapRect) syncKeyboardLayout();
    const rect = wrap.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const norm = pxToNorm(px, py);

    const keyEl = getKeyElementAt(e.clientX, e.clientY);
    const fn = keyEl?.dataset.fn || "";
    const ch = keyEl?.dataset.key || "";

    setKeyActive(keyEl, true);

    if (fn) {
      state.pointer = {
        active: true,
        id: e.pointerId,
        startKey: fn,
        isFnKey: true,
        startTime: performance.now(),
        maxDispPx: 0,
        pathLenPx: 0,
        points: [],
      };
      return;
    }

    const startTime = performance.now();
    state.pointer = {
      active: true,
      id: e.pointerId,
      startKey: ch || (state.decoder ? state.decoder.nearestKey(norm.x, norm.y) : ""),
      isFnKey: false,
      startTime,
      maxDispPx: 0,
      pathLenPx: 0,
      points: [{ px, py, x: norm.x, y: norm.y, t: 0 }],
    };
    requestAnimationFrame(drawTrails);
  });

  wrap.addEventListener("pointermove", (e) => {
    if (!state.pointer.active || e.pointerId !== state.pointer.id) return;
    e.preventDefault();
    if (state.pointer.isFnKey) return;

    const rect = wrap.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const pts = state.pointer.points;
    const prev = pts[pts.length - 1];
    const step = Math.hypot(px - prev.px, py - prev.py);
    if (step < 1.5) return;

    const norm = pxToNorm(px, py);
    const first = pts[0];
    const disp = Math.hypot(px - first.px, py - first.py);
    if (disp > state.pointer.maxDispPx) state.pointer.maxDispPx = disp;
    state.pointer.pathLenPx += step;
    pts.push({ px, py, x: norm.x, y: norm.y, t: Math.round(performance.now() - state.pointer.startTime) });

    // 高亮手指正下方按键
    const under = getKeyElementAt(e.clientX, e.clientY);
    if (under && under.dataset.key) {
      setKeyActive(under, true);
    }
  });

  const finishPointer = (e) => {
    if (!state.pointer.active || e.pointerId !== state.pointer.id) return;
    e.preventDefault();
    setKeyActive(null, false);

    const p = state.pointer;
    state.pointer.active = false;

    if (p.isFnKey) {
      handleFunctionKey(p.startKey);
      return;
    }

    if (p.points.length >= 2) {
      state.fadingTrails.push({ points: p.points.slice(), endTime: performance.now() });
      requestAnimationFrame(drawTrails);
    }

    const tapThresholdPx = state.layout.keyWidth * 0.44;
    const isTap = p.maxDispPx < tapThresholdPx && p.pathLenPx < state.layout.keyWidth * 0.65;

    if (isTap) {
      handleLetterTap(p.startKey);
    } else {
      handleSwipeGesture(p.points);
    }
  };

  wrap.addEventListener("pointerup", finishPointer);
  wrap.addEventListener("pointercancel", finishPointer);
}

function handleLetterTap(ch) {
  if (!ch || !state.decoder) return;
  if (state.mode === "eval") {
    $("evalFeedback").textContent = `检测到单点 [${ch}]（验收模式请直接连滑目标词）`;
    return;
  }

  // Smart Aux-First（先滑输词，再辅助码精调）：
  // 若刚滑完词正处于待锁定态且未进入普通点按，优先用该字母按自然码辅助码筛当前候选池（如 py+u->屏、uizl+b->实在）；
  // 若候选池无匹配，则无缝锁定当前词并把该字母转为新一简字！
  const inSwipePending =
    !state.tapBuffer &&
    state.swipeBaseCandidates.length > 0 &&
    (state.lastCommittedLen > 0 || !state.autoCommitSwipe);

  if (inSwipePending && state.auxBuffer.length < 2) {
    const nextAux = state.auxBuffer + ch;
    const filtered = state.decoder.filterSwipeByAux(state.swipeBaseCandidates, nextAux, 32);
    if (filtered.length > 0) {
      state.auxBuffer = nextAux;
      state.candidates = filtered;
      if (state.autoCommitSwipe && state.lastCommittedLen > 0) {
        state.committedText = state.committedText.slice(0, -state.lastCommittedLen) + filtered[0].word;
        state.lastCommittedLen = filtered[0].word.length;
        if (state.lastSwipePayload) {
          state.lastSwipePayload.selected_word = filtered[0].word;
          state.lastSwipePayload.selected_code = filtered[0].code;
          state.lastSwipePayload.aux_refined = nextAux;
        }
      }
      $("debugMetric").textContent = `辅码 +${nextAux} -> ${filtered[0].word} (${filtered.length}项)`;
      renderOutput();
      renderCandidates();
      return;
    }
  }

  // 未命中辅助码或常规新词起点：立即锁定上一次滑行词并转为普通单点一简/双拼
  commitPendingFreeRecording();
  state.lastCommittedLen = 0;
  state.auxBuffer = "";
  state.swipeBaseCandidates = [];
  state.tapBuffer += ch;
  const cands = state.decoder.lookupTap(state.tapBuffer, 60);
  state.candidates = cands;
  $("debugMetric").textContent = `单点 ${state.tapBuffer} -> ${cands[0]?.word || "无"}`;
  renderOutput();
  renderCandidates();
}

async function decodeWithCurrentEngine(compactPoints, layoutInfo, rawPoints) {
  if (state.engine !== "shark2") {
    try {
      const t0 = performance.now();
      const res = await fetch("/api/decode_neural", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine: state.engine,
          points: compactPoints,
          layout: layoutInfo,
          top_k: 8,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.ok && Array.isArray(data.candidates)) {
          const rttMs = performance.now() - t0;
          return {
            cands: data.candidates,
            elapsedMs: data.total_ms ?? rttMs,
            detail: `NN ${data.infer_ms}ms + Trie ${data.decode_ms}ms (RTT ${rttMs.toFixed(0)}ms)`,
            usedEngine: state.engine,
          };
        }
      }
    } catch (err) {
      console.warn("神经解码接口回退至本地 SHARK2:", err);
    }
  }

  const t0 = performance.now();
  const cands = state.decoder.decode(rawPoints, 8);
  const elapsedMs = performance.now() - t0;
  const top = cands[0];
  const detail = top
    ? `${elapsedMs.toFixed(1)}ms | L:${(top.dLoc || 0).toFixed(2)} S:${(top.dShape || 0).toFixed(2)}`
    : `${elapsedMs.toFixed(1)}ms`;
  return { cands, elapsedMs, detail, usedEngine: "shark2" };
}

async function handleSwipeGesture(points) {
  if (!state.decoder || points.length < 2) return;

  // 若自由模式下之前单点了一简字（如 w 我），直接开滑自动把“我”上屏，无缝衔接！
  if (state.mode === "free") {
    commitPendingFreeRecording();
    flushTapBufferIfNeeded();
    state.auxBuffer = "";
    state.swipeBaseCandidates = [];
  }

  const seq = ++state.swipeSeq;
  const compactPoints = points.map((pt) => ({
    x: Number(pt.x.toFixed(4)),
    y: Number(pt.y.toFixed(4)),
    t: pt.t,
  }));
  const layoutInfo = {
    hand_mode: state.handMode,
    key_width: Number(state.layout.keyWidth.toFixed(2)),
    key_height: Number(state.layout.keyHeight.toFixed(2)),
    aspect: Number(state.layout.aspect.toFixed(3)),
    viewport_w: window.innerWidth,
    viewport_h: window.innerHeight,
    dpr: window.devicePixelRatio || 1,
  };

  const { cands, elapsedMs, detail, usedEngine } = await decodeWithCurrentEngine(compactPoints, layoutInfo, points);
  if (seq !== state.swipeSeq) return; // 丢弃乱序过期请求

  state.candidates = cands;
  state.swipeBaseCandidates = cands.slice();

  const baseRecord = {
    mode: state.mode,
    engine: usedEngine,
    is_tap: false,
    decode_ms: Number(elapsedMs.toFixed(2)),
    points: compactPoints,
    top_candidates: cands.slice(0, 5).map((c) => ({
      word: c.word,
      code: c.code,
      score: Number((c.score || 0).toFixed(3)),
    })),
    layout: layoutInfo,
    ua: navigator.userAgent,
  };

  if (state.mode === "eval") {
    handleEvalResult(cands, elapsedMs, baseRecord);
    renderCandidates();
    return;
  }

  const top = cands[0];
  if (top) {
    if (!state.freeStats.startMs) state.freeStats.startMs = performance.now();
    state.freeStats.swipes += 1;
    const isFly = Boolean(top.flags & FLAG_FLY);
    const isFix = Boolean(top.flags & FLAG_FIXED);
    const tag = isFly ? "飞键" : isFix ? "简码" : "双拼";
    const metricTxt = `${top.code}(${tag}) · ${detail}`;

    if (state.autoCommitSwipe) {
      state.committedText += top.word;
      state.lastCommittedLen = top.word.length;
      state.lastSwipePayload = {
        ...baseRecord,
        selected_word: top.word,
        selected_code: top.code,
        selected_rank: 0,
      };
    } else {
      state.lastCommittedLen = 0;
      state.lastSwipePayload = baseRecord;
    }
    updateFreeStatsDisplay(metricTxt);
  } else {
    $("debugMetric").textContent = `${elapsedMs.toFixed(1)}ms | 无匹配`;
    state.lastSwipePayload = null;
  }

  renderOutput();
  renderCandidates();
}

function commitPendingFreeRecording() {
  if (state.mode === "free" && state.lastSwipePayload && state.lastSwipePayload.selected_word) {
    state.freeStats.directTop1 += 1;
    if (state.recording) {
      saveRecording({
        ...state.lastSwipePayload,
        user_corrected: false,
        rejected_by_backspace: false,
      });
    }
    state.lastSwipePayload = null;
    updateFreeStatsDisplay();
  }
}

// ---------------- 5. M1 60 词真机验收模式 ----------------

function saveEvalProgress() {
  try {
    localStorage.setItem(
      EVAL_STORAGE_KEY,
      JSON.stringify({ evalIdx: state.evalIdx, evalRecords: state.evalRecords }),
    );
  } catch {}
}

function loadEvalProgress() {
  try {
    const raw = localStorage.getItem(EVAL_STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (typeof saved.evalIdx === "number" && Array.isArray(saved.evalRecords)) {
      state.evalIdx = Math.max(0, Math.min(saved.evalIdx, EVAL_WORDLIST.length));
      state.evalRecords = saved.evalRecords;
    }
  } catch {}
}

function renderEvalState() {
  const total = EVAL_WORDLIST.length;
  const done = state.evalRecords.length;
  $("evalProgress").textContent = `${Math.min(state.evalIdx, total)}/${total}`;

  if (done > 0) {
    const top1 = state.evalRecords.filter((r) => r.top1).length;
    const top3 = state.evalRecords.filter((r) => r.top3).length;
    const avgMs = state.evalRecords.reduce((s, r) => s + r.ms, 0) / done;
    $("evalTop1").textContent = `${((top1 / done) * 100).toFixed(1)}%`;
    $("evalTop3").textContent = `${((top3 / done) * 100).toFixed(1)}%`;
    $("evalLatency").textContent = `${avgMs.toFixed(1)}ms`;
  } else {
    $("evalTop1").textContent = "--%";
    $("evalTop3").textContent = "--%";
    $("evalLatency").textContent = "--ms";
  }

  if (state.evalIdx >= total) {
    $("evalTag").textContent = "验收完成";
    $("evalWord").textContent = "全部 60 词已完成";
    $("evalHint").textContent = "点击重置可重测";
    return;
  }

  const item = EVAL_WORDLIST[state.evalIdx];
  $("evalTag").textContent = `${item.cat} · 第 ${state.evalIdx + 1} 词`;
  $("evalWord").textContent = item.word;
  $("evalHint").textContent = item.hint;
}

function handleEvalResult(cands, elapsedMs, baseRecord) {
  if (state.evalIdx >= EVAL_WORDLIST.length) return;
  const item = EVAL_WORDLIST[state.evalIdx];
  const rank = cands.findIndex((c) => c.word === item.word);
  const top1 = rank === 0;
  const top3 = rank >= 0 && rank < 3;

  state.evalRecords.push({
    cat: item.cat,
    word: item.word,
    code: item.code,
    rank,
    top1,
    top3,
    ms: elapsedMs,
  });

  const fb = $("evalFeedback");
  fb.className = "eval-feedback " + (top1 ? "hit1" : top3 ? "hit3" : "miss");
  const topWords = cands.slice(0, 3).map((c) => `${c.word}(${c.code})`).join(" / ");
  if (top1) {
    fb.textContent = `✓ Top-1 命中「${item.word}」(${elapsedMs.toFixed(1)}ms) · ${topWords}`;
  } else if (top3) {
    fb.textContent = `△ Top-${rank + 1} 命中「${item.word}」(${elapsedMs.toFixed(1)}ms) · ${topWords}`;
  } else {
    fb.textContent = `✗ 未进前三「${item.word}」(${elapsedMs.toFixed(1)}ms) · 识别为 ${topWords || "空"}`;
  }

  // 验收模式只要录制开关开启，自动落盘黄金标注轨迹
  if (state.recording) {
    saveRecording({
      ...baseRecord,
      target_word: item.word,
      target_code: item.code,
      target_cat: item.cat,
      hit_rank: rank,
      hit_top1: top1,
      hit_top3: top3,
    });
  }

  state.evalIdx += 1;
  saveEvalProgress();
  renderEvalState();
}

// ---------------- 6. 本地轨迹录制 API 通讯 ----------------

async function saveRecording(payload) {
  try {
    const res = await fetch("/api/recordings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = await res.json();
      state.recordingsCount = data.recordings_count ?? state.recordingsCount + 1;
      $("recCount").textContent = String(state.recordingsCount);
    }
  } catch (err) {
    console.warn("录制上传失败:", err);
  }
}

function setRecording(on) {
  state.recording = on;
  const btn = $("btnRecord");
  btn.classList.toggle("rec-on", on);
  btn.classList.toggle("rec-off", !on);
  $("recLabel").textContent = on ? "录中" : "录";
}

function shortEngineLabel(id) {
  const map = {
    shark2: "SHARK2",
    "v3-tiny-deploy": "Tiny★",
    "v3-pro-deploy": "Pro★",
    "v3-pro": "v3-Pro",
    "v3-tiny": "v3-Tiny",
    "v3-large": "v3-Lrg",
    "v3-pro-fp32": "v3-FP32",
    "v2-personal": "v2-Pers",
    v1: "v1-NN",
  };
  return map[id] || id;
}

function applyEngine(engineId, persist = true) {
  const found = state.availableEngines.find((e) => e.id === engineId) || state.availableEngines[0];
  state.engine = found.id;
  const btn = $("btnEngine");
  if (btn) {
    btn.textContent = found.short;
    btn.classList.toggle("neural", found.neural);
    btn.title = `当前引擎：${found.label}（点击切换）`;
  }
  if (persist) {
    try { localStorage.setItem(ENGINE_STORAGE_KEY, found.id); } catch {}
  }
}

async function refreshAvailableEngines(preferNeuralIfNew = false) {
  try {
    const res = await fetch("/api/models");
    if (!res.ok) return;
    const data = await res.json();
    const list = [{ id: "shark2", label: "SHARK2 几何基准", short: "SHARK2", neural: false }];
    for (const e of data.engines || []) {
      list.push({ id: e.id, label: e.label, short: shortEngineLabel(e.id), neural: true, mb: e.mb });
    }
    state.availableEngines = list;
    let saved = "";
    try { saved = localStorage.getItem(ENGINE_STORAGE_KEY) || ""; } catch {}
    if (saved && list.some((e) => e.id === saved)) {
      applyEngine(saved, false);
    } else if (preferNeuralIfNew && list.length > 1) {
      applyEngine(list[1].id, false);
    } else {
      applyEngine(state.engine, false);
    }
  } catch {}
}

// ---------------- 7. 控件绑定与初始化启动 ----------------

function applyHandMode(mode, persist = true) {
  const valid = HAND_MODES.find((m) => m.id === mode) ? mode : "right";
  state.handMode = valid;
  const wrap = $("keyboardWrap");
  wrap.classList.remove("hand-right", "hand-left", "hand-full");
  wrap.classList.add(`hand-${valid}`);
  const btn = $("btnHand");
  if (btn) {
    const info = HAND_MODES.find((m) => m.id === valid);
    btn.textContent = info ? info.label : "右手";
    btn.classList.toggle("active", valid !== "full");
  }
  if (persist) {
    try { localStorage.setItem(HAND_STORAGE_KEY, valid); } catch {}
  }
  // 等布局过渡与重排结束后重新测量真实键位中心并同步给解码器
  requestAnimationFrame(() => {
    syncKeyboardLayout();
    setTimeout(syncKeyboardLayout, 150);
  });
}

function bindControls() {
  $("tabFree").addEventListener("click", () => {
    state.mode = "free";
    $("tabFree").classList.add("active");
    $("tabEval").classList.remove("active");
    $("panelFree").classList.remove("hidden");
    $("panelEval").classList.add("hidden");
    syncKeyboardLayout();
  });

  $("tabEval").addEventListener("click", () => {
    commitPendingFreeRecording();
    state.mode = "eval";
    $("tabEval").classList.add("active");
    $("tabFree").classList.remove("active");
    $("panelEval").classList.remove("hidden");
    $("panelFree").classList.add("hidden");
    // 切入验收模式自动贴心打开录制开关，方便一边测一边攒私人微调样本
    if (!state.recording) setRecording(true);
    renderEvalState();
    syncKeyboardLayout();
  });

  $("btnEngine").addEventListener("click", async () => {
    // 每次切换前顺手热刷新一次后端模型清单，v3 一落盘零重启秒现身！
    await refreshAvailableEngines(false);
    const idx = state.availableEngines.findIndex((e) => e.id === state.engine);
    const next = state.availableEngines[(idx + 1) % state.availableEngines.length];
    applyEngine(next.id, true);
    $("debugMetric").textContent = `已切引擎 -> ${next.label}`;
  });

  $("btnRecord").addEventListener("click", () => setRecording(!state.recording));

  $("btnHints").addEventListener("click", () => {
    state.showHints = !state.showHints;
    $("btnHints").classList.toggle("active", state.showHints);
    $("keyboard").classList.toggle("hide-hints", !state.showHints);
  });

  $("btnAutoCommit").addEventListener("click", () => {
    state.autoCommitSwipe = !state.autoCommitSwipe;
    $("btnAutoCommit").classList.toggle("active", state.autoCommitSwipe);
  });

  $("btnHand").addEventListener("click", () => {
    const idx = HAND_MODES.findIndex((m) => m.id === state.handMode);
    const next = HAND_MODES[(idx + 1) % HAND_MODES.length].id;
    applyHandMode(next, true);
  });

  $("btnClear").addEventListener("click", () => {
    commitPendingFreeRecording();
    state.committedText = "";
    state.tapBuffer = "";
    state.auxBuffer = "";
    state.swipeBaseCandidates = [];
    state.lastCommittedLen = 0;
    state.candidates = [];
    state.freeStats = { startMs: 0, swipes: 0, directTop1: 0, corrected: 0, rejected: 0, taps: 0 };
    renderOutput();
    renderCandidates();
    updateFreeStatsDisplay("等待滑行");
  });

  $("btnEvalRetry").addEventListener("click", () => {
    if (state.evalIdx > 0 && state.evalRecords.length > 0) {
      state.evalIdx -= 1;
      state.evalRecords.pop();
      saveEvalProgress();
      $("evalFeedback").className = "eval-feedback";
      $("evalFeedback").textContent = "已撤回上一词，请重新滑行";
      renderEvalState();
    }
  });

  $("btnEvalSkip").addEventListener("click", () => {
    if (state.evalIdx < EVAL_WORDLIST.length) {
      state.evalIdx += 1;
      saveEvalProgress();
      $("evalFeedback").className = "eval-feedback";
      $("evalFeedback").textContent = "已跳过当前词";
      renderEvalState();
    }
  });

  $("btnEvalReset").addEventListener("click", () => {
    state.evalIdx = 0;
    state.evalRecords = [];
    saveEvalProgress();
    $("evalFeedback").className = "eval-feedback";
    $("evalFeedback").textContent = "已重置 60 词验收进度，可直接开划";
    renderEvalState();
  });
}

async function init() {
  loadEvalProgress();
  try {
    const savedHand = localStorage.getItem(HAND_STORAGE_KEY);
    if (savedHand) state.handMode = savedHand;
  } catch {}
  renderKeyboard();
  bindControls();
  bindKeyboardEvents();
  applyHandMode(state.handMode, false);
  syncKeyboardLayout();

  // 防止误触系统返回直接跳出验收页面
  try {
    history.pushState({ guard: true }, "", location.href);
    window.addEventListener("popstate", () => {
      if (state.mode === "eval" && state.evalIdx > 0 && state.evalIdx < EVAL_WORDLIST.length) {
        history.pushState({ guard: true }, "", location.href);
        $("evalFeedback").className = "eval-feedback";
        $("evalFeedback").textContent = "已拦截误触返回，放心继续划当前词";
      }
    });
  } catch {}

  window.addEventListener("resize", () => requestAnimationFrame(syncKeyboardLayout));
  if (window.ResizeObserver) {
    new ResizeObserver(() => syncKeyboardLayout()).observe($("keyboardWrap"));
  }

  try {
    const t0 = performance.now();
    const [statusRes, lexRes] = await Promise.all([
      fetch("/api/status").catch(() => null),
      fetch("/data/moran_swipe_lexicon.json"),
    ]);

    if (statusRes && statusRes.ok) {
      const st = await statusRes.json();
      state.recordingsCount = st.recordings_count || 0;
      $("recCount").textContent = String(state.recordingsCount);
      if (Array.isArray(st.neural_engines) && st.neural_engines.length > 0) {
        const list = [{ id: "shark2", label: "SHARK2 几何基准", short: "SHARK2", neural: false }];
        for (const e of st.neural_engines) {
          list.push({ id: e.id, label: e.label, short: shortEngineLabel(e.id), neural: true, mb: e.mb });
        }
        state.availableEngines = list;
        let saved = "";
        try { saved = localStorage.getItem(ENGINE_STORAGE_KEY) || ""; } catch {}
        if (saved && list.some((e) => e.id === saved)) {
          applyEngine(saved, false);
        } else {
          // 默认优先选用本机最新最优端侧神经模型
          applyEngine(list[1].id, false);
        }
      }
    }

    if (!lexRes.ok) throw new Error(`HTTP ${lexRes.status}`);
    const lexicon = await lexRes.json();
    state.decoder = new Shark2Decoder(lexicon, state.layout.centersNorm);
    syncKeyboardLayout();

    const loadMs = Math.round(performance.now() - t0);
    const ruleCount = (lexicon.meta?.fly_rules || []).length;
    const baseStatus = `就绪 · ${lexicon.meta?.unique_codes || 0}码 · ${ruleCount}组飞键 · ${loadMs}ms`;
    $("dictStatus").dataset.base = baseStatus;
    $("dictStatus").textContent = baseStatus;
    renderEvalState();
  } catch (err) {
    $("dictStatus").textContent = `词典加载失败：${err.message}`;
    console.error(err);
  }
}

init();
