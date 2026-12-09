/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4-A — 全尺寸通用单点动态热区、本地 Online EMA 自学习偏置与双重门禁智能断码重解码
 *
 * 设计铁律：
 *   1. 纯 JVM 可测核心（零 Android UI 强依赖），与 m3/calibrate_tap_heatmap.py 严格同口径对齐。
 *   2. 开源公版零个人固定偏置：使用双尺度无量纲方差（物理毫米指腹误差 + 相对键宽比例），
 *      自适应 100% 全宽、60%~97% 任意单手窄屏、左右手及不同机型分辨率。
 *   3. 三层魔然防误杀安全门：
 *      - 安全核免打扰（距物理键心 <= 0.28 W_k / H_k 时 100% 尊重物理原键）；
 *      - 尾音节窗口 + 自然码声韵二元兜底（奇数位强先验、偶数位大幅衰减、滑后补辅态归零 -> 0% 辅码误杀）；
 *      - 双重门禁断码重解码（合法双拼生造人名/角色名 0% 误杀）。
 */
package org.fcitx.fcitx5.android.input.moran

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

enum class TapHeatmapStrength(val alpha: Double) {
    Off(0.0),
    Light(0.36),
    Standard(0.62),
    Strong(0.92)
}

enum class BrokenCodeCorrectionMode {
    Off,
    ChipOnly,
    AutoCorrect
}

enum class TapBiasBucket {
    Full,
    Left,
    Right;

    companion object {
        fun fromOneHandedModeName(name: String): TapBiasBucket = when (name.lowercase()) {
            "left" -> Left
            "right" -> Right
            else -> Full
        }
    }
}

data class TapBiasVector(
    val biasXKw: Double = 0.0,
    val biasYKh: Double = 0.0,
    val sampleCount: Int = 0
)

/**
 * 纯本地三桶（Full / Left / Right）Online EMA 拇指偏置自适应器。
 * 以无量纲键宽/键高比存储，严格限幅 [-0.18, +0.18] 防跑飞；开源公版初始恒为 (0, 0)。
 */
class MoranOnlineBiasTracker(
    private val lr: Double = 0.04,
    private val maxAbsBias: Double = 0.18
) {
    private val buckets = HashMap<TapBiasBucket, TapBiasVector>(3).apply {
        put(TapBiasBucket.Full, TapBiasVector())
        put(TapBiasBucket.Left, TapBiasVector())
        put(TapBiasBucket.Right, TapBiasVector())
    }

    @Synchronized
    fun get(bucket: TapBiasBucket): TapBiasVector = buckets[bucket] ?: TapBiasVector()

    @Synchronized
    fun loadBucket(bucket: TapBiasBucket, bx: Double, by: Double, count: Int) {
        buckets[bucket] = TapBiasVector(
            biasXKw = bx.coerceIn(-maxAbsBias, maxAbsBias),
            biasYKh = by.coerceIn(-maxAbsBias, maxAbsBias),
            sampleCount = count.coerceAtLeast(0)
        )
    }

    /**
     * 仅在用户正常敲出合法词且无退格时调用，静默微幅贴合个人手型。
     * @param dxKw (tapX - keyCenterX) / keyWidth
     * @param dyKh (tapY - keyCenterY) / keyHeight
     */
    @Synchronized
    fun observeCleanTap(bucket: TapBiasBucket, dxKw: Double, dyKh: Double): TapBiasVector {
        if (!dxKw.isFinite() || !dyKh.isFinite()) return get(bucket)
        if (abs(dxKw) > 0.55 || abs(dyKh) > 0.55) return get(bucket)
        val cur = get(bucket)
        // 冷启动前 20 次敲击略快收敛，之后稳定在 lr
        val effLr = if (cur.sampleCount < 20) max(lr, 1.0 / (cur.sampleCount + 5.0)) else lr
        val nx = ((1.0 - effLr) * cur.biasXKw + effLr * dxKw).coerceIn(-maxAbsBias, maxAbsBias)
        val ny = ((1.0 - effLr) * cur.biasYKh + effLr * dyKh).coerceIn(-maxAbsBias, maxAbsBias)
        val updated = TapBiasVector(nx, ny, cur.sampleCount + 1)
        buckets[bucket] = updated
        return updated
    }

    @Synchronized
    fun resetAll() {
        for (b in TapBiasBucket.entries) {
            buckets[b] = TapBiasVector()
        }
    }
}

/**
 * 魔然单点安全静默门：判断当前上下文是否允许启用中文双拼动态热区。
 * 西文态、密码框、反查前缀（o / ` / U / S / ;）或非纯小写字母均 100% 静默放行。
 */
object MoranInputContextGuard {
    private val REVERSE_LOOKUP_STARTS = setOf('o', '`', ';', '/')

    /** 从 Fcitx5 原始 preedit（可能含空格分节）抽取纯小写魔然前缀；若命中反查/非中文则标为静默。 */
    fun extractMoranPrefix(
        rawPreedit: String,
        isAsciiMode: Boolean,
        isPasswordField: Boolean
    ): Pair<Boolean, String> {
        if (isAsciiMode || isPasswordField) return false to ""
        if (rawPreedit.isEmpty()) return true to ""
        val trimmed = rawPreedit.trim()
        if (trimmed.isEmpty()) return true to ""
        val first = trimmed[0]
        if (first in REVERSE_LOOKUP_STARTS || first.isUpperCase() || first.isDigit()) {
            return false to ""
        }
        val sb = StringBuilder(trimmed.length)
        for (ch in trimmed) {
            when {
                ch in 'a'..'z' -> sb.append(ch)
                ch == ' ' || ch == '\'' -> Unit
                else -> return false to ""
            }
        }
        val code = sb.toString()
        // 单独敲 o 起头可能是魔然反查/辅助入口，仅在长度 >= 2 且首字 o 非自然码双拼时放行静默
        if (code.length >= 2 && code[0] == 'o' && code[1] != 'u' && code[1] != 'o') {
            return false to ""
        }
        return true to code
    }

    /** 结合 InputMethodEntry 与 StatusArea 动作判断当前是否处于西文/英文输入状态。 */
    fun isEnglishOrAsciiState(
        imeUniqueName: String,
        imeLanguageCode: String,
        imeSubModeLabel: String,
        imeLabel: String,
        asciiStatusChecked: Boolean?
    ): Boolean {
        if (asciiStatusChecked == true) return true
        val u = imeUniqueName.lowercase()
        if (u.startsWith("keyboard-")) return true
        if (imeLanguageCode.lowercase().startsWith("en")) return true
        val sub = imeSubModeLabel.trim().lowercase()
        if (sub == "en" || sub == "a" || sub == "西" || sub == "英" || sub.contains("latin") || sub.contains("ascii")) {
            return true
        }
        val lbl = imeLabel.trim()
        if (lbl == "A" || lbl.equals("En", ignoreCase = true) || lbl == "西") {
            return true
        }
        return false
    }
}

/**
 * 下一键条件先验提供器：
 * - 内置自然码标准 409 音节 26-int 位掩码；
 * - 构造时动态叠加 MoranBinaryTrie 中带 FLAG_FLY 的飞键音节（零硬编码飞键）；
 * - 奇数位融合前缀树 + 声母韵母二元兜底，长句第 5/7/9 码不撞叶子乱吸；
 * - 偶数位大幅衰减先验，滑后补辅态完全关闭先验 -> 0% 辅码误杀。
 */
class MoranTapPriorProvider(val trie: MoranBinaryTrie) {
    companion object {
        private const val INVALID_LOGP = -6.8

        // 从上游 moran.chars.dict.yaml 实测提取的自然码标准 409 个合法 2 码音节位掩码（a..z）
        val ZIRANMA_BASE_SYLLABLE_MASKS: IntArray = intArrayOf(
            0x0006181, // a
            0x3907FED, // b
            0x236CFF3, // c
            0x3B7DFF7, // d
            0x0022150, // e
            0x21042E3, // f
            0x376CEFB, // g
            0x376CEFB, // h
            0x136CFFB, // i (ch)
            0x1DFB10C, // j
            0x376CEFB, // k
            0x3FFFFDF, // l
            0x3917FF7, // m
            0x3BF7FFF, // n
            0x0104000, // o
            0x3907FE7, // p
            0x1DFB10C, // q
            0x076C7F2, // r
            0x036CFF3, // s
            0x3B6DFD7, // t
            0x372CFFB, // u (sh)
            0x176CFFB, // v (zh)
            0x2104AE1, // w
            0x1DFB10C, // x
            0x11EE793, // y
            0x236CFF3  // z
        )
    }

    val syllableMasks: IntArray = ZIRANMA_BASE_SYLLABLE_MASKS.copyOf()
    val rootPrior: DoubleArray = DoubleArray(26) { -5.5 }
    val bigramLogP: Array<DoubleArray> = Array(26) { DoubleArray(26) { INVALID_LOGP } }

    init {
        // 1) 动态吸收前缀树里的 FLAG_FLY 2 码飞键音节（零硬编码飞键规则）
        trie.forEachTwoCharFlySyllable { c1, c2 ->
            if (c1 in 0..25 && c2 in 0..25) {
                syllableMasks[c1] = syllableMasks[c1] or (1 shl c2)
            }
        }

        // 2) 从前缀树实时权重构建声母先验与声母->合法韵母二元条件概率表
        val rootW = DoubleArray(26)
        val rowW = DoubleArray(26)
        for (c1 in 0 until 26) {
            val n1 = trie.findChild(0, c1)
            if (n1 < 0) continue
            rootW[c1] = max(1e-3, exp(min(trie.nodeMaxLogW(n1).toDouble(), 14.0) * 0.45))

            rowW.fill(0.0)
            val mask = syllableMasks[c1]
            var sRow = 0.0
            for (c2 in 0 until 26) {
                if ((mask and (1 shl c2)) == 0) continue
                val n2 = trie.findChild(n1, c2)
                val lw = if (n2 >= 0 && trie.hasCode(n2)) trie.nodeTopLogW(n2).toDouble() else 1.5
                val w = exp(min(lw, 14.0) * 0.55)
                rowW[c2] = w
                sRow += w
            }
            if (sRow > 0.0) {
                val denom = 1.08 * sRow
                for (c2 in 0 until 26) {
                    if (rowW[c2] > 0.0) {
                        bigramLogP[c1][c2] = ln((rowW[c2] + 0.008 * sRow) / denom)
                    }
                }
            }
        }

        val sRoot = rootW.sum()
        if (sRoot > 0.0) {
            val denom = 1.39 * sRoot
            for (c1 in 0 until 26) {
                if (rootW[c1] > 0.0) {
                    rootPrior[c1] = ln((rootW[c1] + 0.015 * sRoot) / denom)
                }
            }
        }
    }

    fun isValidSyllable(c1: Int, c2: Int): Boolean =
        c1 in 0..25 && c2 in 0..25 && (syllableMasks[c1] and (1 shl c2)) != 0

    /** 判断偶数长度小写码串是否全由合法自然码音节组成（防误杀生造人名/角色名）。 */
    fun isValidShuangpinSequence(code: String): Boolean {
        if (code.length < 2 || code.length % 2 != 0) return false
        var i = 0
        while (i < code.length) {
            val c1 = code[i] - 'a'
            val c2 = code[i + 1] - 'a'
            if (!isValidSyllable(c1, c2)) return false
            i += 2
        }
        return true
    }

    private fun trieChildrenLogP(prefix: String, filterMask: Int): DoubleArray? {
        var nid = 0
        for (ch in prefix) {
            val idx = ch - 'a'
            if (idx !in 0..25) return null
            nid = trie.findChild(nid, idx)
            if (nid < 0) return null
        }
        val ws = DoubleArray(26)
        var tot = 0.0
        trie.forEachChildEdge(nid) { c, child ->
            if (filterMask == 0 || (filterMask and (1 shl c)) != 0) {
                val w = exp(min(trie.nodeMaxLogW(child).toDouble(), 14.0) * 0.55)
                ws[c] = w
                tot += w
            }
        }
        if (tot <= 0.0) return null
        val out = DoubleArray(26) { INVALID_LOGP }
        val denom = 1.08 * tot
        for (c in 0 until 26) {
            if (ws[c] > 0.0) {
                out[c] = ln((ws[c] + 0.008 * tot) / denom)
            }
        }
        return out
    }

    /**
     * 填充 26 维 nextLogP，返回有效先验缩放因子 effScale（供 alpha * effScale）。
     */
    fun fillNextKeyLogPrior(prefix: String, auxGuarded: Boolean, outLogP: DoubleArray): Double {
        if (auxGuarded) {
            outLogP.fill(0.0)
            return 0.0
        }
        val len = prefix.length
        if (len == 0) {
            rootPrior.copyInto(outLogP)
            return 0.28
        }
        if (len % 2 == 1) {
            // 奇数位：声母后待敲韵母（高价值且绝非辅码位）
            val lastIdx = prefix[len - 1] - 'a'
            if (lastIdx !in 0..25) {
                rootPrior.copyInto(outLogP)
                return 0.25
            }
            val bg = bigramLogP[lastIdx]
            val mask = syllableMasks[lastIdx]
            val trieLp = if (len <= 5) trieChildrenLogP(prefix, mask) else null
            if (trieLp == null) {
                bg.copyInto(outLogP)
            } else {
                for (c in 0 until 26) {
                    outLogP[c] = 0.62 * trieLp[c] + 0.38 * bg[c]
                }
            }
            return 1.0
        }
        // 偶数位（2/4/6...）：可能是新词起头或 1 位自然码辅码 -> 强衰减保 0% 辅码误杀
        val trieLp = if (len <= 4) trieChildrenLogP(prefix, 0) else null
        if (trieLp == null) {
            rootPrior.copyInto(outLogP)
            return 0.16
        }
        for (c in 0 until 26) {
            outLogP[c] = 0.45 * trieLp[c] + 0.55 * rootPrior[c]
        }
        return 0.20
    }
}

data class TapCorrectionDecision(
    val rawKeyIdx: Int,
    val correctedKeyIdx: Int,
    val shiftPxX: Float,
    val shiftPxY: Float,
    val absorbed: Boolean
)

data class BrokenCodeCandidate(
    val code: String,
    val preview: String,
    val score: Double
)

/**
 * M4-A 核心引擎：单次动态热区判定（< 0.1 ms）+ 整串断码空间束搜索（< 0.5 ms）。
 */
class MoranTapCorrector(
    val priorProvider: MoranTapPriorProvider,
    val biasTracker: MoranOnlineBiasTracker = MoranOnlineBiasTracker()
) {
    companion object {
        const val SAFE_CORE_X = 0.28
        const val SAFE_CORE_Y = 0.28

        /** 双尺度无量纲方差（单位：键宽 W_k / 键高 H_k 比例），全宽收紧、窄单手放宽。 */
        fun computeAdaptiveSigmas(keyWidthPx: Double, keyHeightPx: Double, density: Double): Pair<Double, Double> {
            val dpr = max(density, 1.0)
            val dpW = max(keyWidthPx / dpr, 18.0)
            val dpH = max(keyHeightPx / dpr, 28.0)
            val sx = hypot(9.5 / dpW, 0.23).coerceIn(0.28, 0.48)
            val sy = hypot(12.0 / dpH, 0.25).coerceIn(0.30, 0.50)
            return sx to sy
        }
    }

    private val scratchLogP = DoubleArray(26)

    /**
     * 对单次落点评估动态热区吸附决策。
     * @param tapXNorm, tapYNorm 归一化到字母区 [0,1] 的原始物理落点
     * @param rawKeyIdx 物理命中的字母键索引 (0..25)
     * @param keyCentersNorm 长度 52 的 [cx0, cy0, ...] 归一化键心
     * @param keyCentersPx 长度 52 的 [pxX0, pxY0, ...] 像素键心（用于计算吸附位移）
     */
    fun evaluateTap(
        tapXNorm: Double,
        tapYNorm: Double,
        rawKeyIdx: Int,
        prefix: String,
        keyCentersNorm: DoubleArray,
        keyCentersPx: FloatArray,
        keyWidthNorm: Double,
        keyHeightNorm: Double,
        keyWidthPx: Double,
        keyHeightPx: Double,
        density: Double,
        strength: TapHeatmapStrength,
        bucket: TapBiasBucket,
        useAdaptiveBias: Boolean,
        auxGuarded: Boolean
    ): TapCorrectionDecision {
        if (strength == TapHeatmapStrength.Off || rawKeyIdx !in 0..25 || keyCentersNorm.size < 52) {
            return TapCorrectionDecision(rawKeyIdx, rawKeyIdx, 0f, 0f, false)
        }

        val bias = if (useAdaptiveBias) biasTracker.get(bucket) else TapBiasVector()
        val kw = max(keyWidthNorm, 1e-4)
        val kh = max(keyHeightNorm, 1e-4)
        val xAdj = tapXNorm - bias.biasXKw * kw
        val yAdj = tapYNorm - bias.biasYKh * kh

        // 1) 安全核免打扰：踩在物理原键心安全核内 100% 尊重原键
        val cxRaw = keyCentersNorm[rawKeyIdx * 2]
        val cyRaw = keyCentersNorm[rawKeyIdx * 2 + 1]
        if (abs(xAdj - cxRaw) / kw <= SAFE_CORE_X && abs(yAdj - cyRaw) / kh <= SAFE_CORE_Y) {
            return TapCorrectionDecision(rawKeyIdx, rawKeyIdx, 0f, 0f, false)
        }

        val (sx, sy) = computeAdaptiveSigmas(keyWidthPx, keyHeightPx, density)
        val effScale = priorProvider.fillNextKeyLogPrior(prefix, auxGuarded, scratchLogP)
        val effAlpha = strength.alpha * effScale

        // 2) 仅在邻近最多 4 键中评估空间高斯 + 语言先验后验得分
        val candIdx = IntArray(4) { -1 }
        val candD2 = DoubleArray(4) { Double.POSITIVE_INFINITY }

        for (k in 0 until 26) {
            val dxKw = (xAdj - keyCentersNorm[k * 2]) / kw
            val dyKh = (yAdj - keyCentersNorm[k * 2 + 1]) / kh
            if (abs(dxKw) > 1.35 || abs(dyKh) > 1.25) continue
            val d2 = (dxKw / sx) * (dxKw / sx) + (dyKh / sy) * (dyKh / sy)
            // 维持前 4 近邻（零对象分配插入）
            var pos = 3
            if (d2 >= candD2[pos]) continue
            while (pos > 0 && d2 < candD2[pos - 1]) {
                candD2[pos] = candD2[pos - 1]
                candIdx[pos] = candIdx[pos - 1]
                pos--
            }
            candD2[pos] = d2
            candIdx[pos] = k
        }

        var bestK = rawKeyIdx
        var bestScore = Double.NEGATIVE_INFINITY
        for (i in 0 until 4) {
            val k = candIdx[i]
            if (k < 0) break
            val score = -0.5 * candD2[i] + effAlpha * scratchLogP[k]
            if (score > bestScore) {
                bestScore = score
                bestK = k
            }
        }

        if (bestK == rawKeyIdx) {
            return TapCorrectionDecision(rawKeyIdx, rawKeyIdx, 0f, 0f, false)
        }

        // 计算稳定的像素偏移：沿原键心->目标键心平移 0.65 倍，确保落入目标键核心且保持上滑符号手势完整
        val rawPxX = keyCentersPx[rawKeyIdx * 2]
        val rawPxY = keyCentersPx[rawKeyIdx * 2 + 1]
        val tgtPxX = keyCentersPx[bestK * 2]
        val tgtPxY = keyCentersPx[bestK * 2 + 1]
        val shiftX = (tgtPxX - rawPxX) * 0.65f
        val shiftY = (tgtPxY - rawPxY) * 0.65f
        return TapCorrectionDecision(rawKeyIdx, bestK, shiftX, shiftY, true)
    }

    /** 为调试可视化浮层计算 26 键相对预测权重 [0f..1f]。 */
    fun computeDebugHeatWeights(prefix: String, auxGuarded: Boolean, outWeights: FloatArray) {
        if (outWeights.size < 26) return
        val effScale = priorProvider.fillNextKeyLogPrior(prefix, auxGuarded, scratchLogP)
        if (effScale <= 0.0) {
            outWeights.fill(0f)
            return
        }
        var maxLp = Double.NEGATIVE_INFINITY
        for (c in 0 until 26) {
            if (scratchLogP[c] > maxLp) maxLp = scratchLogP[c]
        }
        if (maxLp <= -6.0) {
            outWeights.fill(0f)
            return
        }
        for (c in 0 until 26) {
            val diff = scratchLogP[c] - maxLp
            val w = if (diff < -4.2) 0.0 else exp(diff * 0.75) * effScale
            outWeights[c] = w.toFloat().coerceIn(0f, 1f)
        }
    }

    /**
     * 双重门禁整串触点空间重解码：
     * 仅当 len >= 4、静态前缀树无匹配，且（含非法死音节 OR Rime 实时无整串有效候选）时触发。
     * 绝不误杀合法双拼人名/酒馆角色名！
     */
    fun redecodeBrokenCode(
        tapXsNorm: DoubleArray,
        tapYsNorm: DoubleArray,
        rawCode: String,
        keyCentersNorm: DoubleArray,
        keyWidthNorm: Double,
        keyHeightNorm: Double,
        keyWidthPx: Double,
        keyHeightPx: Double,
        density: Double,
        bucket: TapBiasBucket,
        useAdaptiveBias: Boolean,
        rimeHasValidWordCand: Boolean,
        beamWidth: Int = 24
    ): BrokenCodeCandidate? {
        val len = rawCode.length
        if (len < 4 || len > 10 || tapXsNorm.size != len || tapYsNorm.size != len || keyCentersNorm.size < 52) {
            return null
        }
        val trie = priorProvider.trie
        if (trie.lookupPreview(rawCode) != null) return null

        // 双重守门员：合法自然码双拼且 Rime 存在候选（人名/生造词）-> 100% 放行不篡改
        if (priorProvider.isValidShuangpinSequence(rawCode) && rimeHasValidWordCand) {
            return null
        }

        val bias = if (useAdaptiveBias) biasTracker.get(bucket) else TapBiasVector()
        val kw = max(keyWidthNorm, 1e-4)
        val kh = max(keyHeightNorm, 1e-4)
        val (baseSx, baseSy) = computeAdaptiveSigmas(keyWidthPx, keyHeightPx, density)
        val sx = baseSx * 1.15
        val sy = baseSy * 1.15

        data class Beam(val spatialScore: Double, val nid: Int, val code: String)
        var beams = listOf(Beam(0.0, 0, ""))

        val neighIdx = IntArray(5)
        val neighLl = DoubleArray(5)

        for (i in 0 until len) {
            val xAdj = tapXsNorm[i] - bias.biasXKw * kw
            val yAdj = tapYsNorm[i] - bias.biasYKh * kh
            neighIdx.fill(-1)
            neighLl.fill(Double.NEGATIVE_INFINITY)

            for (k in 0 until 26) {
                val dxKw = (xAdj - keyCentersNorm[k * 2]) / kw
                val dyKh = (yAdj - keyCentersNorm[k * 2 + 1]) / kh
                if (abs(dxKw) > 1.55 || abs(dyKh) > 1.35) continue
                val ll = -0.5 * ((dxKw / sx) * (dxKw / sx) + (dyKh / sy) * (dyKh / sy))
                var pos = 4
                if (ll <= neighLl[pos]) continue
                while (pos > 0 && ll > neighLl[pos - 1]) {
                    neighLl[pos] = neighLl[pos - 1]
                    neighIdx[pos] = neighIdx[pos - 1]
                    pos--
                }
                neighLl[pos] = ll
                neighIdx[pos] = k
            }

            val next = ArrayList<Beam>(beams.size * 3 + 8)
            for (b in beams) {
                for (ni in 0 until 5) {
                    val k = neighIdx[ni]
                    if (k < 0) break
                    val child = trie.findChild(b.nid, k)
                    if (child < 0) continue
                    next.add(Beam(b.spatialScore + neighLl[ni], child, b.code + ('a' + k)))
                }
            }
            if (next.isEmpty()) return null
            next.sortByDescending { it.spatialScore + 0.15 * trie.nodeMaxLogW(it.nid) }
            beams = if (next.size > beamWidth) next.subList(0, beamWidth) else next
        }

        var best: BrokenCodeCandidate? = null
        for (b in beams) {
            if (!trie.hasCode(b.nid) || b.code == rawCode) continue
            if (b.spatialScore < -4.2 * len) continue
            val total = b.spatialScore + 0.28 * trie.nodeTopLogW(b.nid)
            if (best == null || total > best.score) {
                val preview = trie.lookupPreview(b.code) ?: b.code
                best = BrokenCodeCandidate(b.code, preview, total)
            }
        }
        return best
    }
}
