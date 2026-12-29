/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe v0.6.0 — 端侧个人活词典 + 滑行 6 参数空间偏置三桶自学习
 *
 * 设计铁律：
 *   1. 纯 JVM 零 Android 强依赖，支持 JUnit 直接单测闭环验证。
 *   2. 严格 100% 本地离线，遇密码框与英文模式自动静音；支持一键彻底清零。
 *   3. 绝不干涉原生 Rime 同码内部魔然词序，仅优化不同魔然编码间的滑行消歧与个人新词直出。
 */
package org.fcitx.fcitx5.android.input.moran

import kotlin.math.abs
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min

/**
 * 端侧个人活词典 + 双词上下文搭配累加器（参考 CHI '15 / Gboard personal .lm.acc）：
 * 记录用户频繁上屏、经紫边胶囊手动纠正、或经开放双拼打出的新词编码及相邻词对，
 * 赋予温和限幅先验加分（一元上限 +0.85，二元搭配上限 +0.80），并让确认过的开放双拼新词免受严苛 OOV 门控。
 */
class MoranPersonalLexicon(
    private val maxEntries: Int = 1500,
    private val maxBonus: Double = 0.85,
    private val maxBigrams: Int = 2000,
    private val maxBigramBonus: Double = 0.80,
    private val contextWindowMs: Long = 25_000L,
    private val minCodeLen: Int = 2,
    private val maxCodeLen: Int = 10
) {
    data class Entry(
        var score: Double,
        var isOov: Boolean,
        var lastSeq: Long
    )

    private data class BigramEntry(
        var score: Double,
        var lastSeq: Long
    )

    private val entries = LinkedHashMap<String, Entry>(256, 0.75f, true)
    private val bigrams = LinkedHashMap<String, BigramEntry>(256, 0.75f, true)
    private var seqCounter: Long = 0L
    private var dirtyCount: Int = 0
    private var lastCommittedCode: String? = null
    private var lastCommittedMs: Long = 0L

    @Synchronized
    fun size(): Int = entries.size

    @Synchronized
    fun bigramSize(): Int = bigrams.size

    @Synchronized
    fun resetContext() {
        lastCommittedCode = null
        lastCommittedMs = 0L
    }

    @Synchronized
    fun scoreBonus(code: String, nowMs: Long = System.currentTimeMillis()): Double {
        var total = 0.0
        val e = entries[code]
        if (e != null && e.score > 0.0) {
            total += min(maxBonus, 0.28 * ln1p(e.score))
        }
        val prev = lastCommittedCode
        if (prev != null && prev != code && nowMs >= lastCommittedMs && (nowMs - lastCommittedMs) <= contextWindowMs) {
            val be = bigrams["$prev\t$code"]
            if (be != null && be.score > 0.0) {
                total += min(maxBigramBonus, 0.42 * ln1p(be.score))
            }
        }
        return total
    }

    @Synchronized
    fun isKnownOovWord(code: String): Boolean {
        val e = entries[code] ?: return false
        return e.isOov && e.score >= 0.65
    }

    /** 记录用户正常滑行确认上屏的合法魔然编码及相邻上下文搭配。 */
    @Synchronized
    fun observeAccepted(code: String, isOov: Boolean, nowMs: Long = System.currentTimeMillis()): Boolean {
        return observeInternal(code, delta = if (isOov) 1.35 else 0.70, bigramDelta = 1.0, isOov = isOov, nowMs = nowMs)
    }

    /** 记录用户点击紫边备选胶囊手动纠正的魔然编码（赋予更高学习权重，减少下次再点胶囊）。 */
    @Synchronized
    fun observeAltSelected(code: String, isOov: Boolean, nowMs: Long = System.currentTimeMillis()): Boolean {
        return observeInternal(code, delta = if (isOov) 2.60 else 2.10, bigramDelta = 2.2, isOov = isOov, nowMs = nowMs)
    }

    private fun observeInternal(code: String, delta: Double, bigramDelta: Double, isOov: Boolean, nowMs: Long): Boolean {
        if (code.length !in minCodeLen..maxCodeLen) return false
        for (ch in code) {
            if (ch !in 'a'..'z') return false
        }
        seqCounter++
        val cur = entries[code]
        if (cur != null) {
            cur.score = min(40.0, cur.score * 0.985 + delta)
            if (isOov) cur.isOov = true
            cur.lastSeq = seqCounter
        } else {
            entries[code] = Entry(score = delta, isOov = isOov, lastSeq = seqCounter)
            pruneIfNeeded()
        }
        val prev = lastCommittedCode
        if (prev != null && prev != code && nowMs >= lastCommittedMs && (nowMs - lastCommittedMs) <= contextWindowMs) {
            val key = "$prev\t$code"
            val curBi = bigrams[key]
            if (curBi != null) {
                curBi.score = min(30.0, curBi.score * 0.985 + bigramDelta)
                curBi.lastSeq = seqCounter
            } else {
                bigrams[key] = BigramEntry(score = bigramDelta, lastSeq = seqCounter)
                pruneBigramsIfNeeded()
            }
        }
        lastCommittedCode = code
        lastCommittedMs = nowMs
        dirtyCount++
        return dirtyCount >= 5
    }

    @Synchronized
    fun markFlushed() {
        dirtyCount = 0
    }

    private fun pruneIfNeeded() {
        if (entries.size <= maxEntries) return
        val target = (maxEntries * 0.90).toInt().coerceAtLeast(1)
        val ranked = entries.entries.sortedBy { it.value.score + (it.value.lastSeq.toDouble() / max(1L, seqCounter)) * 2.0 }
        val toDrop = entries.size - target
        for (i in 0 until toDrop) {
            entries.remove(ranked[i].key)
        }
    }

    private fun pruneBigramsIfNeeded() {
        if (bigrams.size <= maxBigrams) return
        val target = (maxBigrams * 0.90).toInt().coerceAtLeast(1)
        val ranked = bigrams.entries.sortedBy { it.value.score + (it.value.lastSeq.toDouble() / max(1L, seqCounter)) * 2.0 }
        val toDrop = bigrams.size - target
        for (i in 0 until toDrop) {
            bigrams.remove(ranked[i].key)
        }
    }

    @Synchronized
    fun resetAll() {
        entries.clear()
        bigrams.clear()
        seqCounter = 0L
        dirtyCount = 0
        lastCommittedCode = null
        lastCommittedMs = 0L
    }

    @Synchronized
    fun serializeTsv(): String {
        val sb = StringBuilder((entries.size + bigrams.size) * 28)
        for ((code, e) in entries) {
            sb.append(code).append('\t')
                .append(String.format(java.util.Locale.US, "%.3f", e.score)).append('\t')
                .append(if (e.isOov) '1' else '0').append('\t')
                .append(e.lastSeq).append('\n')
        }
        for ((pairKey, be) in bigrams) {
            sb.append("B\t").append(pairKey).append('\t')
                .append(String.format(java.util.Locale.US, "%.3f", be.score)).append('\t')
                .append(be.lastSeq).append('\n')
        }
        return sb.toString()
    }

    @Synchronized
    fun loadTsv(text: String) {
        entries.clear()
        bigrams.clear()
        lastCommittedCode = null
        lastCommittedMs = 0L
        var maxSeq = 0L
        for (rawLine in text.lineSequence()) {
            val line = rawLine.trim()
            if (line.isEmpty()) continue
            val parts = line.split('\t')
            if (parts[0] == "B" && parts.size >= 4) {
                val p = parts[1]
                val c = parts[2]
                if (p.length !in minCodeLen..maxCodeLen || c.length !in minCodeLen..maxCodeLen) continue
                if (p.any { it !in 'a'..'z' } || c.any { it !in 'a'..'z' }) continue
                val sc = parts[3].toDoubleOrNull()?.coerceIn(0.0, 30.0) ?: continue
                val seq = parts.getOrNull(4)?.toLongOrNull() ?: (++maxSeq)
                if (seq > maxSeq) maxSeq = seq
                bigrams["$p\t$c"] = BigramEntry(sc, seq)
                continue
            }
            if (parts.size < 3) continue
            val code = parts[0]
            if (code.length !in minCodeLen..maxCodeLen || code.any { it !in 'a'..'z' }) continue
            val sc = parts[1].toDoubleOrNull()?.coerceIn(0.0, 40.0) ?: continue
            val oov = parts[2] == "1"
            val seq = parts.getOrNull(3)?.toLongOrNull() ?: (++maxSeq)
            if (seq > maxSeq) maxSeq = seq
            entries[code] = Entry(sc, oov, seq)
        }
        seqCounter = maxSeq
        dirtyCount = 0
        pruneIfNeeded()
        pruneBigramsIfNeeded()
    }
}

/**
 * 滑行起终点 6 参数空间偏置三桶（Full / Left / Right）端侧在线自适应器
 * （参考 MobileHCI '22 Spatial Model Personalization in Gboard）：
 * 学习相对当前 moran_trie.bin 基准场的残差增量 (dWx[3], dWy[3])，
 * 换手机、调整键盘宽度或切换左右手后滑行数十词即可自动贴合手指落点。
 */
data class SwipeBiasField(
    val wx0: Double = 0.0,
    val wx1: Double = 0.0,
    val wx2: Double = 0.0,
    val wy0: Double = 0.0,
    val wy1: Double = 0.0,
    val wy2: Double = 0.0,
    val sampleCount: Int = 0
) {
    fun toWxArray(): DoubleArray = doubleArrayOf(wx0, wx1, wx2)
    fun toWyArray(): DoubleArray = doubleArrayOf(wy0, wy1, wy2)
}

class MoranSwipeBiasTracker(
    private val baseLr: Double = 0.032,
    private val maxAbsConst: Double = 0.065,
    private val maxAbsSlope: Double = 0.055
) {
    private val buckets = HashMap<TapBiasBucket, SwipeBiasField>(3).apply {
        put(TapBiasBucket.Full, SwipeBiasField())
        put(TapBiasBucket.Left, SwipeBiasField())
        put(TapBiasBucket.Right, SwipeBiasField())
    }

    @Synchronized
    fun get(bucket: TapBiasBucket): SwipeBiasField = buckets[bucket] ?: SwipeBiasField()

    @Synchronized
    fun loadBucket(bucket: TapBiasBucket, field: SwipeBiasField) {
        buckets[bucket] = SwipeBiasField(
            wx0 = field.wx0.coerceIn(-maxAbsConst, maxAbsConst),
            wx1 = field.wx1.coerceIn(-maxAbsSlope, maxAbsSlope),
            wx2 = field.wx2.coerceIn(-maxAbsSlope, maxAbsSlope),
            wy0 = field.wy0.coerceIn(-maxAbsConst, maxAbsConst),
            wy1 = field.wy1.coerceIn(-maxAbsSlope, maxAbsSlope),
            wy2 = field.wy2.coerceIn(-maxAbsSlope, maxAbsSlope),
            sampleCount = field.sampleCount.coerceAtLeast(0)
        )
    }

    /**
     * 在高置信滑行确认上屏后，用起终点残差做带 L2 阻尼的 Online SGD 微调该布局桶的 6 参数偏移增量。
     */
    @Synchronized
    fun observeConfirmedSwipe(
        bucket: TapBiasBucket,
        code: String,
        startX: Double,
        startY: Double,
        endX: Double,
        endY: Double,
        keyCenters: DoubleArray,
        baseThumbWx: DoubleArray,
        baseThumbWy: DoubleArray
    ): SwipeBiasField {
        if (code.length < 2 || keyCenters.size < 52 || baseThumbWx.size < 3 || baseThumbWy.size < 3) {
            return get(bucket)
        }
        val i0 = code[0] - 'a'
        val i1 = code[code.length - 1] - 'a'
        if (i0 !in 0..25 || i1 !in 0..25) return get(bucket)

        var cur = get(bucket)
        val effLr = if (cur.sampleCount < 25) max(baseLr, 1.0 / (cur.sampleCount + 12.0)) else baseLr
        val decay = 0.997 // 轻微 L2 阻尼防长程漂移

        var wx0 = cur.wx0; var wx1 = cur.wx1; var wx2 = cur.wx2
        var wy0 = cur.wy0; var wy1 = cur.wy1; var wy2 = cur.wy2
        var updatedAny = false

        val endpoints = arrayOf(
            doubleArrayOf(startX, startY, keyCenters[i0 * 2], keyCenters[i0 * 2 + 1]),
            doubleArrayOf(endX, endY, keyCenters[i1 * 2], keyCenters[i1 * 2 + 1])
        )
        for (ep in endpoints) {
            val ox = ep[0]; val oy = ep[1]
            val kx = ep[2]; val ky = ep[3]
            if (!ox.isFinite() || !oy.isFinite() || !kx.isFinite() || !ky.isFinite()) continue
            val predX = kx + (baseThumbWx[0] + wx0) + (baseThumbWx[1] + wx1) * kx + (baseThumbWx[2] + wx2) * ky
            val predY = ky + (baseThumbWy[0] + wy0) + (baseThumbWy[1] + wy1) * kx + (baseThumbWy[2] + wy2) * ky
            val errX = ox - predX
            val errY = oy - predY
            // 仅吸收合理落点残差，过滤滑飞/误触离群点
            if (abs(errX) > 0.14 || abs(errY) > 0.22) continue

            // 以中心 (0.5, 0.5) 居中化特征，避免常数项与斜率项耦合震荡
            val cx = kx - 0.5
            val cy = ky - 0.5
            wx0 = (wx0 * decay + effLr * errX).coerceIn(-maxAbsConst, maxAbsConst)
            wx1 = (wx1 * decay + effLr * 0.65 * errX * cx).coerceIn(-maxAbsSlope, maxAbsSlope)
            wx2 = (wx2 * decay + effLr * 0.65 * errX * cy).coerceIn(-maxAbsSlope, maxAbsSlope)

            wy0 = (wy0 * decay + effLr * errY).coerceIn(-maxAbsConst, maxAbsConst)
            wy1 = (wy1 * decay + effLr * 0.65 * errY * cx).coerceIn(-maxAbsSlope, maxAbsSlope)
            wy2 = (wy2 * decay + effLr * 0.65 * errY * cy).coerceIn(-maxAbsSlope, maxAbsSlope)
            updatedAny = true
        }

        if (!updatedAny) return cur
        val next = SwipeBiasField(wx0, wx1, wx2, wy0, wy1, wy2, cur.sampleCount + 1)
        buckets[bucket] = next
        return next
    }

    @Synchronized
    fun resetAll() {
        for (b in TapBiasBucket.entries) {
            buckets[b] = SwipeBiasField()
        }
    }
}

/**
 * 英文模式离线滑行辅助器（纯 JVM，支持 JUnit 单测）：
 * 负责 Shift / CapsLock 大小写联动、智能前导空格（不留尾随空格打架）与网址/邮箱框保护。
 */
object MoranEnglishSwipeHelper {
    const val CAPS_NONE = 0
    const val CAPS_ONCE = 1
    const val CAPS_LOCK = 2

    private const val NO_SPACE_AFTER = "([{\"'“‘/\\_-@:#+=<>"
    private const val SPACE_AFTER_ASCII_PUNCT = ",.!?;:)]}"

    fun applyCaps(word: String, capsMode: Int): String {
        if (word.isEmpty()) return word
        return when (capsMode) {
            CAPS_LOCK -> word.uppercase(java.util.Locale.US)
            CAPS_ONCE -> {
                val first = word[0]
                if (first in 'a'..'z') first.uppercaseChar() + word.substring(1) else word
            }
            else -> word
        }
    }

    fun formatCommitText(
        word: String,
        textBeforeCursor: CharSequence?,
        autoSpace: Boolean
    ): String {
        if (word.isEmpty() || !autoSpace || textBeforeCursor.isNullOrEmpty()) return word
        val prev = textBeforeCursor[textBeforeCursor.length - 1]
        if (prev.isWhitespace() || prev in NO_SPACE_AFTER) return word
        // 仅在纯 ASCII 英文/数字或半角英文标点后自动补空格；汉字与中文全角标点后不插半截空格（明天call吗？）
        val isAsciiWord = prev in 'a'..'z' || prev in 'A'..'Z' || prev in '0'..'9'
        return if (isAsciiWord || prev in SPACE_AFTER_ASCII_PUNCT) {
            " $word"
        } else {
            word
        }
    }

    /** 网址栏与邮箱地址输入框自动关闭前导空格，避免意外断词。 */
    fun isNoAutoSpaceInputType(inputType: Int): Boolean {
        val cls = inputType and 0x0000000F
        if (cls != 0x00000001) return false // TYPE_CLASS_TEXT
        val variation = inputType and 0x00000FF0
        return variation == 0x00000010 || // TYPE_TEXT_VARIATION_URI
            variation == 0x00000020 ||    // TYPE_TEXT_VARIATION_EMAIL_ADDRESS
            variation == 0x000000D0       // TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS
    }
}

/**
 * 魔然中文态零占屏中英混滑门控器（纯 JVM，支持 JUnit 单测）：
 * 复用主推理 64 帧声学发射矩阵，仅放行 >= 4 字母、不在中文前缀树内、
 * 且声学分大幅碾压中文库内真词的高频英文词；同时保留原中文 Top-1/2 作为紫边备选胶囊。
 */
object MoranMixedEnglishHelper {
    const val MIN_CODE_LEN = 4
    const val MIN_EN_CTC = -9.5

    fun isInTrieRealChinese(cand: MoranSwipeCandidate): Boolean {
        return !(cand.code.length >= 4 && (cand.flags and MoranBinaryTrie.FLAG_SYLLABLE) != 0)
    }

    fun shouldTrigger(
        enCode: String,
        enCtc: Double,
        enTopLogW: Double,
        cnBestInTrieCtc: Double,
        existsInCnTrie: Boolean,
        isValidFourCharZrmPair: Boolean
    ): Boolean {
        if (enCode.length < MIN_CODE_LEN || existsInCnTrie || enTopLogW.isNaN() || enCtc <= MIN_EN_CTC) {
            return false
        }
        val diff = enCtc - cnBestInTrieCtc
        if (enCode.length >= 5) {
            return enTopLogW >= 1.05 && diff >= 2.0
        }
        return if (isValidFourCharZrmPair) {
            (enTopLogW >= 2.2 && diff >= 4.0) || (enTopLogW >= 1.2 && diff >= 5.2)
        } else {
            (enTopLogW >= 1.8 && diff >= 2.2) || (enTopLogW >= 1.2 && diff >= 4.5)
        }
    }

    fun mergeIfTriggered(
        cnCandidates: List<MoranSwipeCandidate>,
        enCandidates: List<MoranSwipeCandidate>,
        cnTrie: MoranBinaryTrie,
        enTrie: MoranBinaryTrie,
        topK: Int
    ): List<MoranSwipeCandidate> {
        val enTop = enCandidates.firstOrNull() ?: return cnCandidates
        val code = enTop.code
        if (code.length < MIN_CODE_LEN) return cnCandidates
        var cnBestCtc = -99.0
        var seenReal = 0
        for (c in cnCandidates) {
            if (isInTrieRealChinese(c)) {
                if (c.ctcScore > cnBestCtc) cnBestCtc = c.ctcScore
                seenReal++
                if (seenReal >= 3) break
            }
        }
        val existsInCn = cnTrie.lookupPreview(code) != null
        val validZrmPair = code.length == 4 &&
            cnTrie.isValidTwoCharSyllable(code[0] - 'a', code[1] - 'a') &&
            cnTrie.isValidTwoCharSyllable(code[2] - 'a', code[3] - 'a')
        val enLogW = enTrie.lookupTopLogW(code)
        if (!shouldTrigger(code, enTop.ctcScore, enLogW, cnBestCtc, existsInCn, validZrmPair)) {
            return cnCandidates
        }
        val topScore = cnCandidates.firstOrNull()?.score ?: enTop.score
        val mixedItem = enTop.copy(
            score = max(enTop.score, topScore + 0.05),
            flags = MoranBinaryTrie.FLAG_MIXED_EN
        )
        val out = ArrayList<MoranSwipeCandidate>(min(topK, cnCandidates.size + 1))
        out.add(mixedItem)
        for (c in cnCandidates) {
            if (out.size >= topK) break
            if (c.code != code) out.add(c)
        }
        return out
    }
}
