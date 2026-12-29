/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M6-B — 零堆内存 mmap Rime::Grammar/1.0 (.gram) 跨编码语境裁判
 *
 * 设计铁律：
 *   1. 纯 JVM 零 Android 强依赖，1:1 比特级对齐开源 librime-octagram 格式与 Darts-clone 双数组遍历。
 *   2. 只读 FileChannel.map(READ_ONLY) 直接复用手机 data/rime/ 下的 .gram 文件，APK 增重 0 KB、JVM 堆内存增量 0 KB。
 *   3. 绝不干涉 Rime 同码内部候选词序；仅在滑行 Top-1/2 声学分胶着时，结合光标前连续汉字消歧不同编码。
 *   4. 未安装 .gram、句首/标点后无连续汉字上文或文件损坏时 100% 静默退回原生分数。
 */
package org.fcitx.fcitx5.android.input.moran

import java.io.Closeable
import java.io.File
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.nio.file.StandardOpenOption
import kotlin.math.max
import kotlin.math.min

class MoranOctagramScorer private constructor(
    val sourceFile: File,
    val isCharLevelGram: Boolean,
    private val channel: FileChannel,
    private val buf: MappedByteBuffer,
    private val arrByteOffset: Int,
    val arraySize: Int,
    val collocationMaxLength: Int = 5,
    val collocationMinLength: Int = 3,
    val collocationPenalty: Double = -12.0,
    val nonCollocationPenalty: Double = -12.0,
    val weakCollocationPenalty: Double = -24.0
) : Closeable {

    companion object {
        private const val K_VALUE_SCALE = 10000.0
        private const val HEADER_MAGIC_PREFIX = "Rime::Grammar/"
        private const val MAX_MATCHES = 8

        /**
         * 从光标前原始文本提取末尾连续汉字上文（最多 maxChars 字）。
         * 一旦遇到标点、空格、换行、数字或英文字母立刻截断，避免跨句污染新句句首。
         */
        fun extractTrailingCjkContext(textBeforeCursor: CharSequence?, maxChars: Int = 6): String {
            if (textBeforeCursor.isNullOrEmpty() || maxChars <= 0) return ""
            var end = textBeforeCursor.length
            var start = end
            while (start > 0 && (end - start) < maxChars) {
                val ch = textBeforeCursor[start - 1]
                if (isCommonCjk(ch)) {
                    start--
                } else {
                    break
                }
            }
            return if (start < end) textBeforeCursor.subSequence(start, end).toString() else ""
        }

        fun isCommonCjk(ch: Char): Boolean {
            val code = ch.code
            return code in 0x4E00..0x9FFF
        }

        fun isAllCommonCjk(text: String): Boolean {
            if (text.isEmpty()) return false
            for (i in text.indices) {
                if (!isCommonCjk(text[i])) return false
            }
            return true
        }

        /**
         * 1:1 复刻 librime-octagram src/gram_encoding.cc:encode。
         */
        fun encode(text: String): ByteArray {
            if (text.isEmpty()) return ByteArray(0)
            val out = ByteArray(text.length * 5)
            var len = 0
            for (i in text.indices) {
                val u = text[i].code
                if (u < 0x80) {
                    out[len++] = (if (u == 0) 0xE0 else u).toByte()
                } else if (u in 0x4000 until 0xA000) {
                    if ((u and 0xFF) == 0) {
                        out[len++] = 0xE1.toByte()
                        out[len++] = (((u ushr 8) + 0x40) and 0xFF).toByte()
                    } else {
                        out[len++] = (((u ushr 8) + 0x40) and 0xFF).toByte()
                        out[len++] = (u and 0xFF).toByte()
                    }
                } else {
                    var bits = 32
                    var tmp = u
                    while (bits > 0 && (tmp and 0xFE000000.toInt()) == 0) {
                        bits -= 7
                        tmp = tmp shl 7
                    }
                    var nbytes = (bits + 6) / 7
                    out[len++] = (0xE0 or nbytes).toByte()
                    while (nbytes > 0) {
                        nbytes--
                        out[len++] = (((tmp ushr 25) and 0x7F) or 0x80).toByte()
                        tmp = tmp shl 7
                    }
                }
            }
            return out.copyOf(len)
        }

        fun unicodeLen(encoded: ByteArray, byteLen: Int): Int {
            var pos = 0
            var cnt = 0
            val lim = min(byteLen, encoded.size)
            while (pos < lim) {
                val b = encoded[pos].toInt() and 0xFF
                pos += when {
                    (b and 0x80) == 0 -> 1
                    (b and 0xF0) == 0xE0 -> (b and 0x0F) + 1
                    else -> 2
                }
                cnt++
            }
            return cnt
        }

        fun nextPos(encoded: ByteArray, pos: Int): Int {
            val b = encoded[pos].toInt() and 0xFF
            return when {
                (b and 0x80) == 0 -> pos + 1
                (b and 0xF0) == 0xE0 -> pos + (b and 0x0F) + 1
                else -> pos + 2
            }
        }

        /**
         * 自动探测手机 Rime 目录下的 .gram 语法模型：
         * 1. 若 moran.custom.yaml 明确配置了 grammar/language，优先加载该模型；
         * 2. 否则优先词级模型（bgw / wanxiang / lts），最后回退字级（bgc）。
         */
        fun discoverGramFile(rimeDir: File): File? {
            if (!rimeDir.isDirectory) return null
            val grams = rimeDir.listFiles { f ->
                f.isFile && f.name.endsWith(".gram", ignoreCase = true) && f.length() > 64L
            } ?: return null
            if (grams.isEmpty()) return null

            val preferredLang = readConfiguredLanguage(File(rimeDir, "moran.custom.yaml"))
            if (!preferredLang.isNullOrBlank()) {
                val exact = grams.firstOrNull {
                    it.name.equals("$preferredLang.gram", ignoreCase = true) ||
                        it.name.equals(preferredLang, ignoreCase = true)
                }
                if (exact != null) return exact
            }

            return grams.sortedWith(
                compareBy<File>(
                    { gramPriority(it.name.lowercase()) },
                    { -it.length() },
                    { it.name.lowercase() }
                )
            ).firstOrNull()
        }

        private fun gramPriority(lowerName: String): Int {
            return when {
                lowerName.contains("bgw") -> 0
                lowerName.contains("wanxiang") -> 1
                lowerName.contains("lts") -> 2
                lowerName.contains("bgc") -> 4
                else -> 3
            }
        }

        private fun readConfiguredLanguage(customYaml: File): String? {
            if (!customYaml.isFile || customYaml.length() > 256_000L) return null
            return runCatching {
                val text = customYaml.readText(Charsets.UTF_8)
                val regex = Regex("""(?m)^\s*(?:grammar/language|language)\s*:\s*["']?([A-Za-z0-9._-]+)["']?""")
                regex.find(text)?.groupValues?.getOrNull(1)
            }.getOrNull()
        }

        /**
         * 只读 mmap 打开并校验 Rime::Grammar/1.0 文件；格式不合法或损坏时安全返回 null。
         */
        fun open(gramFile: File): MoranOctagramScorer? {
            if (!gramFile.isFile || gramFile.length() < 48L) return null
            var ch: FileChannel? = null
            return try {
                ch = FileChannel.open(gramFile.toPath(), StandardOpenOption.READ)
                val fileSize = ch.size()
                if (fileSize < 48L || fileSize > Int.MAX_VALUE.toLong()) {
                    ch.close()
                    return null
                }
                val mapped = ch.map(FileChannel.MapMode.READ_ONLY, 0L, fileSize)
                mapped.order(ByteOrder.LITTLE_ENDIAN)

                val magicBytes = ByteArray(32)
                mapped.position(0)
                mapped.get(magicBytes)
                var magicEnd = 0
                while (magicEnd < magicBytes.size && magicBytes[magicEnd].toInt() != 0) magicEnd++
                val magic = String(magicBytes, 0, magicEnd, Charsets.US_ASCII)
                if (!magic.startsWith(HEADER_MAGIC_PREFIX)) {
                    ch.close()
                    return null
                }
                // Metadata: format[32] + uint32 db_checksum (@32) + uint32 double_array_size (@36) + int32 offset (@40)
                val arrSize = mapped.getInt(36)
                val relOffset = mapped.getInt(40)
                val arrByteOffset = 40 + relOffset
                if (arrSize <= 0 || arrByteOffset < 44 || arrByteOffset.toLong() + arrSize.toLong() * 4L > fileSize) {
                    ch.close()
                    return null
                }
                val lower = gramFile.name.lowercase()
                val isCharLevel = lower.contains("bgc") && !lower.contains("bgw")
                MoranOctagramScorer(
                    sourceFile = gramFile,
                    isCharLevelGram = isCharLevel,
                    channel = ch,
                    buf = mapped,
                    arrByteOffset = arrByteOffset,
                    arraySize = arrSize
                )
            } catch (_: Throwable) {
                runCatching { ch?.close() }
                null
            }
        }
    }

    @Volatile
    private var closed = false

    private fun unitAt(idx: Int): Int = buf.getInt(arrByteOffset + (idx shl 2))

    private fun unitOffset(unit: Int): Int {
        val base = unit ushr 10
        return if ((unit and (1 shl 9)) != 0) base shl 3 else base
    }

    private fun lookup(
        ctxEnc: ByteArray,
        ctxOff: Int,
        ctxByteLen: Int,
        wordEnc: ByteArray,
        outVals: IntArray,
        outByteLens: IntArray
    ): Int {
        if (closed || arraySize <= 0) return 0
        var nodePos = 0
        var unit = unitAt(0)
        val ctxEnd = ctxOff + ctxByteLen
        for (i in ctxOff until ctxEnd) {
            val b = ctxEnc[i].toInt() and 0xFF
            nodePos = nodePos xor unitOffset(unit) xor b
            if (nodePos < 0 || nodePos >= arraySize) return 0
            unit = unitAt(nodePos)
            if ((unit and 0x800000FF.toInt()) != b) return 0
        }

        var count = 0
        for (i in wordEnc.indices) {
            val b = wordEnc[i].toInt() and 0xFF
            nodePos = nodePos xor unitOffset(unit) xor b
            if (nodePos < 0 || nodePos >= arraySize) break
            unit = unitAt(nodePos)
            if ((unit and 0x800000FF.toInt()) != b) break
            if ((unit and (1 shl 8)) != 0) {
                val leafPos = nodePos xor unitOffset(unit)
                if (leafPos in 0 until arraySize) {
                    val leaf = unitAt(leafPos)
                    outVals[count] = leaf and 0x7FFFFFFF
                    outByteLens[count] = i + 1
                    count++
                    if (count >= outVals.size) break
                }
            }
        }
        return count
    }

    /**
     * 1:1 复刻 librime-octagram Octagram::Query（全前缀最大搭配分，供单测与字级模型回退）。
     */
    fun queryRaw(context: String, word: String, minColloc: Int = 2): Double {
        if (closed || context.isEmpty() || word.isEmpty()) return nonCollocationPenalty
        val n = min(8, collocationMaxLength - 1)
        val ctxSub = if (context.length > n) context.substring(context.length - n) else context
        val wordSub = if (word.length > n) word.substring(0, n) else word
        val ctxEnc = encode(ctxSub)
        val wordEnc = encode(wordSub)
        val vals = IntArray(MAX_MATCHES)
        val lens = IntArray(MAX_MATCHES)

        var res = nonCollocationPenalty
        var ctxPos = 0
        var ctxLen = ctxSub.length
        while (ctxLen > 0 && ctxPos < ctxEnc.size) {
            val hitCount = lookup(ctxEnc, ctxPos, ctxEnc.size - ctxPos, wordEnc, vals, lens)
            for (k in 0 until hitCount) {
                val mULen = unicodeLen(wordEnc, lens[k])
                val collocLen = ctxLen + mULen
                val whole = (ctxPos == 0 && lens[k] == wordEnc.size)
                val pen = if (collocLen >= minColloc || whole) collocationPenalty else weakCollocationPenalty
                val sc = (vals[k] / K_VALUE_SCALE) + pen
                if (sc > res) res = sc
            }
            ctxPos = nextPos(ctxEnc, ctxPos)
            ctxLen--
        }
        return res
    }

    /**
     * 跨编码候选重排专用整词匹配查表：
     * 仅接受覆盖整个候选词的跨边界搭配（ctx_tail + full_word），
     * 彻底杜绝「不在」这类只匹到候选首字的半截前缀盖死「不在意 vs 不在于」。
     */
    fun queryWholeWord(context: String, word: String, minColloc: Int = collocationMinLength): Double {
        if (closed || context.isEmpty() || word.isEmpty()) return nonCollocationPenalty
        val n = min(8, collocationMaxLength - 1)
        val ctxSub = if (context.length > n) context.substring(context.length - n) else context
        val wordSub = if (word.length > n) word.substring(0, n) else word
        val ctxEnc = encode(ctxSub)
        val wordEnc = encode(wordSub)
        val fullWordBytes = wordEnc.size
        val vals = IntArray(MAX_MATCHES)
        val lens = IntArray(MAX_MATCHES)

        var best = nonCollocationPenalty
        var ctxPos = 0
        var ctxLen = ctxSub.length
        while (ctxLen > 0 && ctxPos < ctxEnc.size) {
            val hitCount = lookup(ctxEnc, ctxPos, ctxEnc.size - ctxPos, wordEnc, vals, lens)
            for (k in 0 until hitCount) {
                if (lens[k] == fullWordBytes) {
                    val mULen = unicodeLen(wordEnc, lens[k])
                    if (ctxLen + mULen >= minColloc) {
                        val sc = (vals[k] / K_VALUE_SCALE) + collocationPenalty
                        if (sc > best) best = sc
                    }
                }
            }
            ctxPos = nextPos(ctxEnc, ctxPos)
            ctxLen--
        }
        return best
    }

    /**
     * 对滑行解码 Top-4 中文候选编码执行按需门控跨码重排：
     * - 仅当 Top-1 与 Top-2 声学总分差 < marginGate 时介入；
     * - 禁止单字高频词仅凭语法分反杀多字真词；
     * - 全员无有效搭配命中时保持原序零扰动。
     */
    fun rerankCandidates(
        candidates: List<MoranSwipeCandidate>,
        cjkContext: String,
        marginGate: Double = 2.5,
        gramWeight: Double = 0.22,
        minCollocLen: Int = collocationMinLength,
        guardSingleAgainstMulti: Boolean = true,
        maxPool: Int = 4
    ): List<MoranSwipeCandidate> {
        if (closed || candidates.size < 2 || cjkContext.isEmpty() || gramWeight <= 0.0) {
            return candidates
        }
        val top1 = candidates[0]
        val top2 = candidates[1]
        if ((top1.score - top2.score) >= marginGate) {
            return candidates
        }
        val effWeight = if (isCharLevelGram) min(gramWeight, 0.15) else gramWeight
        val poolCount = min(candidates.size, max(2, maxPool))
        val top1Len = if (isAllCommonCjk(top1.preview)) top1.preview.length else 0
        val bonuses = DoubleArray(poolCount)
        var anyHit = false

        for (i in 0 until poolCount) {
            val pv = candidates[i].preview
            if (!isAllCommonCjk(pv)) continue
            if (guardSingleAgainstMulti && top1Len >= 2 && pv.length == 1) continue
            val raw = if (isCharLevelGram) {
                queryRaw(cjkContext, pv, minColloc = 2)
            } else {
                queryWholeWord(cjkContext, pv, minColloc = minCollocLen)
            }
            val gain = raw - nonCollocationPenalty
            if (gain > 1e-6) {
                bonuses[i] = effWeight * gain
                anyHit = true
            }
        }
        if (!anyHit) return candidates

        val out = ArrayList<MoranSwipeCandidate>(candidates.size)
        val rerankedHead = ArrayList<MoranSwipeCandidate>(poolCount)
        for (i in 0 until poolCount) {
            val c = candidates[i]
            val b = bonuses[i]
            rerankedHead.add(if (b > 0.0) c.copy(score = c.score + b) else c)
        }
        rerankedHead.sortByDescending { it.score }
        out.addAll(rerankedHead)
        for (i in poolCount until candidates.size) {
            out.add(candidates[i])
        }
        return out
    }

    override fun close() {
        closed = true
        runCatching { channel.close() }
    }
}
