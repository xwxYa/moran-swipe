/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — MRTRIE01 紧凑全量魔然二进制前缀树 + CTC Beam Search + 2D 拇指畸变场软重排
 * 严格 1:1 对齐 m3/build_trie_v3.py:BinaryMoranTrieDecoder
 */
package org.fcitx.fcitx5.android.input.moran

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min

data class MoranSwipeCandidate(
    val code: String,
    val preview: String,
    val score: Double,
    val ctcScore: Double,
    val flags: Int
)

class MoranBinaryTrie private constructor(
    val numNodes: Int,
    val numEdges: Int,
    val numCodes: Int,
    val thumbWx: DoubleArray,
    val thumbWy: DoubleArray,
    private val edgeStart: IntArray,
    private val edgeCount: ByteArray,
    private val entryFlags: ByteArray,
    private val previewLen: ShortArray,
    private val topLogW: FloatArray,
    private val maxLogW: FloatArray,
    private val previewOff: IntArray,
    private val edges: IntArray,
    private val strPool: ByteArray
) {
    companion object {
        private val MAGIC = "MRTRIE01".toByteArray(Charsets.US_ASCII)
        private const val HEADER_SIZE = 56
        private const val NODE_SIZE = 16

        const val ENTRY_HAS_CODE = 0x80
        const val FLAG_FIXED = 1
        const val FLAG_FLY = 2
        const val FLAG_MULTI = 4
        const val FLAG_EXTRA = 8
        const val FLAG_CHAR_AUX = 16
        const val FLAG_SHORT4 = 32
        const val FLAG_SYLLABLE = 64
        const val FLAG_MIXED_EN = 128

        private const val NEG_INF = -1e30
        private const val LETTERS = "abcdefghijklmnopqrstuvwxyz"

        fun load(bytes: ByteArray): MoranBinaryTrie {
            require(bytes.size >= HEADER_SIZE) { "MRTRIE01 truncated header: ${bytes.size}" }
            for (i in MAGIC.indices) {
                require(bytes[i] == MAGIC[i]) { "Invalid MRTRIE01 magic" }
            }
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            bb.position(8)
            val numNodes = bb.int
            val numEdges = bb.int
            val numCodes = bb.int
            val strBytes = bb.int
            bb.int // reserved 0
            bb.int // reserved 1
            val thumbWx = doubleArrayOf(bb.float.toDouble(), bb.float.toDouble(), bb.float.toDouble())
            val thumbWy = doubleArrayOf(bb.float.toDouble(), bb.float.toDouble(), bb.float.toDouble())

            val edgeStart = IntArray(numNodes)
            val edgeCount = ByteArray(numNodes)
            val entryFlags = ByteArray(numNodes)
            val previewLen = ShortArray(numNodes)
            val topLogW = FloatArray(numNodes)
            val maxLogW = FloatArray(numNodes)
            val previewOff = IntArray(numNodes)

            for (i in 0 until numNodes) {
                edgeStart[i] = bb.int
                edgeCount[i] = bb.get()
                entryFlags[i] = bb.get()
                previewLen[i] = bb.short
                val tq = bb.short.toInt() and 0xFFFF
                val mq = bb.short.toInt() and 0xFFFF
                topLogW[i] = tq * 0.001f
                maxLogW[i] = mq * 0.001f
                previewOff[i] = bb.int
            }

            val edges = IntArray(numEdges)
            for (i in 0 until numEdges) {
                edges[i] = bb.int
            }

            val strPool = ByteArray(strBytes)
            bb.get(strPool)

            return MoranBinaryTrie(
                numNodes = numNodes,
                numEdges = numEdges,
                numCodes = numCodes,
                thumbWx = thumbWx,
                thumbWy = thumbWy,
                edgeStart = edgeStart,
                edgeCount = edgeCount,
                entryFlags = entryFlags,
                previewLen = previewLen,
                topLogW = topLogW,
                maxLogW = maxLogW,
                previewOff = previewOff,
                edges = edges,
                strPool = strPool
            )
        }

        fun load(stream: InputStream): MoranBinaryTrie = load(stream.readBytes())

        private fun logAddExp(a: Double, b: Double): Double {
            if (a <= NEG_INF * 0.5) return b
            if (b <= NEG_INF * 0.5) return a
            return if (a > b) a + ln1p(exp(b - a)) else b + ln1p(exp(a - b))
        }
    }

    private val sylNextMask = IntArray(26)
    private val sylLogW = FloatArray(676) { 3.0f }
    private val sylIdMap = ShortArray(676) { -1 }
    private val sylUniNorm: FloatArray
    private val sylBigramQ: ByteArray
    val numSyllables: Int
    val syllableBigramNonZeroPairs: Int

    init {
        var count = 0
        forEachChildEdge(0) { ch1, n1 ->
            forEachChildEdge(n1) { ch2, n2 ->
                val ef2 = entryFlags[n2].toInt() and 0xFF
                if ((ef2 and ENTRY_HAS_CODE) != 0 && (ef2 and FLAG_SYLLABLE) != 0) {
                    sylNextMask[ch1] = sylNextMask[ch1] or (1 shl ch2)
                    sylLogW[ch1 * 26 + ch2] = max(2.5f, topLogW[n2])
                    sylIdMap[ch1 * 26 + ch2] = count.toShort()
                    count++
                }
            }
        }
        numSyllables = count

        // 零文件膨胀原地聚合自然码音节二元转移表（仅 ~166 KB ByteArray，用于开放双拼 OOV 自由短语重排）
        if (count > 0) {
            val uniSum = FloatArray(count)
            val biSum = FloatArray(count * count)
            val dfsNid = IntArray(9)
            val dfsEdgeIdx = IntArray(9)
            val dfsEdgeEnd = IntArray(9)
            val pathChar = IntArray(8)
            val sylIds = IntArray(4)

            var depth = 0
            dfsNid[0] = 0
            dfsEdgeIdx[0] = edgeStart[0]
            dfsEdgeEnd[0] = edgeStart[0] + (edgeCount[0].toInt() and 0xFF)

            while (depth >= 0) {
                val ei = dfsEdgeIdx[depth]
                if (ei >= dfsEdgeEnd[depth]) {
                    depth--
                    continue
                }
                dfsEdgeIdx[depth] = ei + 1
                val packed = edges[ei]
                val ch = packed ushr 24
                val child = packed and 0xFFFFFF
                pathChar[depth] = ch
                val nextDepth = depth + 1

                if ((nextDepth == 4 || nextDepth == 6 || nextDepth == 8)) {
                    val ef = entryFlags[child].toInt() and 0xFF
                    if ((ef and ENTRY_HAS_CODE) != 0 && (ef and FLAG_SHORT4) == 0) {
                        val nSyl = nextDepth ushr 1
                        var allValid = true
                        for (s in 0 until nSyl) {
                            val sid = sylIdMap[pathChar[s * 2] * 26 + pathChar[s * 2 + 1]].toInt()
                            if (sid < 0) {
                                allValid = false
                                break
                            }
                            sylIds[s] = sid
                        }
                        if (allValid) {
                            val w = max(0.2f, topLogW[child])
                            for (s in 0 until nSyl) {
                                uniSum[sylIds[s]] += w
                            }
                            for (s in 0 until nSyl - 1) {
                                biSum[sylIds[s] * count + sylIds[s + 1]] += w
                            }
                        }
                    }
                }
                if (nextDepth < 8) {
                    val cStart = edgeStart[child]
                    val cCount = edgeCount[child].toInt() and 0xFF
                    if (cCount > 0) {
                        depth = nextDepth
                        dfsNid[depth] = child
                        dfsEdgeIdx[depth] = cStart
                        dfsEdgeEnd[depth] = cStart + cCount
                    }
                }
            }

            val uNorm = FloatArray(count)
            val uLog = FloatArray(count)
            var maxULog = 1e-6f
            for (i in 0 until count) {
                val lg = ln1p(uniSum[i].toDouble()).toFloat()
                uLog[i] = lg
                if (lg > maxULog) maxULog = lg
            }
            for (i in 0 until count) {
                uNorm[i] = uLog[i] / maxULog
            }
            val uSqrt = FloatArray(count) { i -> max(1.0f, kotlin.math.sqrt(uLog[i] + 1.0f)) }

            var maxBiCond = 1e-6f
            for (a in 0 until count) {
                val baseOff = a * count
                val denom = uSqrt[a]
                for (b in 0 until count) {
                    val v = biSum[baseOff + b]
                    if (v > 0f) {
                        val cond = ln1p(v.toDouble()).toFloat() / denom
                        biSum[baseOff + b] = cond
                        if (cond > maxBiCond) maxBiCond = cond
                    }
                }
            }
            val bq = ByteArray(count * count)
            val invMax = 255.0f / maxBiCond
            var nz = 0
            for (i in biSum.indices) {
                val v = biSum[i]
                if (v > 0f) {
                    val q = (v * invMax + 0.5f).toInt().coerceIn(1, 255)
                    bq[i] = q.toByte()
                    nz++
                }
            }
            sylUniNorm = uNorm
            sylBigramQ = bq
            syllableBigramNonZeroPairs = nz
        } else {
            sylUniNorm = FloatArray(0)
            sylBigramQ = ByteArray(0)
            syllableBigramNonZeroPairs = 0
        }
    }

    /** 开放双拼 OOV 自由短语的音节级一元+二元转移先验分（O(1) 查表，零分配）。 */
    fun syllableBigramBonus(code: String, bigramWeight: Double = 0.65, unigramWeight: Double = 0.20): Double {
        if (numSyllables <= 0 || code.length < 4 || (code.length and 1) != 0) return 0.0
        val nSyl = code.length ushr 1
        var uSum = 0.0
        var bSum = 0.0
        var prevSid = -1
        for (s in 0 until nSyl) {
            val c1 = code[s * 2] - 'a'
            val c2 = code[s * 2 + 1] - 'a'
            if (c1 !in 0..25 || c2 !in 0..25) return 0.0
            val sid = sylIdMap[c1 * 26 + c2].toInt()
            if (sid < 0) return 0.0
            uSum += sylUniNorm[sid].toDouble()
            if (prevSid >= 0) {
                bSum += (sylBigramQ[prevSid * numSyllables + sid].toInt() and 0xFF) / 255.0
            }
            prevSid = sid
        }
        return unigramWeight * (uSum / nSyl) + bigramWeight * (bSum / (nSyl - 1))
    }

    fun isValidTwoCharSyllable(c1: Int, c2: Int): Boolean {
        if (c1 !in 0..25 || c2 !in 0..25) return false
        return ((sylNextMask[c1] ushr c2) and 1) != 0
    }

    /**
     * 原地无装箱降序快速选择：将 [scores] 最大的前 [k] 个索引聚拢到 idx[0 until k]，零对象分配。
     */
    private fun quickSelectTopKDesc(idx: IntArray, scores: DoubleArray, leftInit: Int, rightInit: Int, k: Int) {
        var lo = leftInit
        var hi = rightInit
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            val pivot = scores[idx[mid]]
            var i = lo
            var j = hi
            while (i <= j) {
                while (scores[idx[i]] > pivot) i++
                while (scores[idx[j]] < pivot) j--
                if (i <= j) {
                    val tmp = idx[i]
                    idx[i] = idx[j]
                    idx[j] = tmp
                    i++
                    j--
                }
            }
            if (j >= k - 1) {
                hi = j
            } else if (i <= k - 1) {
                lo = i
            } else {
                break
            }
        }
    }

    private class OpenBeamState(
        var pb: Double,
        var pnb: Double,
        val lastC: Int
    )

    fun findChild(nodeId: Int, charIdx: Int): Int {
        val start = edgeStart[nodeId]
        val count = edgeCount[nodeId].toInt() and 0xFF
        var lo = start
        var hi = start + count - 1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            val packed = edges[mid]
            val c = packed ushr 24
            if (c == charIdx) return packed and 0xFFFFFF
            if (c < charIdx) lo = mid + 1 else hi = mid - 1
        }
        return -1
    }

    fun hasCode(nodeId: Int): Boolean = ((entryFlags[nodeId].toInt() and 0xFF) and ENTRY_HAS_CODE) != 0

    fun nodeTopLogW(nodeId: Int): Float = topLogW[nodeId]

    fun nodeMaxLogW(nodeId: Int): Float = maxLogW[nodeId]

    fun forEachChildEdge(nodeId: Int, action: (charIdx: Int, childNodeId: Int) -> Unit) {
        val start = edgeStart[nodeId]
        val count = edgeCount[nodeId].toInt() and 0xFF
        for (i in 0 until count) {
            val packed = edges[start + i]
            action(packed ushr 24, packed and 0xFFFFFF)
        }
    }

    fun forEachTwoCharFlySyllable(action: (c1: Int, c2: Int) -> Unit) {
        forEachChildEdge(0) { c1, n1 ->
            forEachChildEdge(n1) { c2, n2 ->
                val ef = entryFlags[n2].toInt() and 0xFF
                if ((ef and ENTRY_HAS_CODE) != 0 && (ef and FLAG_FLY) != 0) {
                    action(c1, c2)
                }
            }
        }
    }

    fun lookupPreview(code: String): String? {
        var nid = 0
        for (ch in code) {
            val idx = ch - 'a'
            if (idx !in 0..25) return null
            nid = findChild(nid, idx)
            if (nid < 0) return null
        }
        val ef = entryFlags[nid].toInt() and 0xFF
        if ((ef and ENTRY_HAS_CODE) == 0) return null
        return decodePreview(nid, code)
    }

    fun lookupTopLogW(code: String): Double {
        var nid = 0
        for (ch in code) {
            val idx = ch - 'a'
            if (idx !in 0..25) return Double.NaN
            nid = findChild(nid, idx)
            if (nid < 0) return Double.NaN
        }
        val ef = entryFlags[nid].toInt() and 0xFF
        if ((ef and ENTRY_HAS_CODE) == 0) return Double.NaN
        return topLogW[nid].toDouble()
    }

    private fun decodePreview(nid: Int, fallback: String): String {
        val pl = previewLen[nid].toInt() and 0xFFFF
        if (pl <= 0) return fallback
        val po = previewOff[nid]
        return String(strPool, po, pl, Charsets.UTF_8)
    }

    /**
     * 开放自然码双拼音节 CTC 束搜索（4~8 键偶数长度合法双拼音节自由首尾拼接），1:1 对齐 Python 版。
     */
    private fun decodeOpenSyllables(
        logEmissions: FloatArray,
        seqLen: Int,
        vocabSize: Int,
        beamWidth: Int = 32,
        maxLen: Int = 8,
        topKCharsPerStep: Int = 8
    ): List<Pair<String, Double>> {
        if (numSyllables <= 0) return emptyList()
        val blankIdx = vocabSize - 1
        var beams = HashMap<String, OpenBeamState>(beamWidth * 2)
        beams[""] = OpenBeamState(0.0, NEG_INF, -1)

        val order = IntArray(26)
        val activeCharIdx = IntArray(26)
        val activeCharLp = DoubleArray(26)

        for (t in 0 until seqLen) {
            val frameOff = t * vocabSize
            val lpBlank = logEmissions[frameOff + blankIdx].toDouble()

            if (lpBlank > -0.015) {
                for (st in beams.values) {
                    val pTot = logAddExp(st.pb, st.pnb)
                    st.pb = pTot + lpBlank
                    st.pnb = NEG_INF
                }
                continue
            }

            for (c in 0 until 26) order[c] = c
            for (i in 1 until 26) {
                val cur = order[i]
                val curScore = logEmissions[frameOff + cur]
                var j = i - 1
                while (j >= 0 && logEmissions[frameOff + order[j]] < curScore) {
                    order[j + 1] = order[j]
                    j--
                }
                order[j + 1] = cur
            }
            val kLim = min(topKCharsPerStep, 26)
            val maxL = logEmissions[frameOff + order[0]].toDouble()
            var nActive = 0
            for (i in 0 until kLim) {
                val c = order[i]
                val lp = logEmissions[frameOff + c].toDouble()
                if (lp >= maxL - 9.0) {
                    activeCharIdx[nActive] = c
                    activeCharLp[nActive] = lp
                    nActive++
                }
            }

            val nextBeams = HashMap<String, OpenBeamState>(beams.size * 3 + 16)

            fun addOpen(codeKey: String, isBlank: Boolean, v: Double, lastC: Int) {
                val st = nextBeams[codeKey]
                if (st == null) {
                    nextBeams[codeKey] = if (isBlank) {
                        OpenBeamState(v, NEG_INF, lastC)
                    } else {
                        OpenBeamState(NEG_INF, v, lastC)
                    }
                } else {
                    if (isBlank) {
                        st.pb = logAddExp(st.pb, v)
                    } else {
                        st.pnb = logAddExp(st.pnb, v)
                    }
                }
            }

            for ((codeStr, st) in beams) {
                val pb = st.pb
                val pnb = st.pnb
                val lastC = st.lastC
                val pTotal = logAddExp(pb, pnb)

                addOpen(codeStr, true, pTotal + lpBlank, lastC)
                if (lastC >= 0 && pnb > NEG_INF * 0.5) {
                    val lpSame = logEmissions[frameOff + lastC].toDouble()
                    addOpen(codeStr, false, pnb + lpSame, lastC)
                }

                val clen = codeStr.length
                if (clen >= maxLen) continue
                if ((clen and 1) == 0) {
                    for (ai in 0 until nActive) {
                        val cIdx = activeCharIdx[ai]
                        if (sylNextMask[cIdx] == 0) continue
                        val lpC = activeCharLp[ai]
                        val nk = codeStr + LETTERS[cIdx]
                        if (cIdx == lastC) {
                            if (pb > NEG_INF * 0.5) addOpen(nk, false, pb + lpC, cIdx)
                        } else {
                            addOpen(nk, false, pTotal + lpC, cIdx)
                        }
                    }
                } else {
                    val prevC = codeStr[clen - 1] - 'a'
                    val mask = sylNextMask[prevC]
                    for (ai in 0 until nActive) {
                        val cIdx = activeCharIdx[ai]
                        if (((mask ushr cIdx) and 1) == 0) continue
                        val lpC = activeCharLp[ai]
                        val nk = codeStr + LETTERS[cIdx]
                        if (cIdx == lastC) {
                            if (pb > NEG_INF * 0.5) addOpen(nk, false, pb + lpC, cIdx)
                        } else {
                            addOpen(nk, false, pTotal + lpC, cIdx)
                        }
                    }
                }
            }

            if (nextBeams.size > beamWidth) {
                val scored = ArrayList<Pair<Double, Map.Entry<String, OpenBeamState>>>(nextBeams.size)
                for (entry in nextBeams.entries) {
                    scored.add(logAddExp(entry.value.pb, entry.value.pnb) to entry)
                }
                scored.sortByDescending { it.first }
                val pruned = HashMap<String, OpenBeamState>(beamWidth * 2)
                for (i in 0 until beamWidth) {
                    val e = scored[i].second
                    pruned[e.key] = e.value
                }
                beams = pruned
            } else {
                beams = nextBeams
            }
        }

        val out = ArrayList<Pair<String, Double>>(16)
        for ((codeStr, st) in beams) {
            val clen = codeStr.length
            if (clen >= 4 && (clen and 1) == 0) {
                val sc = logAddExp(st.pb, st.pnb)
                if (sc > NEG_INF * 0.5) {
                    out.add(codeStr to sc)
                }
            }
        }
        out.sortByDescending { it.second + syllableBigramBonus(it.first) }
        return if (out.size > 6) out.subList(0, 6) else out
    }

    /**
     * 离线英文门控无词典自由拼写副轨（Open English Free-Swipe）：
     * 轻量 26 字母 CTC Beam Search（beamWidth=14），用于接住词表外的新词、专有名词与变量名（如 myvar / cin）。
     */
    private fun decodeOpenEnglishBeam(
        logEmissions: FloatArray,
        seqLen: Int,
        vocabSize: Int,
        beamWidth: Int = 14,
        topKCharsPerStep: Int = 5
    ): List<Pair<String, Double>> {
        val blankIdx = vocabSize - 1
        var beams = HashMap<String, OpenBeamState>(beamWidth * 2)
        beams[""] = OpenBeamState(0.0, NEG_INF, -1)

        val order = IntArray(26)
        val activeCharIdx = IntArray(26)
        val activeCharLp = DoubleArray(26)

        for (t in 0 until seqLen) {
            val frameOff = t * vocabSize
            val lpBlank = logEmissions[frameOff + blankIdx].toDouble()
            if (lpBlank > -0.015) {
                for (st in beams.values) {
                    val pTotal = logAddExp(st.pb, st.pnb)
                    st.pb = pTotal + lpBlank
                    st.pnb = NEG_INF
                }
                continue
            }

            for (c in 0 until 26) order[c] = c
            for (i in 1 until 26) {
                val cur = order[i]
                val curScore = logEmissions[frameOff + cur]
                var j = i - 1
                while (j >= 0 && logEmissions[frameOff + order[j]] < curScore) {
                    order[j + 1] = order[j]
                    j--
                }
                order[j + 1] = cur
            }
            val kLim = min(topKCharsPerStep, 26)
            val maxL = logEmissions[frameOff + order[0]].toDouble()
            var nActive = 0
            for (i in 0 until kLim) {
                val c = order[i]
                val lp = logEmissions[frameOff + c].toDouble()
                if (lp >= maxL - 7.5) {
                    activeCharIdx[nActive] = c
                    activeCharLp[nActive] = lp
                    nActive++
                }
            }

            val nextBeams = HashMap<String, OpenBeamState>(beams.size * 3 + 16)
            fun addState(codeStr: String, isBlank: Boolean, v: Double, lastC: Int) {
                val st = nextBeams[codeStr]
                if (st == null) {
                    nextBeams[codeStr] = if (isBlank) {
                        OpenBeamState(v, NEG_INF, lastC)
                    } else {
                        OpenBeamState(NEG_INF, v, lastC)
                    }
                } else {
                    if (isBlank) st.pb = logAddExp(st.pb, v) else st.pnb = logAddExp(st.pnb, v)
                }
            }

            for ((codeStr, st) in beams) {
                val pb = st.pb
                val pnb = st.pnb
                val lastC = st.lastC
                val pTotal = logAddExp(pb, pnb)
                val clen = codeStr.length

                addState(codeStr, true, pTotal + lpBlank, lastC)
                if (lastC >= 0 && pnb > NEG_INF * 0.5) {
                    addState(codeStr, false, pnb + logEmissions[frameOff + lastC].toDouble(), lastC)
                }
                if (clen >= 16) continue
                for (ai in 0 until nActive) {
                    val cIdx = activeCharIdx[ai]
                    val lpC = activeCharLp[ai]
                    if (cIdx == lastC) {
                        // 禁止三连同字母乱码（如 eee / zzz）
                        if (pb > NEG_INF * 0.5 && !(clen >= 2 && codeStr[clen - 2] == LETTERS[cIdx])) {
                            addState(codeStr + LETTERS[cIdx], false, pb + lpC, cIdx)
                        }
                    } else {
                        addState(codeStr + LETTERS[cIdx], false, pTotal + lpC, cIdx)
                    }
                }
            }

            if (nextBeams.size > beamWidth) {
                val scored = ArrayList<Pair<Double, Map.Entry<String, OpenBeamState>>>(nextBeams.size)
                for (entry in nextBeams.entries) {
                    scored.add(logAddExp(entry.value.pb, entry.value.pnb) to entry)
                }
                scored.sortByDescending { it.first }
                val pruned = HashMap<String, OpenBeamState>(beamWidth * 2)
                for (i in 0 until beamWidth) {
                    val e = scored[i].second
                    pruned[e.key] = e.value
                }
                beams = pruned
            } else {
                beams = nextBeams
            }
        }

        val out = ArrayList<Pair<String, Double>>(8)
        for ((codeStr, st) in beams) {
            if (codeStr.length >= 3) {
                val sc = logAddExp(st.pb, st.pnb)
                if (sc > NEG_INF * 0.5) out.add(codeStr to sc)
            }
        }
        out.sortByDescending { it.second }
        return if (out.size > 4) out.subList(0, 4) else out
    }

    /**
     * 对 [seqLen * vocabSize] 行主序对数发射概率执行 Trie 掩码 CTC Beam Search + 2D 畸变场软重排 + 双轨门控开放双拼/开放英文。
     */
    fun decode(
        logEmissions: FloatArray,
        seqLen: Int = 64,
        vocabSize: Int = 27,
        startX: Double = Double.NaN,
        startY: Double = Double.NaN,
        endX: Double = Double.NaN,
        endY: Double = Double.NaN,
        keyCenters: DoubleArray? = null,
        beamWidth: Int = 80,
        topK: Int = 6,
        freqWeight: Double = 0.85,
        fixedBonus: Double = 0.05,
        charAuxPenalty: Double = 0.35,
        short4Penalty: Double = 0.35,
        endpointWeight: Double = 0.35,
        topKCharsPerStep: Int = 10,
        straightness: Double = Double.NaN,
        enableOpenSyllable: Boolean = true,
        openOovOffset: Double = -0.5,
        openTop1CtcMargin: Double = 1.5,
        personalLexicon: MoranPersonalLexicon? = null,
        extraThumbWx: DoubleArray? = null,
        extraThumbWy: DoubleArray? = null,
        enableOpenEnglish: Boolean = false,
        doubleLetterPenalty: Double = Double.NaN,
        sameFrameDoublePenalty: Double = Double.NaN
    ): List<MoranSwipeCandidate> {
        val blankIdx = vocabSize - 1
        val maxCodeLen = 20
        val effBeam = max(beamWidth, 1)
        val allowSoftDouble = !doubleLetterPenalty.isNaN()
        val allowSameFrameDouble = !sameFrameDoublePenalty.isNaN()
        val branchMult = if (allowSameFrameDouble) 2 else 1
        val maxNext = max(effBeam * (min(topKCharsPerStep, 26) * branchMult + 2) + 32, 256)
        var htCap = 256
        while (htCap < maxNext * 2) htCap = htCap shl 1
        val htMask = htCap - 1

        // 零 GC 扁平原始数组双缓冲束搜索槽位（64 帧循环内 0 HashMap、0 装箱、0 字符串拼接）
        val curNid = IntArray(effBeam)
        val curPb = DoubleArray(effBeam)
        val curPnb = DoubleArray(effBeam)
        val curLastC = IntArray(effBeam)
        val curLen = IntArray(effBeam)
        val curChars = ByteArray(effBeam * maxCodeLen)
        var curCount = 1
        curNid[0] = 0
        curPb[0] = 0.0
        curPnb[0] = NEG_INF
        curLastC[0] = -1
        curLen[0] = 0

        val nxtNid = IntArray(maxNext)
        val nxtPb = DoubleArray(maxNext)
        val nxtPnb = DoubleArray(maxNext)
        val nxtLastC = IntArray(maxNext)
        val nxtLen = IntArray(maxNext)
        val nxtChars = ByteArray(maxNext * maxCodeLen)
        val nxtHashPos = IntArray(maxNext)

        val htKey = IntArray(htCap) { -1 }
        val htVal = IntArray(htCap)
        val pruneScores = DoubleArray(maxNext)
        val pruneIdx = IntArray(maxNext)

        val order = IntArray(26)
        val activeCharIdx = IntArray(26)
        val activeCharLp = DoubleArray(26)

        for (t in 0 until seqLen) {
            val frameOff = t * vocabSize
            val lpBlank = logEmissions[frameOff + blankIdx].toDouble()

            // 高置信度 CTC 空白帧原地快路径（P(blank) > 98.5%）：零分配跳过排序与 Trie 边查找
            if (lpBlank > -0.015) {
                for (i in 0 until curCount) {
                    val pTotal = logAddExp(curPb[i], curPnb[i])
                    curPb[i] = pTotal + lpBlank
                    curPnb[i] = NEG_INF
                }
                continue
            }

            // 按当前帧得分降序选 topKCharsPerStep（局部插入排序，对 26 元素零分配最快）
            for (c in 0 until 26) order[c] = c
            for (i in 1 until 26) {
                val cur = order[i]
                val curScore = logEmissions[frameOff + cur]
                var j = i - 1
                while (j >= 0 && logEmissions[frameOff + order[j]] < curScore) {
                    order[j + 1] = order[j]
                    j--
                }
                order[j + 1] = cur
            }
            val kLim = min(topKCharsPerStep, 26)
            val maxL = logEmissions[frameOff + order[0]].toDouble()
            var nActive = 0
            for (i in 0 until kLim) {
                val c = order[i]
                val lp = logEmissions[frameOff + c].toDouble()
                if (lp >= maxL - 10.0) {
                    activeCharIdx[nActive] = c
                    activeCharLp[nActive] = lp
                    nActive++
                }
            }

            var nxtCount = 0

            fun addState(
                nid: Int,
                isBlank: Boolean,
                v: Double,
                lastC: Int,
                srcSlot: Int,
                appendCharIdx: Int,
                appendCharIdx2: Int = -1
            ) {
                var pos = ((nid * -1640531527) xor (nid ushr 16)) and htMask
                while (true) {
                    val k = htKey[pos]
                    if (k == nid) {
                        val slot = htVal[pos]
                        if (isBlank) {
                            nxtPb[slot] = logAddExp(nxtPb[slot], v)
                        } else {
                            nxtPnb[slot] = logAddExp(nxtPnb[slot], v)
                        }
                        return
                    }
                    if (k == -1) {
                        if (nxtCount >= maxNext) return
                        val slot = nxtCount++
                        htKey[pos] = nid
                        htVal[pos] = slot
                        nxtHashPos[slot] = pos
                        nxtNid[slot] = nid
                        if (isBlank) {
                            nxtPb[slot] = v
                            nxtPnb[slot] = NEG_INF
                        } else {
                            nxtPb[slot] = NEG_INF
                            nxtPnb[slot] = v
                        }
                        nxtLastC[slot] = lastC
                        val srcLen = curLen[srcSlot]
                        val srcOff = srcSlot * maxCodeLen
                        val dstOff = slot * maxCodeLen
                        if (srcLen > 0) {
                            System.arraycopy(curChars, srcOff, nxtChars, dstOff, srcLen)
                        }
                        var outLen = srcLen
                        if (appendCharIdx >= 0 && outLen < maxCodeLen) {
                            nxtChars[dstOff + outLen] = ('a'.code + appendCharIdx).toByte()
                            outLen++
                        }
                        if (appendCharIdx2 >= 0 && outLen < maxCodeLen) {
                            nxtChars[dstOff + outLen] = ('a'.code + appendCharIdx2).toByte()
                            outLen++
                        }
                        nxtLen[slot] = outLen
                        return
                    }
                    pos = (pos + 1) and htMask
                }
            }

            for (i in 0 until curCount) {
                val nid = curNid[i]
                val pb = curPb[i]
                val pnb = curPnb[i]
                val lastC = curLastC[i]
                val pTotal = logAddExp(pb, pnb)

                // 1) blank
                addState(nid, true, pTotal + lpBlank, lastC, i, -1)

                // 2) repeat last non-blank
                if (lastC >= 0 && pnb > NEG_INF * 0.5) {
                    val lpSame = logEmissions[frameOff + lastC].toDouble()
                    addState(nid, false, pnb + lpSame, lastC, i, -1)
                }

                // 3) advance Trie edge
                if ((edgeCount[nid].toInt() and 0xFF) == 0) continue
                for (ai in 0 until nActive) {
                    val cIdx = activeCharIdx[ai]
                    val child = findChild(nid, cIdx)
                    if (child < 0) continue
                    val lpC = activeCharLp[ai]
                    if (cIdx == lastC) {
                        if (pb > NEG_INF * 0.5) {
                            addState(child, false, pb + lpC, cIdx, i, cIdx)
                        }
                        // 英文双字母轻代价无 blank 跃迁：专治不画圈直滑双字母词（call / good / cool / sleep）
                        if (allowSoftDouble && pnb > NEG_INF * 0.5) {
                            addState(child, false, pnb + lpC - doubleLetterPenalty, cIdx, i, cIdx)
                        }
                    } else {
                        addState(child, false, pTotal + lpC, cIdx, i, cIdx)
                        // 同帧单步叠字展开：覆盖仅亮 1 帧的直穿双字母词（good / cool / book / sleep / call）
                        if (allowSameFrameDouble) {
                            val child2 = findChild(child, cIdx)
                            if (child2 >= 0) {
                                addState(child2, false, pTotal + lpC - sameFrameDoublePenalty, cIdx, i, cIdx, cIdx)
                            }
                        }
                    }
                }
            }

            if (nxtCount <= effBeam) {
                curCount = nxtCount
                for (i in 0 until nxtCount) {
                    curNid[i] = nxtNid[i]
                    curPb[i] = nxtPb[i]
                    curPnb[i] = nxtPnb[i]
                    curLastC[i] = nxtLastC[i]
                    val ln = nxtLen[i]
                    curLen[i] = ln
                    if (ln > 0) {
                        System.arraycopy(nxtChars, i * maxCodeLen, curChars, i * maxCodeLen, ln)
                    }
                }
            } else {
                for (i in 0 until nxtCount) {
                    val ctcP = logAddExp(nxtPb[i], nxtPnb[i])
                    pruneScores[i] = ctcP + 0.25 * freqWeight * maxLogW[nxtNid[i]].toDouble()
                    pruneIdx[i] = i
                }
                // 原地无装箱局部降序快排，选出得分最高的 effBeam 个槽位
                quickSelectTopKDesc(pruneIdx, pruneScores, 0, nxtCount - 1, effBeam)
                curCount = effBeam
                for (i in 0 until effBeam) {
                    val src = pruneIdx[i]
                    curNid[i] = nxtNid[src]
                    curPb[i] = nxtPb[src]
                    curPnb[i] = nxtPnb[src]
                    curLastC[i] = nxtLastC[src]
                    val ln = nxtLen[src]
                    curLen[i] = ln
                    if (ln > 0) {
                        System.arraycopy(nxtChars, src * maxCodeLen, curChars, i * maxCodeLen, ln)
                    }
                }
            }

            // O(nxtCount) 极速清空开放寻址哈希表
            for (i in 0 until nxtCount) {
                htKey[nxtHashPos[i]] = -1
            }
        }

        val cands = ArrayList<MoranSwipeCandidate>(32)
        for (i in 0 until curCount) {
            val nid = curNid[i]
            val ef = entryFlags[nid].toInt() and 0xFF
            val ln = curLen[i]
            if ((ef and ENTRY_HAS_CODE) == 0 || ln <= 0) continue
            val ctcScore = logAddExp(curPb[i], curPnb[i])
            if (ctcScore <= NEG_INF * 0.5) continue
            val code = String(curChars, i * maxCodeLen, ln, Charsets.US_ASCII)
            val flags = ef and 0x7F
            val fBonus = if ((flags and FLAG_FIXED) != 0) fixedBonus else 0.0
            val auxPen = if ((flags and FLAG_CHAR_AUX) != 0 && (flags and FLAG_FIXED) == 0) charAuxPenalty else 0.0
            val s4Pen = if ((flags and FLAG_SHORT4) != 0) short4Penalty else 0.0
            val pBonus = personalLexicon?.scoreBonus(code) ?: 0.0
            val score = ctcScore + freqWeight * topLogW[nid].toDouble() + fBonus - auxPen - s4Pen + pBonus
            cands.add(
                MoranSwipeCandidate(
                    code = code,
                    preview = decodePreview(nid, code),
                    score = score,
                    ctcScore = ctcScore,
                    flags = flags
                )
            )
        }

        cands.sortByDescending { it.score }
        val poolLimit = min(cands.size, max(topK, 16))
        val pool = cands.subList(0, poolLimit)

        val reranked = if (
            endpointWeight > 0.0 &&
            !startX.isNaN() && !startY.isNaN() && !endX.isNaN() && !endY.isNaN() &&
            keyCenters != null && keyCenters.size >= 52 && pool.isNotEmpty()
        ) {
            val wx0 = thumbWx[0] + (extraThumbWx?.getOrNull(0) ?: 0.0)
            val wx1 = thumbWx[1] + (extraThumbWx?.getOrNull(1) ?: 0.0)
            val wx2 = thumbWx[2] + (extraThumbWx?.getOrNull(2) ?: 0.0)
            val wy0 = thumbWy[0] + (extraThumbWy?.getOrNull(0) ?: 0.0)
            val wy1 = thumbWy[1] + (extraThumbWy?.getOrNull(1) ?: 0.0)
            val wy2 = thumbWy[2] + (extraThumbWy?.getOrNull(2) ?: 0.0)
            pool.map { c ->
                val i0 = c.code[0] - 'a'
                val i1 = c.code[c.code.length - 1] - 'a'
                val c0x = keyCenters[i0 * 2]; val c0y = keyCenters[i0 * 2 + 1]
                val c1x = keyCenters[i1 * 2]; val c1y = keyCenters[i1 * 2 + 1]
                val p0x = c0x + (wx0 + wx1 * c0x + wx2 * c0y)
                val p0y = c0y + (wy0 + wy1 * c0x + wy2 * c0y)
                val p1x = c1x + (wx0 + wx1 * c1x + wx2 * c1y)
                val p1y = c1y + (wy0 + wy1 * c1x + wy2 * c1y)
                val d0 = hypot((startX - p0x) / 0.09, (startY - p0y) / 0.17)
                val d1 = hypot((endX - p1x) / 0.09, (endY - p1y) / 0.17)
                c.copy(score = c.score - endpointWeight * (d0 + d1))
            }.sortedByDescending { it.score }
        } else {
            pool
        }

        val mergedList = reranked.toMutableList()
        if (enableOpenSyllable && numSyllables > 0) {
            val openRaw = decodeOpenSyllables(logEmissions, seqLen, vocabSize)
            if (openRaw.isNotEmpty()) {
                val existingCodes = HashSet<String>(mergedList.size * 2)
                for (c in mergedList) existingCodes.add(c.code)
                var treeBestCtc = -99.0
                val top3Lim = min(3, mergedList.size)
                for (i in 0 until top3Lim) {
                    if (mergedList[i].ctcScore > treeBestCtc) {
                        treeBestCtc = mergedList[i].ctcScore
                    }
                }
                val top1Score = if (mergedList.isNotEmpty()) mergedList[0].score else -99.0
                val hasEp = endpointWeight > 0.0 &&
                    !startX.isNaN() && !startY.isNaN() && !endX.isNaN() && !endY.isNaN() &&
                    keyCenters != null && keyCenters.size >= 52
                val wx0 = thumbWx[0] + (extraThumbWx?.getOrNull(0) ?: 0.0)
                val wx1 = thumbWx[1] + (extraThumbWx?.getOrNull(1) ?: 0.0)
                val wx2 = thumbWx[2] + (extraThumbWx?.getOrNull(2) ?: 0.0)
                val wy0 = thumbWy[0] + (extraThumbWy?.getOrNull(0) ?: 0.0)
                val wy1 = thumbWy[1] + (extraThumbWy?.getOrNull(1) ?: 0.0)
                val wy2 = thumbWy[2] + (extraThumbWy?.getOrNull(2) ?: 0.0)

                var openTop1Cand: MoranSwipeCandidate? = null
                var openAltCand: MoranSwipeCandidate? = null

                for ((ocode, octc) in openRaw) {
                    if (ocode in existingCodes) continue
                    val nSyl = ocode.length / 2
                    var swSum = 0.0
                    for (i in 0 until ocode.length step 2) {
                        val c1 = ocode[i] - 'a'
                        val c2 = ocode[i + 1] - 'a'
                        swSum += sylLogW[c1 * 26 + c2].toDouble()
                    }
                    val avgSw = swSum / nSyl
                    val lenPen = 0.25 * (nSyl - 2)
                    val epPen = if (hasEp) {
                        val kc = keyCenters!!
                        val i0 = ocode[0] - 'a'
                        val i1 = ocode[ocode.length - 1] - 'a'
                        val c0x = kc[i0 * 2]; val c0y = kc[i0 * 2 + 1]
                        val c1x = kc[i1 * 2]; val c1y = kc[i1 * 2 + 1]
                        val p0x = c0x + (wx0 + wx1 * c0x + wx2 * c0y)
                        val p0y = c0y + (wy0 + wy1 * c0x + wy2 * c0y)
                        val p1x = c1x + (wx0 + wx1 * c1x + wx2 * c1y)
                        val p1y = c1y + (wy0 + wy1 * c1x + wy2 * c1y)
                        val d0 = hypot((startX - p0x) / 0.09, (startY - p0y) / 0.17)
                        val d1 = hypot((endX - p1x) / 0.09, (endY - p1y) / 0.17)
                        endpointWeight * (d0 + d1)
                    } else {
                        0.0
                    }
                    val knownUserOov = personalLexicon?.isKnownOovWord(ocode) == true
                    val pBonus = personalLexicon?.scoreBonus(ocode) ?: 0.0
                    val effOffset = if (knownUserOov) 0.25 else openOovOffset
                    val effMargin = if (knownUserOov) 0.35 else openTop1CtcMargin
                    val sylBiBonus = syllableBigramBonus(ocode)
                    val rawScore = octc + effOffset + pBonus + sylBiBonus + 0.15 * (avgSw - 5.0) - lenPen - epPen
                    val canBeatTop1 = octc >= treeBestCtc + effMargin
                    val finalScore = if (canBeatTop1) rawScore else min(rawScore, top1Score - 0.05)
                    val item = MoranSwipeCandidate(
                        code = ocode,
                        preview = ocode,
                        score = finalScore,
                        ctcScore = octc,
                        flags = FLAG_SYLLABLE
                    )
                    if (canBeatTop1 && finalScore > top1Score) {
                        val prevTop = openTop1Cand
                        val curAlt = openAltCand
                        if (prevTop == null || finalScore > prevTop.score) {
                            if (prevTop != null && (curAlt == null || prevTop.score > curAlt.score)) {
                                openAltCand = prevTop
                            }
                            openTop1Cand = item
                        } else if (curAlt == null || finalScore > curAlt.score) {
                            openAltCand = item
                        }
                    } else {
                        val curAlt = openAltCand
                        if (curAlt == null || finalScore > curAlt.score) {
                            openAltCand = item
                        }
                    }
                }

                val bestOpenTop1 = openTop1Cand
                val bestOpenAlt = openAltCand
                if (bestOpenTop1 != null) {
                    mergedList.add(bestOpenTop1)
                }
                if (bestOpenAlt != null && (bestOpenTop1 == null || bestOpenAlt.code != bestOpenTop1.code)) {
                    mergedList.add(bestOpenAlt)
                }
                mergedList.sortByDescending { it.score }
            }
        }

        val topList = mergedList.take(topK).toMutableList()
        // 门控英文开放自由拼写副轨：词表外新词/变量名在词典崩溃时直出 Top-1，或高置信挂入顶栏末尾备选位
        if (enableOpenEnglish && numSyllables == 0) {
            val openEn = decodeOpenEnglishBeam(logEmissions, seqLen, vocabSize)
            if (openEn.isNotEmpty()) {
                val hasGeo = !startX.isNaN() && !startY.isNaN() && !endX.isNaN() && !endY.isNaN() &&
                    keyCenters != null && keyCenters.size >= 52
                val wx0 = thumbWx[0] + (extraThumbWx?.getOrNull(0) ?: 0.0)
                val wx1 = thumbWx[1] + (extraThumbWx?.getOrNull(1) ?: 0.0)
                val wx2 = thumbWx[2] + (extraThumbWx?.getOrNull(2) ?: 0.0)
                val wy0 = thumbWy[0] + (extraThumbWy?.getOrNull(0) ?: 0.0)
                val wy1 = thumbWy[1] + (extraThumbWy?.getOrNull(1) ?: 0.0)
                val wy2 = thumbWy[2] + (extraThumbWy?.getOrNull(2) ?: 0.0)
                val existingLower = HashSet<String>(topList.size * 2).apply {
                    for (c in topList) {
                        add(c.code.lowercase())
                        add(c.preview.lowercase())
                    }
                }
                val dictTop = topList.firstOrNull()
                val dictBestCtc = dictTop?.ctcScore ?: -999.0
                val dictTopScore = dictTop?.score ?: -999.0

                for ((freeWord, freeCtc) in openEn) {
                    if (freeWord in existingLower) continue
                    val epPen = if (hasGeo) {
                        val i0 = freeWord[0] - 'a'
                        val i1 = freeWord[freeWord.length - 1] - 'a'
                        val k0x = keyCenters[i0 * 2]
                        val k0y = keyCenters[i0 * 2 + 1]
                        val k1x = keyCenters[i1 * 2]
                        val k1y = keyCenters[i1 * 2 + 1]
                        val p0x = k0x + (wx0 + wx1 * k0x + wx2 * k0y)
                        val p0y = k0y + (wy0 + wy1 * k0x + wy2 * k0y)
                        val p1x = k1x + (wx0 + wx1 * k1x + wx2 * k1y)
                        val p1y = k1y + (wy0 + wy1 * k1x + wy2 * k1y)
                        val d0 = hypot((startX - p0x) / 0.09, (startY - p0y) / 0.17)
                        val d1 = hypot((endX - p1x) / 0.09, (endY - p1y) / 0.17)
                        endpointWeight * (d0 + d1)
                    } else {
                        0.0
                    }
                    val freeScore = freeCtc - epPen
                    val strongBeat = dictTop == null || (
                        dictTopScore < -7.5 && freeScore >= dictBestCtc + 3.0 && freeCtc > -2.5
                    )
                    val altQualified = !strongBeat && topK >= 2 &&
                        freeCtc > -1.35 && freeScore >= dictBestCtc + 0.85

                    if (strongBeat) {
                        val item = MoranSwipeCandidate(
                            code = freeWord,
                            preview = freeWord,
                            score = max(freeScore, dictTopScore + 0.05),
                            ctcScore = freeCtc,
                            flags = FLAG_SYLLABLE
                        )
                        topList.add(0, item)
                        if (topList.size > topK) topList.removeAt(topList.size - 1)
                        break
                    } else if (altQualified) {
                        val item = MoranSwipeCandidate(
                            code = freeWord,
                            preview = freeWord,
                            score = topList.last().score - 0.01,
                            ctcScore = freeCtc,
                            flags = FLAG_SYLLABLE
                        )
                        val insertAt = min(3, topList.size)
                        if (insertAt < topList.size) {
                            topList[insertAt] = item
                        } else {
                            topList.add(item)
                        }
                        if (topList.size > topK) topList.removeAt(topList.size - 1)
                        break
                    }
                }
            }
        }
        // M4-B: 同排极直共线轨迹紫边补位（仅限中文魔然音节树，避免英文树误插 4 字母词）
        if (
            numSyllables > 0 &&
            topList.size >= 2 &&
            !straightness.isNaN() && straightness > 0.96 &&
            !startX.isNaN() && !startY.isNaN() && !endX.isNaN() && !endY.isNaN() &&
            keyCenters != null && keyCenters.size >= 52 &&
            kotlin.math.abs(endY - startY) < 0.14 &&
            kotlin.math.abs(endX - startX) > 0.28
        ) {
            appendCollinear4Alt(topList, startX, startY, endX, endY, keyCenters, topK)
        }
        return topList
    }

    private fun appendCollinear4Alt(
        topList: MutableList<MoranSwipeCandidate>,
        startX: Double,
        startY: Double,
        endX: Double,
        endY: Double,
        keyCenters: DoubleArray,
        topK: Int
    ) {
        val leftToRight = endX > startX
        val minX = min(startX, endX) - 0.06
        val maxX = max(startX, endX) + 0.06
        val midY = (startY + endY) * 0.5
        val existing = HashSet<String>(topList.size).apply { for (c in topList) add(c.code) }

        // 找起终点对应的最接近键（经拇指畸变场补偿）
        val wx0 = thumbWx[0]; val wx1 = thumbWx[1]; val wx2 = thumbWx[2]
        val wy0 = thumbWy[0]; val wy1 = thumbWy[1]; val wy2 = thumbWy[2]
        var startKey = -1; var bestS = Double.POSITIVE_INFINITY
        var endKey = -1; var bestE = Double.POSITIVE_INFINITY
        for (k in 0 until 26) {
            val cx = keyCenters[k * 2]; val cy = keyCenters[k * 2 + 1]
            val px = cx + (wx0 + wx1 * cx + wx2 * cy)
            val py = cy + (wy0 + wy1 * cx + wy2 * cy)
            val ds = hypot((startX - px) / 0.09, (startY - py) / 0.17)
            val de = hypot((endX - px) / 0.09, (endY - py) / 0.17)
            if (ds < bestS) { bestS = ds; startKey = k }
            if (de < bestE) { bestE = de; endKey = k }
        }
        if (startKey < 0 || endKey < 0 || startKey == endKey || bestS > 1.35 || bestE > 1.35) return
        val n1 = findChild(0, startKey)
        if (n1 < 0) return

        // 在 Trie 中扫描 startKey -> m1 -> m2 -> endKey 同排单调经过的最高频 4 码词
        var bestNid = -1
        var bestCode = ""
        var bestLogW = 3.2f
        val sxKey = keyCenters[startKey * 2]
        val exKey = keyCenters[endKey * 2]
        forEachChildEdge(n1) { m1, n2 ->
            val x1 = keyCenters[m1 * 2]; val y1 = keyCenters[m1 * 2 + 1]
            if (kotlin.math.abs(y1 - midY) > 0.20 || x1 < minX || x1 > maxX) return@forEachChildEdge
            if (if (leftToRight) x1 < sxKey - 0.02 else x1 > sxKey + 0.02) return@forEachChildEdge
            forEachChildEdge(n2) { m2, n3 ->
                val x2 = keyCenters[m2 * 2]; val y2 = keyCenters[m2 * 2 + 1]
                if (kotlin.math.abs(y2 - midY) > 0.20 || x2 < minX || x2 > maxX) return@forEachChildEdge
                if (if (leftToRight) (x2 < x1 - 0.02 || x2 > exKey + 0.02) else (x2 > x1 + 0.02 || x2 < exKey - 0.02)) {
                    return@forEachChildEdge
                }
                val n4 = findChild(n3, endKey)
                if (n4 >= 0 && hasCode(n4) && topLogW[n4] > bestLogW) {
                    val code = charArrayOf(
                        ('a' + startKey), ('a' + m1), ('a' + m2), ('a' + endKey)
                    ).concatToString()
                    if (code !in existing) {
                        bestLogW = topLogW[n4]
                        bestNid = n4
                        bestCode = code
                    }
                }
            }
        }
        if (bestNid < 0) return

        val altCand = MoranSwipeCandidate(
            code = bestCode,
            preview = decodePreview(bestNid, bestCode),
            score = topList.last().score - 0.01,
            ctcScore = topList.last().ctcScore,
            flags = (entryFlags[bestNid].toInt() and 0x7F)
        )
        // 插入到第 3 位（Top-3 紫边胶囊可见，绝不取代 Top-1）
        val insertAt = min(2, topList.size)
        topList.add(insertAt, altCand)
        if (topList.size > topK) {
            topList.removeAt(topList.size - 1)
        }
    }
}
