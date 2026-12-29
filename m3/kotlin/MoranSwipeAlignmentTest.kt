/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — Python vs Kotlin 比特级特征对齐 + 二进制 Trie 探针 + 状态机单测
 */
package org.fcitx.fcitx5.android.input.moran

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.double
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class MoranSwipeAlignmentTest {

    private fun resolveM3File(relPath: String): File {
        val candidates = buildList {
            System.getenv("MORAN_SWIPE_ROOT")?.takeIf { it.isNotBlank() }?.let { add(File(it, relPath)) }
            var dir: File? = File(System.getProperty("user.dir") ?: ".")
            repeat(4) {
                if (dir != null) {
                    add(File(dir, relPath))
                    dir = dir?.parentFile
                }
            }
        }
        return candidates.firstOrNull { it.isFile }
            ?: error("Cannot find M3 test fixture: $relPath (set MORAN_SWIPE_ROOT; checked: $candidates)")
    }

    @Test
    fun testFeatureExtractionMatchesPythonBitForBit() {
        val goldenFile = resolveM3File("m3/golden_vectors.json")
        val root = Json.parseToJsonElement(goldenFile.readText(Charsets.UTF_8)).jsonObject
        val vectors = root["vectors"]!!.jsonArray
        assertTrue("Expected 10 golden vectors", vectors.size >= 10)

        var globalMaxErr = 0.0
        for (idx in 0 until vectors.size) {
            val v = vectors[idx].jsonObject
            val xs = v["xs"]!!.jsonArray.map { it.jsonPrimitive.double }.toDoubleArray()
            val ys = v["ys"]!!.jsonArray.map { it.jsonPrimitive.double }.toDoubleArray()
            val ts = v["ts_ms"]!!.jsonArray.map { it.jsonPrimitive.double }.toDoubleArray()
            val kcJson = v["key_centers"]!!.jsonArray
            val keyCenters = DoubleArray(52)
            for (k in 0 until 26) {
                val pair = kcJson[k].jsonArray
                keyCenters[k * 2] = pair[0].jsonPrimitive.double
                keyCenters[k * 2 + 1] = pair[1].jsonPrimitive.double
            }

            val feat = MoranSwipeFeatures.extract(xs, ys, ts, keyCenters)
            assertEquals(64 * 48, feat.size)

            val sampleFrames = v["feat_sample_frames"]!!.jsonObject
            for ((frameKey, expectedArr) in sampleFrames) {
                val fi = frameKey.toInt()
                val arr = expectedArr.jsonArray
                for (d in 0 until 48) {
                    val expected = arr[d].jsonPrimitive.double
                    val actual = feat[fi * 48 + d].toDouble()
                    val err = abs(actual - expected)
                    if (err > globalMaxErr) globalMaxErr = err
                    assertTrue(
                        "Vector #$idx (${v["target_code"]}) frame=$fi dim=$d expected=$expected actual=$actual err=$err",
                        err < 2e-4
                    )
                }
            }

            var sum = 0.0
            var absSum = 0.0
            for (x in feat) {
                sum += x.toDouble()
                absSum += abs(x.toDouble())
            }
            val expSum = v["feat_checksum"]!!.jsonPrimitive.double
            val expAbs = v["feat_abs_sum"]!!.jsonPrimitive.double
            assertTrue("Checksum mismatch on #$idx: exp=$expSum got=$sum", abs(sum - expSum) < 0.05)
            assertTrue("AbsSum mismatch on #$idx: exp=$expAbs got=$absSum", abs(absSum - expAbs) < 0.05)
        }
        println("MoranSwipeFeatures Python-vs-Kotlin globalMaxErr = $globalMaxErr")
    }

    @Test
    fun testBinaryTrieLoadsAndCoversAllMoranShorthands() {
        val trieFile = resolveM3File("m3/assets/moran_trie.bin")
        val t0 = System.nanoTime()
        val trie = MoranBinaryTrie.load(trieFile.readBytes())
        val loadMs = (System.nanoTime() - t0) / 1_000_000.0
        println("MoranBinaryTrie loaded ${trie.numNodes} nodes / ${trie.numCodes} codes in ${"%.1f".format(loadMs)} ms")

        assertTrue("Expected >150k codes, got ${trie.numCodes}", trie.numCodes > 150_000)
        val mustHave = mapOf(
            "cx" to "才行",
            "hm" to "还没",
            "ejw" to "二进制文件",
            "smdb" to "什么都",
            "tldw" to "天罗地网",
            "tmlodiwh" to "天罗地网",
            "ptsf" to "披头散发",
            "pitbsjfa" to "披头散发",
            "abhx" to "艾宾浩斯记忆曲线",
            "ynwk" to "因为",
            "wkll" to "未来",
            "qoui" to "切实",
            "yxx" to "一些"
        )
        for ((code, expectedPreview) in mustHave) {
            val preview = trie.lookupPreview(code)
            assertNotNull("Missing code in MRTRIE01: $code", preview)
            assertEquals("Unexpected preview for $code", expectedPreview, preview)
        }
    }

    @Test
    fun testSwipeCoordinatorStateMachine() {
        val coord = MoranSwipeCoordinator()
        var lastChips: List<MoranSwipeCoordinator.AltChip> = emptyList()
        coord.onAlternativesChanged = { lastChips = it }

        val topCode = coord.onSwipeDecoded(
            listOf(
                MoranSwipeCandidate("uizl", "是在", -1.0, -4.0, 0),
                MoranSwipeCandidate("uizk", "时钟", -1.5, -4.5, 0),
                MoranSwipeCandidate("uizb", "失主", -2.0, -5.0, 0)
            )
        )
        assertEquals("uizl", topCode)
        assertEquals(2, lastChips.size)
        assertEquals("uizk", lastChips[0].code)
        assertTrue(coord.hasActivePureSwipe())

        // 切换到备选 1 -> 旧 Top-1 仍保留在备选胶囊中方便切回
        val switched = coord.selectAlternative(1)
        assertEquals("uizk", switched)
        assertEquals("uizl", lastChips[0].code)

        // 滑完后单点辅助码 -> 隐藏备选胶囊且不再触发整词撤销
        coord.onManualLetterTap()
        assertTrue(lastChips.isEmpty())
        assertFalse(coord.consumeBackspaceWholeUndo(isPreeditNonEmpty = true))

        // 再次滑行后遭遇 select(0) 异步空态回波 -> 绝不误杀，紧接着按退格仍触发整词一键撤销
        coord.onSwipeDecoded(listOf(MoranSwipeCandidate("wkll", "未来", -1.0, -3.5, 2)))
        coord.onPreeditBecameEmpty()
        assertTrue(coord.hasActivePureSwipe())
        assertTrue(coord.consumeBackspaceWholeUndo(isPreeditNonEmpty = true))
        assertFalse(coord.hasActivePureSwipe())
    }

    @Test
    fun testOneHandedFreeLayoutMathAndMagneticSnap() {
        val padRight = MoranOneHandedLayout.computePaddingPx(
            screenWidthPx = 1080,
            mode = org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Right,
            widthPercent = 83,
            horizontalBiasPercent = 100,
            defaultSidePaddingPx = 0,
            minSideBarWidthPx = 108
        )
        assertEquals(184, padRight.leftPadPx)
        assertEquals(0, padRight.rightPadPx)
        assertTrue(padRight.showLeftSideBar)
        assertFalse(padRight.showRightSideBar)

        val (flippedMode, flippedBias) = MoranOneHandedLayout.flipHand(
            org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Right,
            88
        )
        assertEquals(org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Left, flippedMode)
        assertEquals(12, flippedBias)

        val geom = MoranOneHandedLayout.rectToGeometry(
            left = 216f,
            right = 1080f,
            top = 1300f,
            bottom = 2236f,
            screenWidthPx = 1080,
            heightBasePx = 2400,
            barHeightPx = 120,
            bottomAnchorY = 2296f,
            density = 3.0f
        )
        assertEquals(org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Right, geom.mode)
        assertEquals(80, geom.widthPercent)
        assertEquals(34, geom.heightPercent)
        assertEquals(100, geom.horizontalBiasPercent)
        assertEquals(20, geom.bottomPaddingDp)
        assertEquals(
            "80% × 34% · 靠右 · +20dp",
            MoranOneHandedLayout.formatBadgeText(
                geom.mode,
                geom.widthPercent,
                geom.heightPercent,
                geom.horizontalBiasPercent,
                geom.bottomPaddingDp
            )
        )

        val fullGeom = MoranOneHandedLayout.rectToGeometry(
            left = 5f,
            right = 1075f,
            top = 1456f,
            bottom = 2296f,
            screenWidthPx = 1080,
            heightBasePx = 2400,
            barHeightPx = 120,
            bottomAnchorY = 2296f,
            density = 3.0f
        )
        assertEquals(org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Off, fullGeom.mode)

        val snap = MoranOneHandedLayout.applyMagneticSnap(
            left = 178f,
            right = 1074f,
            top = 1450f,
            bottom = 2290f,
            screenWidthPx = 1080f,
            bottomAnchorY = 2296f,
            edgeSnapPx = 30f,
            isMovingWhole = true
        )
        assertEquals(1080f, snap.right, 0.01f)
        assertEquals(2296f, snap.bottom, 0.01f)
        assertEquals(MoranOneHandedLayout.SNAP_RIGHT, snap.snappedEdgeId)

        // 全宽一键切回单手：精准记住上次左手/右手偏好
        assertEquals(
            org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Left,
            MoranOneHandedLayout.restoreOneHandedMode(12)
        )
        assertEquals(
            org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Right,
            MoranOneHandedLayout.restoreOneHandedMode(100)
        )
    }

    @Test
    fun testTelemetryCoreStateMachineAndPrivacy() {
        val lines = ArrayList<String>()
        var now = 1_700_000_000_000L
        val core = MoranTelemetryCore(emitLine = { lines.add(it) }, clockMs = { now })

        val layout = MoranKeyboardContext(
            screenW = 1220,
            screenH = 2712,
            density = 3.0f,
            alphaW = 1012.6f,
            alphaH = 540.0f,
            oneHandedMode = "Right",
            widthPercent = 83,
            heightPercent = 30,
            horizontalBias = 100,
            bottomPaddingDp = 0
        )
        val kc = DoubleArray(52) { i -> (i % 10) * 0.1 }
        val trace = MoranSwipeTrace(
            xs = doubleArrayOf(0.12345, 0.56789, 0.87654),
            ys = doubleArrayOf(0.22222, 0.44444, 0.66666),
            tsMs = doubleArrayOf(1000.0, 1045.0, 1110.0),
            keyCenters = kc,
            layout = layout
        )
        val cands = listOf(
            MoranSwipeCandidate("uizl", "是在", -1.1, -3.2, 0),
            MoranSwipeCandidate("uizk", "时钟", -1.4, -3.8, 0)
        )

        // 1) 默认关闭：零写入
        core.onSwipeSubmitted(trace, cands)
        core.onSessionEnded("preedit_empty")
        assertTrue(lines.isEmpty())

        // 2) 开启后连续滑行 -> 上一条自动结案为 accepted_next_swipe
        core.onEnabledChanged(true)
        core.onSwipeSubmitted(trace, cands)
        now += 500L
        core.onSwipeSubmitted(trace, cands)
        assertEquals(1, lines.size)
        val firstObj = Json.parseToJsonElement(lines[0]).jsonObject
        assertEquals("swipe", firstObj["type"]!!.jsonPrimitive.content)
        assertEquals("accepted_next_swipe", firstObj["outcome"]!!.jsonPrimitive.content)
        assertEquals("uizl", firstObj["label_code"]!!.jsonPrimitive.content)
        assertEquals(3, firstObj["points"]!!.jsonArray.size)

        // 3) 点紫边胶囊换码 -> alt_selected
        core.onAltChipSelected("uizk", 1)
        core.onSessionEnded("preedit_empty")
        assertEquals(2, lines.size)
        val altObj = Json.parseToJsonElement(lines[1]).jsonObject
        assertEquals("alt_selected", altObj["outcome"]!!.jsonPrimitive.content)
        assertEquals("uizk", altObj["label_code"]!!.jsonPrimitive.content)
        assertEquals("uizl", altObj["top1"]!!.jsonPrimitive.content)

        // 4) 滑完单点辅码 -> accepted_with_aux
        core.onSwipeSubmitted(trace, cands)
        core.onManualLetterKey('Y')
        core.onSessionEnded("preedit_empty")
        assertEquals(3, lines.size)
        val auxObj = Json.parseToJsonElement(lines[2]).jsonObject
        assertEquals("accepted_with_aux", auxObj["outcome"]!!.jsonPrimitive.content)
        assertEquals("y", auxObj["aux_suffix"]!!.jsonPrimitive.content)

        // 5) 滑完秒按退格整词撤销 + 手敲补打（带退格修正）-> rejected_retyped
        core.onSwipeSubmitted(trace, cands)
        now += 400L
        core.onSwipeWholeUndone()
        now += 300L
        core.onManualLetterKey('u')
        core.onManualLetterKey('i')
        core.onManualLetterKey('x')
        core.onManualLetterKey('k')
        core.onRetypeBackspace()
        core.onManualLetterKey('l')
        now += 600L
        core.onSessionEnded("preedit_empty")
        assertEquals(4, lines.size)
        val retypeObj = Json.parseToJsonElement(lines[3]).jsonObject
        assertEquals("rejected_retyped", retypeObj["outcome"]!!.jsonPrimitive.content)
        assertEquals("uixl", retypeObj["label_code"]!!.jsonPrimitive.content)
        assertEquals("uixl", retypeObj["retyped_code"]!!.jsonPrimitive.content)

        // 6) 单点采样 JSON 合法性
        core.onLetterTapSample(MoranTapSample('j', 0.6512, 0.5123, -0.0123, 0.0456, layout))
        assertEquals(5, lines.size)
        val tapObj = Json.parseToJsonElement(lines[4]).jsonObject
        assertEquals("tap", tapObj["type"]!!.jsonPrimitive.content)
        assertEquals("j", tapObj["ch"]!!.jsonPrimitive.content)

        // 7) 密码框双保险静音且丢弃挂起缓存
        core.onSwipeSubmitted(trace, cands)
        core.onInputSessionStarted(isPassword = true)
        core.onSwipeSubmitted(trace, cands)
        core.onLetterTapSample(MoranTapSample('a', 0.1, 0.5, 0.0, 0.0, layout))
        core.onSessionEnded("commit")
        assertEquals(5, lines.size)
        // 离开密码框也不应吐出密码框期间或之前的丢弃缓存
        core.onInputSessionStarted(isPassword = false)
        assertEquals(5, lines.size)
    }

    @Test
    fun testSwipeTrailPaintAlphaNeverSticksAtZeroAfterSameEndsFade() {
        // 模拟 Android/Skia Paint 行为：setColor 会覆盖 paintAlpha；带 Shader 绘制时最终透明度 = shaderAlpha * paintAlpha / 255
        var paintAlpha = 255
        var shaderEnabled = false
        val setColor: (Int) -> Unit = { argb -> paintAlpha = (argb ushr 24) and 0xFF }
        val setShader: (Boolean) -> Unit = { enabled -> shaderEnabled = enabled }

        // 1) 抬手淡出尾声命中 sameEnds == true，solidColor 的 alpha 跌至 0
        MoranSwipeOverlayView.applyTrailPaint(
            useShader = false,
            solidColor = 0x005CB5AB,
            setShaderEnabled = setShader,
            setColor = setColor
        )
        assertFalse(shaderEnabled)
        assertEquals(0, paintAlpha)

        // 2) 下一次正常滑行重新启用 LinearGradient Shader：paintAlpha 必须复位为 255，最终绘制透明度不被乘成 0
        MoranSwipeOverlayView.applyTrailPaint(
            useShader = true,
            solidColor = (210 shl 24) or 0x5CB5AB,
            setShaderEnabled = setShader,
            setColor = setColor
        )
        assertTrue(shaderEnabled)
        assertEquals(255, paintAlpha)
        val effectiveHeadAlpha = (210 * paintAlpha) / 255
        assertEquals(210, effectiveHeadAlpha)

        // 3) Aurora 柔光层启用 Shader 时 paintAlpha 也必须为 255，避免 52/255 二次衰减
        MoranSwipeOverlayView.applyTrailPaint(
            useShader = true,
            solidColor = (52 shl 24) or 0x8B5CF6,
            setShaderEnabled = setShader,
            setColor = setColor
        )
        assertTrue(shaderEnabled)
        assertEquals(255, paintAlpha)
        assertEquals(52, (52 * paintAlpha) / 255)
    }

    private fun standardQwertyNormalizedCenters(): DoubleArray {
        val rows = listOf("qwertyuiop", "asdfghjkl", "zxcvbnm")
        val rowOffsets = doubleArrayOf(0.05, 0.10, 0.20)
        val rowYs = doubleArrayOf(1.0 / 6.0, 0.5, 5.0 / 6.0)
        val out = DoubleArray(52)
        for (r in rows.indices) {
            val s = rows[r]
            for (c in s.indices) {
                val idx = s[c] - 'a'
                out[idx * 2] = rowOffsets[r] + c * 0.10
                out[idx * 2 + 1] = rowYs[r]
            }
        }
        return out
    }

    @Test
    fun testTapCorrectorDualScaleSigmasAndSafeCore() {
        val (sxFull, syFull) = MoranTapCorrector.computeAdaptiveSigmas(108.0, 165.0, 3.0)
        val (sx83, _) = MoranTapCorrector.computeAdaptiveSigmas(101.3, 195.6, 3.0)
        val (sx77, _) = MoranTapCorrector.computeAdaptiveSigmas(93.9, 195.6, 3.0)
        val (sx70, syLow) = MoranTapCorrector.computeAdaptiveSigmas(75.6, 120.0, 3.0)
        assertTrue("Narrower keys should relax relative sigmaX: full=$sxFull vs 70=$sx70", sx70 > sx77 && sx77 > sx83 && sx83 > sxFull)
        assertTrue("Shorter keys should relax relative sigmaY: full=$syFull vs low=$syLow", syLow > syFull)

        val trieFile = java.io.File("src/main/res/raw/moran_swipe_trie.bin")
        if (!trieFile.isFile) return
        val trie = MoranBinaryTrie.load(trieFile.readBytes())
        val corrector = MoranTapCorrector(MoranTapPriorProvider(trie))
        val kc = standardQwertyNormalizedCenters()
        val px = FloatArray(52) { i -> if (i % 2 == 0) (kc[i] * 939.0).toFloat() else (kc[i] * 587.0).toFloat() }

        // 踩在物理键心安全核内（即使是不太可能的键 'x' 跟在 'w' 后），必须 100% 尊重物理原键
        val xIdx = 'x' - 'a'
        val safeDec = corrector.evaluateTap(
            tapXNorm = kc[xIdx * 2] + 0.015,
            tapYNorm = kc[xIdx * 2 + 1] - 0.03,
            rawKeyIdx = xIdx,
            prefix = "w",
            keyCentersNorm = kc,
            keyCentersPx = px,
            keyWidthNorm = 0.10,
            keyHeightNorm = 1.0 / 3.0,
            keyWidthPx = 93.9,
            keyHeightPx = 195.6,
            density = 3.0,
            strength = TapHeatmapStrength.Strong,
            bucket = TapBiasBucket.Right,
            useAdaptiveBias = false,
            auxGuarded = false
        )
        assertFalse("Safe core tap must never be absorbed", safeDec.absorbed)
        assertEquals(xIdx, safeDec.correctedKeyIdx)
    }

    @Test
    fun testTapCorrectorSeamFixLongSentenceAndZeroAuxMiskill() {
        val trieFile = java.io.File("src/main/res/raw/moran_swipe_trie.bin")
        if (!trieFile.isFile) return
        val trie = MoranBinaryTrie.load(trieFile.readBytes())
        val prior = MoranTapPriorProvider(trie)
        val corrector = MoranTapCorrector(prior)
        val kc = standardQwertyNormalizedCenters()
        val px = FloatArray(52) { i -> if (i % 2 == 0) (kc[i] * 939.0).toFloat() else (kc[i] * 587.0).toFloat() }

        // 1) 奇数位韵母骑缝吸附：长句第 6 码（前 5 码为 "womnw"，待敲韵母 'o'，实际手指越过键缝刚踏入非法邻键 'p'）
        assertTrue(prior.isValidSyllable('w' - 'a', 'o' - 'a'))
        assertFalse(prior.isValidSyllable('w' - 'a', 'p' - 'a'))
        val oIdx = 'o' - 'a'
        val pIdx = 'p' - 'a'
        val seamX = kc[oIdx * 2] * 0.42 + kc[pIdx * 2] * 0.58
        val seamY = kc[oIdx * 2 + 1]
        val seamDec = corrector.evaluateTap(
            tapXNorm = seamX,
            tapYNorm = seamY,
            rawKeyIdx = pIdx,
            prefix = "womnw",
            keyCentersNorm = kc,
            keyCentersPx = px,
            keyWidthNorm = 0.10,
            keyHeightNorm = 1.0 / 3.0,
            keyWidthPx = 93.9,
            keyHeightPx = 195.6,
            density = 3.0,
            strength = TapHeatmapStrength.Standard,
            bucket = TapBiasBucket.Right,
            useAdaptiveBias = false,
            auxGuarded = false
        )
        assertTrue("Odd-position long-sentence seam into invalid final 'p' must snap to 'o'", seamDec.absorbed)
        assertEquals(oIdx, seamDec.correctedKeyIdx)

        // 2) 滑后补辅态（auxGuarded=true）：哪怕偏到边缘也不允许词频把冷门辅码 'p' 吸走
        val auxDec = corrector.evaluateTap(
            tapXNorm = seamX,
            tapYNorm = seamY,
            rawKeyIdx = pIdx,
            prefix = "uiui",
            keyCentersNorm = kc,
            keyCentersPx = px,
            keyWidthNorm = 0.10,
            keyHeightNorm = 1.0 / 3.0,
            keyWidthPx = 93.9,
            keyHeightPx = 195.6,
            density = 3.0,
            strength = TapHeatmapStrength.Strong,
            bucket = TapBiasBucket.Right,
            useAdaptiveBias = false,
            auxGuarded = true
        )
        assertFalse("Aux-guarded tap must have 0% miskill", auxDec.absorbed)
        assertEquals(pIdx, auxDec.correctedKeyIdx)
    }

    @Test
    fun testTapCorrectorBrokenCodeDoubleGuardProtectsValidNames() {
        val trieFile = java.io.File("src/main/res/raw/moran_swipe_trie.bin")
        if (!trieFile.isFile) return
        val trie = MoranBinaryTrie.load(trieFile.readBytes())
        val prior = MoranTapPriorProvider(trie)
        val corrector = MoranTapCorrector(prior)
        val kc = standardQwertyNormalizedCenters()

        // 1) 真断码："wpmf"（自然码 "我们" 为 womf，'wp' 是非法死音节，第 2 键 'p' 落点偏向 'o'）-> 必须精准捞回 "womf"
        val oIdx = 'o' - 'a'
        val pIdx = 'p' - 'a'
        val xs = doubleArrayOf(
            kc[('w' - 'a') * 2],
            kc[oIdx * 2] * 0.40 + kc[pIdx * 2] * 0.60,
            kc[('m' - 'a') * 2],
            kc[('f' - 'a') * 2]
        )
        val ys = doubleArrayOf(
            kc[('w' - 'a') * 2 + 1],
            kc[oIdx * 2 + 1],
            kc[('m' - 'a') * 2 + 1],
            kc[('f' - 'a') * 2 + 1]
        )
        val fixed = corrector.redecodeBrokenCode(
            tapXsNorm = xs,
            tapYsNorm = ys,
            rawCode = "wpmf",
            keyCentersNorm = kc,
            keyWidthNorm = 0.10,
            keyHeightNorm = 1.0 / 3.0,
            keyWidthPx = 93.9,
            keyHeightPx = 195.6,
            density = 3.0,
            bucket = TapBiasBucket.Right,
            useAdaptiveBias = false,
            rimeHasValidWordCand = false
        )
        assertNotNull(fixed)
        assertEquals("womf", fixed!!.code)

        // 2) 词典外但双拼音节全合法的生造人名（如 "molu" 若不在词典但 mo/lu 皆合法且 Rime 有候选）-> 0% 误杀
        var oovValidName: String? = null
        outer@ for (s1 in listOf("ma", "mo", "na", "lo", "ka", "pa", "tu")) {
            for (s2 in listOf("ni", "lu", "sa", "ke", "po", "ti", "mu")) {
                val cand = s1 + s2
                if (prior.isValidShuangpinSequence(cand) && trie.lookupPreview(cand) == null) {
                    oovValidName = cand
                    break@outer
                }
            }
        }
        assertNotNull(oovValidName)
        val nameCode = oovValidName!!
        val nxs = DoubleArray(4) { i -> kc[(nameCode[i] - 'a') * 2] }
        val nys = DoubleArray(4) { i -> kc[(nameCode[i] - 'a') * 2 + 1] }
        val blocked = corrector.redecodeBrokenCode(
            tapXsNorm = nxs,
            tapYsNorm = nys,
            rawCode = nameCode,
            keyCentersNorm = kc,
            keyWidthNorm = 0.10,
            keyHeightNorm = 1.0 / 3.0,
            keyWidthPx = 93.9,
            keyHeightPx = 195.6,
            density = 3.0,
            bucket = TapBiasBucket.Full,
            useAdaptiveBias = false,
            rimeHasValidWordCand = true
        )
        assertNull("Valid shuangpin OOV name must never be overwritten when Rime has candidates", blocked)
    }

    @Test
    fun testInputContextGuardAndOnlineBiasTracker() {
        // 西文态、密码框、反查前缀全部静默
        assertFalse(MoranInputContextGuard.extractMoranPrefix("womn", isAsciiMode = true, isPasswordField = false).first)
        assertFalse(MoranInputContextGuard.extractMoranPrefix("womn", isAsciiMode = false, isPasswordField = true).first)
        assertFalse(MoranInputContextGuard.extractMoranPrefix("`abc", isAsciiMode = false, isPasswordField = false).first)
        assertFalse(MoranInputContextGuard.extractMoranPrefix("U123", isAsciiMode = false, isPasswordField = false).first)
        assertFalse(MoranInputContextGuard.extractMoranPrefix("obh", isAsciiMode = false, isPasswordField = false).first)
        val (ok, clean) = MoranInputContextGuard.extractMoranPrefix("wo mn", isAsciiMode = false, isPasswordField = false)
        assertTrue(ok)
        assertEquals("womn", clean)

        assertTrue(MoranInputContextGuard.isEnglishOrAsciiState("keyboard-us", "en", "", "En", null))
        assertTrue(MoranInputContextGuard.isEnglishOrAsciiState("rime", "zh", "西", "中", null))
        assertTrue(MoranInputContextGuard.isEnglishOrAsciiState("rime", "zh", "魔然", "中", true))
        assertFalse(MoranInputContextGuard.isEnglishOrAsciiState("rime", "zh", "魔然", "中", false))

        // Online EMA 三桶隔离、限幅 ±0.18、一键重置
        val tracker = MoranOnlineBiasTracker()
        for (i in 0 until 80) {
            tracker.observeCleanTap(TapBiasBucket.Right, 0.40, 0.45)
        }
        val right = tracker.get(TapBiasBucket.Right)
        val full = tracker.get(TapBiasBucket.Full)
        assertTrue("Bias must be clamped <= 0.18, got ${right.biasXKw}", right.biasXKw <= 0.180001)
        assertTrue("Bias must be clamped <= 0.18, got ${right.biasYKh}", right.biasYKh <= 0.180001)
        assertEquals(0.0, full.biasXKw, 1e-6)
        tracker.resetAll()
        assertEquals(0.0, tracker.get(TapBiasBucket.Right).biasXKw, 1e-6)
        assertEquals(0, tracker.get(TapBiasBucket.Right).sampleCount)
    }

    @Test
    fun testCoordinatorWholeUndoProtectsTelemetryAndTapSampleRecordsRawCh() {
        val coord = MoranSwipeCoordinator()
        val cands = listOf(
            MoranSwipeCandidate("womn", "我们", -1.0, -1.0, 0),
            MoranSwipeCandidate("womk", "我妈", -2.0, -2.0, 0)
        )
        assertEquals("womn", coord.onSwipeDecoded(cands))
        assertTrue(coord.consumeBackspaceWholeUndo(isPreeditNonEmpty = true))
        // 紧随整词退格 reset() 触发的异步 PreeditEmpty 必须被保护窗拦截，防止提前冲刷采样器待补打态
        assertFalse(coord.onPreeditBecameEmpty())

        // 断码胶囊双向切换
        var latestChips: List<MoranSwipeCoordinator.AltChip> = emptyList()
        coord.onAlternativesChanged = { latestChips = it }
        coord.showBrokenCodeAlternative("womn", "我们", "wpmn", "wpmn")
        assertEquals(1, latestChips.size)
        assertEquals("wpmn", latestChips[0].code)
        assertEquals("wpmn", coord.selectAlternative(1))

        // MoranTapSample 增记 raw_ch 与 absorbed
        val lines = ArrayList<String>()
        val core = MoranTelemetryCore(emitLine = { lines.add(it) }, clockMs = { 1000L })
        core.enabled = true
        val lay = MoranKeyboardContext(1220, 2608, 3f, 939f, 587f, "Right", 77, 30, 100, 0)
        core.onLetterTapSample(MoranTapSample('o', 0.89, 0.18, 0.04, 0.01, lay, rawCh = 'p', absorbed = true))
        assertEquals(1, lines.size)
        assertTrue(lines[0].contains("\"ch\":\"o\""))
        assertTrue(lines[0].contains("\"raw_ch\":\"p\""))
        assertTrue(lines[0].contains("\"absorbed\":true"))
    }

    @Test
    fun testCollinearStraightSwipeInjects4CharAltWithoutOverwritingTop1() {
        val trieFile = File("src/main/res/raw/moran_swipe_trie.bin")
        if (!trieFile.isFile) return
        val trie = MoranBinaryTrie.load(trieFile.readBytes())
        val kc = standardQwertyNormalizedCenters()
        // 构造只给 q 和 i 高发射概率的 CTC 矩阵（模拟匀速极直 q->i 拉线），验证 qi 保持 Top-1 且 qtui 自动补进 Top-3 紫边胶囊
        val seqLen = 64
        val vocab = 27
        val logits = FloatArray(seqLen * vocab) { -12f }
        for (t in 0 until seqLen) {
            logits[t * vocab + 26] = -0.02f
        }
        logits[4 * vocab + ('q' - 'a')] = -0.02f
        logits[4 * vocab + 26] = -6.0f
        logits[58 * vocab + ('i' - 'a')] = -0.02f
        logits[58 * vocab + 26] = -6.0f

        val qx = kc[('q' - 'a') * 2]
        val qy = kc[('q' - 'a') * 2 + 1]
        val ix = kc[('i' - 'a') * 2]
        val iy = kc[('i' - 'a') * 2 + 1]
        val cands = trie.decode(
            logEmissions = logits,
            seqLen = seqLen,
            vocabSize = vocab,
            startX = qx,
            startY = qy,
            endX = ix,
            endY = iy,
            keyCenters = kc,
            beamWidth = 40,
            topK = 5,
            straightness = 0.99
        )
        assertTrue(cands.size >= 3)
        assertEquals("Top-1 must remain qi", "qi", cands[0].code)
        assertTrue("qtui should be injected into Top-3 alt chips: ${cands.map { it.code }}", cands.take(3).any { it.code == "qtui" })
    }

    @Test
    fun testOpenSyllableDualTrackDecodesOovAndBlocksNonSyllables() {
        val trieFile = resolveM3File("m3/assets/moran_trie.bin")
        val trie = MoranBinaryTrie.load(trieFile.readBytes())
        // 1) 动态加载的 FLAG_SYLLABLE 合法自然码双拼音节表应覆盖 400+ 音节（409 标准 + 飞键）且绝不包含纯两码词简码（如 cx / hm / aj）
        assertTrue("Expected >=400 dynamic syllables, got ${trie.numSyllables}", trie.numSyllables >= 400)
        assertTrue("Expected 'lz' valid syllable", trie.isValidTwoCharSyllable('l' - 'a', 'z' - 'a'))
        assertTrue("Expected 'nk' valid syllable", trie.isValidTwoCharSyllable('n' - 'a', 'k' - 'a'))
        assertTrue("Expected 'dz' valid syllable", trie.isValidTwoCharSyllable('d' - 'a', 'z' - 'a'))
        assertTrue("Expected fly syllable 'qo' valid", trie.isValidTwoCharSyllable('q' - 'a', 'o' - 'a'))
        assertFalse("Shorthand 'cx' must NOT be treated as a syllable", trie.isValidTwoCharSyllable('c' - 'a', 'x' - 'a'))
        assertFalse("Shorthand 'hm' must NOT be treated as a syllable", trie.isValidTwoCharSyllable('h' - 'a', 'm' - 'a'))

        // 2) 全量两字词（含零权补录）应已在前缀树中转正：kjpl / gvpl / lakr / loub
        for (code in listOf("kjpl", "gvpl", "lakr", "loub")) {
            assertNotNull("Expanded trie must include 2-char word $code", trie.lookupPreview(code))
        }

        // 3) 构造词库外新词 lznk（类脑）与 xnwfqu（新闻区）的清晰发射矩阵，验证开放双拼轨道直出 Top-1
        val kc = standardQwertyNormalizedCenters()
        fun synthLogits(code: String): FloatArray {
            val seqLen = 64
            val vocab = 27
            val arr = FloatArray(seqLen * vocab) { -14f }
            for (t in 0 until seqLen) arr[t * vocab + 26] = -0.02f
            val step = 52 / maxOf(1, code.length - 1)
            for (i in code.indices) {
                val f = 4 + i * step
                val ci = code[i] - 'a'
                arr[f * vocab + ci] = -0.02f
                arr[f * vocab + 26] = -8.0f
            }
            return arr
        }
        for (oovCode in listOf("lznk", "kedz", "xnwfqu", "kjzixi")) {
            val logits = synthLogits(oovCode)
            val sIdx = oovCode.first() - 'a'
            val eIdx = oovCode.last() - 'a'
            val resOn = trie.decode(
                logEmissions = logits,
                startX = kc[sIdx * 2],
                startY = kc[sIdx * 2 + 1],
                endX = kc[eIdx * 2],
                endY = kc[eIdx * 2 + 1],
                keyCenters = kc,
                beamWidth = 40,
                topK = 5,
                enableOpenSyllable = true
            )
            assertTrue("Expected non-empty candidates for $oovCode", resOn.isNotEmpty())
            assertEquals("Open-syllable track must decode OOV $oovCode as Top-1", oovCode, resOn[0].code)

            val resOff = trie.decode(
                logEmissions = logits,
                startX = kc[sIdx * 2],
                startY = kc[sIdx * 2 + 1],
                endX = kc[eIdx * 2],
                endY = kc[eIdx * 2 + 1],
                keyCenters = kc,
                beamWidth = 40,
                topK = 5,
                enableOpenSyllable = false
            )
            assertFalse("When open-syllable disabled, pure OOV $oovCode should not appear", resOff.any { it.code == oovCode })
        }
    }

    @Test
    fun testTelemetryTapRegretAndImmediateDiscard() {
        var nowMs = 1000L
        val lines = ArrayList<String>()
        val core = MoranTelemetryCore(emitLine = { lines.add(it) }, clockMs = { nowMs })
        core.enabled = true
        val lay = MoranKeyboardContext(1220, 2608, 3f, 939f, 587f, "Right", 77, 30, 100, 0)

        // 吸附后 800ms 内按退格应记录 tap_regret
        core.onLetterTapSample(MoranTapSample('o', 0.89, 0.18, 0.04, 0.01, lay, rawCh = 'p', absorbed = true))
        nowMs = 1800L
        core.onTapBackspace()
        assertEquals(2, lines.size)
        assertTrue(lines[1].contains("\"type\":\"tap_regret\""))
        assertTrue(lines[1].contains("\"raw_ch\":\"p\""))
        assertTrue(lines[1].contains("\"final_ch\":\"o\""))
        assertTrue(lines[1].contains("\"delta_ms\":800"))

        // 超过 2000ms 后按退格不应误记反悔
        core.onLetterTapSample(MoranTapSample('o', 0.89, 0.18, 0.04, 0.01, lay, rawCh = 'p', absorbed = true))
        nowMs = 5000L
        core.onTapBackspace()
        assertEquals(3, lines.size)

        // discardPendingInMemory 应立刻丢弃内存挂起状态不落盘
        val dummyTrace = MoranSwipeTrace(doubleArrayOf(0.1, 0.2), doubleArrayOf(0.2, 0.3), doubleArrayOf(0.0, 50.0), standardQwertyNormalizedCenters(), lay)
        core.onSwipeSubmitted(dummyTrace, listOf(MoranSwipeCandidate("womn", "我们", -1.0, -1.0, 0)))
        core.discardPendingInMemory()
        core.onSessionEnded("clear")
        assertEquals(3, lines.size)
    }

    @Test
    fun testPersonalLexiconBoostsOovAndPersistsCleanly() {
        val lex = MoranPersonalLexicon()
        assertEquals(0.0, lex.scoreBonus("lznk"), 1e-9)
        assertFalse(lex.isKnownOovWord("lznk"))

        // 紫边选一次开放双拼新词 lznk 即刻转正为已知 OOV 词，且分值温和限幅
        lex.observeAltSelected("lznk", isOov = true)
        assertTrue(lex.isKnownOovWord("lznk"))
        val b1 = lex.scoreBonus("lznk")
        assertTrue("Expected positive bonus, got $b1", b1 > 0.25 && b1 <= 0.85)

        // 连续高频刷分仍严格限幅 <= 0.85
        repeat(60) { lex.observeAltSelected("lznk", isOov = true) }
        assertTrue("Bonus must stay capped <= 0.85", lex.scoreBonus("lznk") <= 0.850001)

        // TSV 序列化往返无损
        lex.observeAccepted("uizl", isOov = false)
        val tsv = lex.serializeTsv()
        val lex2 = MoranPersonalLexicon()
        lex2.loadTsv(tsv)
        assertEquals(2, lex2.size())
        assertTrue(lex2.isKnownOovWord("lznk"))
        assertEquals(lex.scoreBonus("uizl"), lex2.scoreBonus("uizl"), 1e-3)

        // 真实 Trie 联动：当声学优势略低于冷启动严苛门控 (+1.5) 时，已确认 OOV 词凭降门控直通 Top-1
        val trieFile = resolveM3File("m3/assets/moran_trie.bin")
        val trie = MoranBinaryTrie.load(trieFile.readBytes())
        val kc = standardQwertyNormalizedCenters()
        val seqLen = 64
        val vocab = 27
        val arr = FloatArray(seqLen * vocab) { -14f }
        for (t in 0 until seqLen) arr[t * vocab + 26] = -0.02f
        // 让 l z n k 声学领先竞争树词 lznl（类脑 vs 邻近树码）约 +0.8（不足冷启动 1.5，但超过熟词 0.35）
        val frames = intArrayOf(6, 22, 38, 54)
        val chars = charArrayOf('l', 'z', 'n', 'k')
        for (i in 0 until 4) {
            arr[frames[i] * vocab + (chars[i] - 'a')] = -0.05f
            arr[frames[i] * vocab + 26] = -8.0f
        }
        // 在末位同时抬高常见词后缀 'i' 让库内词 lzli 紧咬分差（约差 0.85）
        arr[frames[2] * vocab + ('l' - 'a')] = -0.45f
        arr[frames[3] * vocab + ('i' - 'a')] = -0.45f
        val sx = kc[('l' - 'a') * 2]; val sy = kc[('l' - 'a') * 2 + 1]
        val ex = kc[('k' - 'a') * 2]; val ey = kc[('k' - 'a') * 2 + 1]

        val withPersonal = trie.decode(
            logEmissions = arr,
            startX = sx, startY = sy, endX = ex, endY = ey,
            keyCenters = kc,
            beamWidth = 40,
            topK = 5,
            enableOpenSyllable = true,
            personalLexicon = lex2
        )
        assertTrue(withPersonal.isNotEmpty())
        assertEquals("Learned OOV word lznk must reach Top-1 with personal lexicon", "lznk", withPersonal[0].code)

        lex2.resetAll()
        assertEquals(0, lex2.size())
        assertFalse(lex2.isKnownOovWord("lznk"))
    }

    @Test
    fun testSwipeBiasTrackerThreeBucketsConvergenceAndCoordinatorConfirmLifecycle() {
        val kc = standardQwertyNormalizedCenters()
        val baseWx = doubleArrayOf(0.0, 0.0, 0.0)
        val baseWy = doubleArrayOf(0.0, 0.0, 0.0)
        val tracker = MoranSwipeBiasTracker()

        // 向 Right 桶持续喂入稳定的 (+0.035, -0.025) 右手拇指偏移，验证精准收敛且不污染 Left/Full 桶
        val sampleCodes = listOf("womn", "uizl", "ynwk", "wkll", "qoui", "jmtr")
        repeat(40) { step ->
            val code = sampleCodes[step % sampleCodes.size]
            val i0 = code.first() - 'a'
            val i1 = code.last() - 'a'
            tracker.observeConfirmedSwipe(
                bucket = TapBiasBucket.Right,
                code = code,
                startX = kc[i0 * 2] + 0.035,
                startY = kc[i0 * 2 + 1] - 0.025,
                endX = kc[i1 * 2] + 0.035,
                endY = kc[i1 * 2 + 1] - 0.025,
                keyCenters = kc,
                baseThumbWx = baseWx,
                baseThumbWy = baseWy
            )
        }
        val right = tracker.get(TapBiasBucket.Right)
        val left = tracker.get(TapBiasBucket.Left)
        assertTrue("Right wx0 should converge toward +0.035, got ${right.wx0}", right.wx0 in 0.020..0.050)
        assertTrue("Right wy0 should converge toward -0.025, got ${right.wy0}", right.wy0 in -0.040..-0.012)
        assertEquals(0.0, left.wx0, 1e-9)
        assertEquals(0, left.sampleCount)

        // 极端飞手离群点（+0.45）必须被过滤，不产生跳变
        val beforeOutlier = tracker.get(TapBiasBucket.Right)
        tracker.observeConfirmedSwipe(
            bucket = TapBiasBucket.Right,
            code = "womn",
            startX = kc[('w' - 'a') * 2] + 0.45,
            startY = kc[('w' - 'a') * 2 + 1] + 0.45,
            endX = kc[('n' - 'a') * 2] + 0.45,
            endY = kc[('n' - 'a') * 2 + 1] + 0.45,
            keyCenters = kc,
            baseThumbWx = baseWx,
            baseThumbWy = baseWy
        )
        assertEquals(beforeOutlier.sampleCount, tracker.get(TapBiasBucket.Right).sampleCount)
        assertEquals(beforeOutlier.wx0, tracker.get(TapBiasBucket.Right).wx0, 1e-9)

        tracker.resetAll()
        assertEquals(0, tracker.get(TapBiasBucket.Right).sampleCount)
        assertEquals(0.0, tracker.get(TapBiasBucket.Right).wx0, 1e-9)

        // 协调器确认学习生命周期：连滑确认、紫边纠正确认、整词撤销零误学、逐字退格丢弃待学
        val confirmed = ArrayList<Triple<String, Boolean, Boolean>>()
        val coord = MoranSwipeCoordinator().apply {
            onSwipeConfirmed = { code, isOov, isAlt, _ ->
                confirmed.add(Triple(code, isOov, isAlt))
            }
        }
        val meta = MoranSwipeCoordinator.PendingAdaptMeta(0.1, 0.2, 0.8, 0.5, kc, TapBiasBucket.Right)
        val c1 = listOf(
            MoranSwipeCandidate("uizl", "是在", -1.0, -3.0, 0),
            MoranSwipeCandidate("lznk", "lznk", -1.2, -3.2, MoranBinaryTrie.FLAG_SYLLABLE)
        )
        // 1) 滑出 c1 -> 点选紫边 OOV 新词 lznk -> 连滑下一词自动结算 (lznk, isOov=true, isAlt=true)
        coord.onSwipeDecoded(c1, meta)
        assertEquals("lznk", coord.selectAlternative(1))
        assertTrue(confirmed.isEmpty())
        coord.onSwipeDecoded(listOf(MoranSwipeCandidate("womn", "我们", -1.0, -3.0, 0)), meta)
        assertEquals(1, confirmed.size)
        assertEquals(Triple("lznk", true, true), confirmed[0])

        // 2) 刚滑完 womn 立刻一键整词撤销 -> 绝不误学
        assertTrue(coord.consumeBackspaceWholeUndo(isPreeditNonEmpty = true))
        coord.onConfirmedCommit()
        assertEquals(1, confirmed.size)

        // 3) 滑出 wkll -> 手点辅码后又退格修改（discardPendingAdaptation）-> 绝不误学
        coord.onSwipeDecoded(listOf(MoranSwipeCandidate("wkll", "未来", -1.0, -3.0, 0)), meta)
        coord.onManualLetterTap()
        coord.discardPendingAdaptation()
        coord.onConfirmedCommit()
        assertEquals(1, confirmed.size)

        // 4) 滑出 qoui -> 直接按标点/空格提交（onConfirmedCommit）-> 正常结算
        coord.onSwipeDecoded(listOf(MoranSwipeCandidate("qoui", "切实", -1.0, -3.0, 0)), meta)
        coord.onConfirmedCommit()
        assertEquals(2, confirmed.size)
        assertEquals(Triple("qoui", false, false), confirmed[1])
    }

    @Test
    fun testEnglishBinaryTrieLoadsAndDecodesCleanlyWithoutChineseInjection() {
        val enFile = resolveM3File("m3/assets/moran_en_trie.bin")
        val enTrie = MoranBinaryTrie.load(enFile.readBytes())
        assertTrue("Expected >=35000 English words, got ${enTrie.numCodes}", enTrie.numCodes >= 35_000)
        assertEquals("English trie must have 0 Chinese syllables", 0, enTrie.numSyllables)
        // 公版英文树头 6 参数必须严格全零
        for (i in 0 until 3) {
            assertEquals(0.0, enTrie.thumbWx[i], 1e-9)
            assertEquals(0.0, enTrie.thumbWy[i], 1e-9)
        }
        assertEquals("hello", enTrie.lookupPreview("hello"))
        assertEquals("don't", enTrie.lookupPreview("dont"))
        assertEquals("can't", enTrie.lookupPreview("cant"))
        assertEquals("its", enTrie.lookupPreview("its"))
        assertEquals("GitHub", enTrie.lookupPreview("github"))

        // 构造 "hello" 与 "world" 的清晰 CTC 发射矩阵，验证英文树精准解出 Top-1
        val kc = standardQwertyNormalizedCenters()
        for (target in listOf("hello", "world", "python", "dont")) {
            val seqLen = 64
            val vocab = 27
            val arr = FloatArray(seqLen * vocab) { -14f }
            for (t in 0 until seqLen) arr[t * vocab + 26] = -0.02f
            val step = 52 / maxOf(1, target.length - 1)
            for (i in target.indices) {
                val f = 4 + i * step
                val ci = target[i] - 'a'
                arr[f * vocab + ci] = -0.02f
                arr[f * vocab + 26] = -8.0f
            }
            val sIdx = target.first() - 'a'
            val eIdx = target.last() - 'a'
            val res = enTrie.decode(
                logEmissions = arr,
                startX = kc[sIdx * 2], startY = kc[sIdx * 2 + 1],
                endX = kc[eIdx * 2], endY = kc[eIdx * 2 + 1],
                keyCenters = kc,
                beamWidth = 40,
                topK = 3,
                straightness = 0.99,
                enableOpenSyllable = false
            )
            assertTrue("Expected candidates for $target", res.isNotEmpty())
            assertEquals("Expected Top-1 $target", target, res[0].code)
        }
    }

    @Test
    fun testEnglishSwipeHelperCapsAutoSpaceAndWholeUndo() {
        // 1) Shift / CapsLock 大小写联动
        assertEquals("hello", MoranEnglishSwipeHelper.applyCaps("hello", MoranEnglishSwipeHelper.CAPS_NONE))
        assertEquals("Hello", MoranEnglishSwipeHelper.applyCaps("hello", MoranEnglishSwipeHelper.CAPS_ONCE))
        assertEquals("Don't", MoranEnglishSwipeHelper.applyCaps("don't", MoranEnglishSwipeHelper.CAPS_ONCE))
        assertEquals("HELLO", MoranEnglishSwipeHelper.applyCaps("hello", MoranEnglishSwipeHelper.CAPS_LOCK))
        assertEquals("GitHub", MoranEnglishSwipeHelper.applyCaps("GitHub", MoranEnglishSwipeHelper.CAPS_ONCE))

        // 2) 智能前导空格：纯英文/数字/半角标点后补 1 空格；汉字与中文全角标点后绝不强插单边空格（明天call吗？）
        assertEquals("hello", MoranEnglishSwipeHelper.formatCommitText("hello", "", true))
        assertEquals(" world", MoranEnglishSwipeHelper.formatCommitText("world", "hello", true))
        assertEquals("world", MoranEnglishSwipeHelper.formatCommitText("world", "hello ", true))
        assertEquals(" world", MoranEnglishSwipeHelper.formatCommitText("world", "hello,", true))
        assertEquals(" world", MoranEnglishSwipeHelper.formatCommitText("world", "Hello.", true))
        assertEquals("call", MoranEnglishSwipeHelper.formatCommitText("call", "明天", true))
        assertEquals("call", MoranEnglishSwipeHelper.formatCommitText("call", "明天，", true))
        assertEquals("call", MoranEnglishSwipeHelper.formatCommitText("call", "他说“", true))
        assertEquals("call", MoranEnglishSwipeHelper.formatCommitText("call", "好”", true))
        assertEquals("world", MoranEnglishSwipeHelper.formatCommitText("world", "https://", true))
        assertEquals("world", MoranEnglishSwipeHelper.formatCommitText("world", "foo_", true))
        assertEquals("world", MoranEnglishSwipeHelper.formatCommitText("world", "hello", false))
        assertTrue(MoranEnglishSwipeHelper.isNoAutoSpaceInputType(0x00000011)) // TEXT | VARIATION_URI
        assertTrue(MoranEnglishSwipeHelper.isNoAutoSpaceInputType(0x00000021)) // TEXT | VARIATION_EMAIL_ADDRESS
        assertFalse(MoranEnglishSwipeHelper.isNoAutoSpaceInputType(0x00000001)) // plain TEXT

        // 3) 英文顶栏隐藏已上屏 Top-1（仅显示 Top-2/3/4 备选替换词）+ 原子替换 + 退格整词撤销 + 个人词典确认
        val coord = MoranSwipeCoordinator()
        var barState: MoranSwipeCoordinator.EnglishCandidateBarState? = null
        val enConfirmed = ArrayList<Pair<String, Boolean>>()
        coord.onEnglishCandidatesChanged = { barState = it }
        coord.onEnglishConfirmed = { w, isAlt -> enConfirmed.add(w to isAlt) }

        // 带前导空格上屏 " hello" (len=6)，顶栏仅展露 3 个备选替换词 ["hell", "help", "helo"]（activeIndex=-1）
        coord.recordEnglishCommit(
            committedLen = 6,
            words = listOf("hello", "hell", "help", "helo"),
            activeIdx = 0,
            leadingSpace = true
        )
        assertNotNull(barState)
        assertEquals(listOf("hell", "help", "helo"), barState!!.words)
        assertEquals(-1, barState!!.activeIndex)

        // 点击备选 1 ("help") -> 删除旧 6 字符，写入 " help"（保留前导空格），立刻收起顶栏并记录备选纠偏学习
        val repl1 = coord.prepareEnglishReplacement(1)
        assertNotNull(repl1)
        assertEquals(6, repl1!!.first)
        assertEquals(" help", repl1.second)
        assertNull("Selecting an English alternative must immediately dismiss the top bar", barState)
        assertEquals(listOf("help" to true), enConfirmed)

        // 收起后紧接着按退格 -> 依然能一键整词删掉刚换好的 5 字符 (" help")
        assertEquals(5, coord.consumeEnglishBackspaceUndo())
        assertEquals(0, coord.consumeEnglishBackspaceUndo())

        // 仅 2 词时顶栏展示 1 个备选替换词；若直接整词撤销则绝不误学
        coord.recordEnglishCommit(5, listOf("world", "would"), activeIdx = 0, leadingSpace = false)
        assertNotNull(barState)
        assertEquals(listOf("would"), barState!!.words)
        assertEquals(5, coord.consumeEnglishBackspaceUndo())
        assertNull(barState)
        assertEquals(1, enConfirmed.size)

        // 无前导空格（空框起手）替换候选时不乱加空格；连续滑下一词时自动确认上一词学习
        coord.recordEnglishCommit(4, listOf("make", "male"), activeIdx = 0, leadingSpace = false)
        coord.recordEnglishCommit(5, listOf("call", "cal"), activeIdx = 0, leadingSpace = true)
        assertEquals(2, enConfirmed.size)
        assertEquals("make" to false, enConfirmed[1])
        assertEquals(Pair(5, " cal"), coord.prepareEnglishReplacement(0))
        assertNull(barState)
        assertEquals(4, coord.consumeEnglishBackspaceUndo())

        // 仅 1 词时无备选不遮挡顶栏
        coord.recordEnglishCommit(3, listOf("the"), activeIdx = 0, leadingSpace = false)
        assertNull(barState)
    }

    @Test
    fun testEnglishDoubleLetterBeamAndPersonalBigram() {
        val enTrieFile = resolveM3File("m3/assets/moran_en_trie.bin")
        val enTrie = enTrieFile.inputStream().use { MoranBinaryTrie.load(it) }
        val kc = standardQwertyNormalizedCenters()

        // 1) 不画圈直滑 c -> a -> l（无 blank 分隔的连续双字母），启用同帧/无 blank 叠字展开后 "call" 必须压过 "cal"
        fun synthStraight(skeleton: String): FloatArray {
            val seqLen = 64
            val vocabSize = 27
            val lp = FloatArray(seqLen * vocabSize) { -14f }
            for (t in 0 until seqLen) lp[t * vocabSize + 26] = -0.01f
            val step = 48 / maxOf(1, skeleton.length - 1)
            for (i in skeleton.indices) {
                val f = 6 + i * step
                val ci = skeleton[i] - 'a'
                lp[f * vocabSize + 26] = -9f
                lp[f * vocabSize + ci] = -0.03f
            }
            return lp
        }

        for ((skeleton, expected) in listOf("cal" to "call", "god" to "good", "slep" to "sleep")) {
            val lp = synthStraight(skeleton)
            val sIdx = skeleton.first() - 'a'
            val eIdx = skeleton.last() - 'a'
            val res = enTrie.decode(
                logEmissions = lp,
                startX = kc[sIdx * 2], startY = kc[sIdx * 2 + 1],
                endX = kc[eIdx * 2], endY = kc[eIdx * 2 + 1],
                keyCenters = kc,
                beamWidth = 64,
                topK = 4,
                enableOpenSyllable = false,
                doubleLetterPenalty = 0.50,
                sameFrameDoublePenalty = 1.05
            )
            assertTrue("Expected non-empty candidates for $skeleton", res.isNotEmpty())
            assertEquals("Straight-swiped '$skeleton' must rank '$expected' Top-1, got ${res.map { it.code }}", expected, res[0].code)
        }

        // 2) 英文独立个人活词典支持单字母冠词/代词（a -> call）25 秒上下文搭配与 TSV 持久化
        val enLex = MoranPersonalLexicon(
            maxEntries = 1000, maxBonus = 0.65, maxBigrams = 1500, maxBigramBonus = 0.75,
            contextWindowMs = 25_000L, minCodeLen = 1, maxCodeLen = 16
        )
        val t0 = 5_000_000L
        enLex.observeAccepted("a", isOov = false, nowMs = t0)
        enLex.observeAccepted("call", isOov = false, nowMs = t0 + 2_000L)
        enLex.observeAccepted("a", isOov = false, nowMs = t0 + 40_000L)
        val boosted = enLex.scoreBonus("call", nowMs = t0 + 43_000L)
        val unboosted = enLex.scoreBonus("cal", nowMs = t0 + 43_000L)
        assertTrue("Expected 'a call' context boost ($boosted > $unboosted)", boosted > unboosted + 0.35)

        val restored = MoranPersonalLexicon(minCodeLen = 1, maxCodeLen = 16)
        restored.loadTsv(enLex.serializeTsv())
        assertEquals(2, restored.size())
        assertEquals(1, restored.bigramSize())
    }

    @Test
    fun testChineseModeMixedEnglishGateAndZeroFalseTrigger() {
        val cnTrie = resolveM3File("m3/assets/moran_trie_public.bin").inputStream().use { MoranBinaryTrie.load(it) }
        val enTrie = resolveM3File("m3/assets/moran_en_trie.bin").inputStream().use { MoranBinaryTrie.load(it) }

        // 1) 5+ 字母高频词（github / python）声学领先中文库内词 >= 2.0 且不在中文树内 -> 触发并保留原中文 Top-1 作紫边备选
        val cnFake = listOf(
            MoranSwipeCandidate("gorjyb", "gorjyb", -12.0, -14.0, 0),
            MoranSwipeCandidate("gtyb", "沟通", -13.0, -15.0, 0)
        )
        val enGit = listOf(MoranSwipeCandidate("github", "GitHub", -2.5, -4.0, 0))
        val mergedGit = MoranMixedEnglishHelper.mergeIfTriggered(cnFake, enGit, cnTrie, enTrie, topK = 5)
        assertEquals("github", mergedGit[0].code)
        assertEquals("GitHub", mergedGit[0].preview)
        assertTrue((mergedGit[0].flags and MoranBinaryTrie.FLAG_MIXED_EN) != 0)
        assertEquals("Original CN Top-1 must stay as alt chip", "gorjyb", mergedGit[1].code)

        // 2) 4 字母合法双拼撞车（veto = ve+to, 低词频 lw~1.21, diff=+3.71）严禁误触发
        val cnVeto = listOf(MoranSwipeCandidate("veo", "这", -2.0, -4.0, 0))
        val enVeto = listOf(MoranSwipeCandidate("veto", "veto", -0.1, -0.29, 0))
        val mergedVeto = MoranMixedEnglishHelper.mergeIfTriggered(cnVeto, enVeto, cnTrie, enTrie, topK = 5)
        assertEquals("4-letter ZRM collision 'veto' must NOT hijack Chinese", "veo", mergedVeto[0].code)

        // 3) 英文词本身已存在于中文前缀树（如 code）必须放行给中文，绝不误杀
        assertNotNull("Sanity: 'code' exists in CN trie", cnTrie.lookupPreview("code"))
        val cnCode = listOf(MoranSwipeCandidate("code", "错的", -3.0, -5.0, 0))
        val enCode = listOf(MoranSwipeCandidate("code", "code", -0.1, -1.0, 0))
        val mergedCode = MoranMixedEnglishHelper.mergeIfTriggered(cnCode, enCode, cnTrie, enTrie, topK = 5)
        assertEquals("code", mergedCode[0].code)
        assertEquals(0, mergedCode[0].flags and MoranBinaryTrie.FLAG_MIXED_EN)

        // 4) 中文态误混入的 3 字母短词绝不触发
        val enShort = listOf(MoranSwipeCandidate("the", "the", 2.0, -0.2, 0))
        val mergedShort = MoranMixedEnglishHelper.mergeIfTriggered(cnFake, enShort, cnTrie, enTrie, topK = 5)
        assertEquals("gorjyb", mergedShort[0].code)
    }

    @Test
    fun testOctagramEncodingSyntheticGramAndCrossCodeRerank() {
        // 1) 1:1 校验 librime-octagram 变长编码（ASCII、常规 CJK、低字节 0x00 如 U+4E00 '一'）
        assertArrayEquals(byteArrayOf(0x61, 0x24), MoranOctagramScorer.encode("a$"))
        // '一' = 0x4E00 -> (0xE1, (0x4E + 0x40)=0x8E)
        assertArrayEquals(byteArrayOf(0xE1.toByte(), 0x8E.toByte()), MoranOctagramScorer.encode("一"))
        // '在' = 0x5728 -> (0x57 + 0x40 = 0x97, 0x28)
        val zaiEnc = MoranOctagramScorer.encode("在")
        assertArrayEquals(byteArrayOf(0x97.toByte(), 0x28), zaiEnc)
        val phraseEnc = MoranOctagramScorer.encode("不在意")
        assertEquals(3, MoranOctagramScorer.unicodeLen(phraseEnc, phraseEnc.size))
        assertEquals(2, MoranOctagramScorer.nextPos(phraseEnc, 0))

        // 2) 光标前汉字上下文提取：遇标点/空格/换行/英文立刻截断，不跨句污染
        assertEquals("今天晚上", MoranOctagramScorer.extractTrailingCjkContext("你好，今天晚上", 6))
        assertEquals("", MoranOctagramScorer.extractTrailingCjkContext("今天很开心。", 6))
        assertEquals("", MoranOctagramScorer.extractTrailingCjkContext("hello ", 6))
        assertEquals("明天", MoranOctagramScorer.extractTrailingCjkContext("hello明天", 6))
        assertEquals("一二三四五六", MoranOctagramScorer.extractTrailingCjkContext("零一二三四五六", 6))

        // 3) 构造合法的迷你 Rime::Grammar/1.0 Darts-clone 二进制测试夹具：
        //    存入三条搭配：
        //      "不在"   -> 15.2751 (半截前缀高分！测试整词优先不被半截盖死)
        //      "不在意" -> 12.6364
        //      "不在于" ->  8.9781
        //      "不看"   -> 16.0000 (单字高频搭配，测试禁止单字反杀多字词)
        val entries = listOf(
            MoranOctagramScorer.encode("不在") to 152751,
            MoranOctagramScorer.encode("不在意") to 126364,
            MoranOctagramScorer.encode("不在于") to 89781,
            MoranOctagramScorer.encode("不看") to 160000
        )
        // 简单无冲突 Darts-clone 数组构造器（每个节点单独分配不重叠的 256 槽位，完全满足 Darts 遍历语义）
        class Node {
            val children = LinkedHashMap<Int, Node>()
            var leafVal: Int? = null
            var pos: Int = 0
            var base: Int = 0
        }
        val root = Node()
        for ((bytes, v) in entries) {
            var cur = root
            for (b in bytes) {
                val bi = b.toInt() and 0xFF
                cur = cur.children.getOrPut(bi) { Node() }
            }
            cur.leafVal = v
        }
        val allNodes = ArrayList<Node>()
        fun collect(n: Node) {
            allNodes.add(n)
            for (c in n.children.values) collect(c)
        }
        collect(root)
        var nextBlock = 1
        for (n in allNodes) {
            if (n.children.isNotEmpty() || n.leafVal != null) {
                val base = nextBlock shl 8
                n.base = base
                nextBlock++
            }
        }
        val arrSize = nextBlock shl 8
        val units = IntArray(arrSize)
        fun encodeUnit(nodePos: Int, labelByte: Int, hasLeaf: Boolean, base: Int): Int {
            val off = nodePos xor base
            assertTrue("offset must fit without shift", off < (1 shl 22))
            return (off shl 10) or (if (hasLeaf) (1 shl 8) else 0) or (labelByte and 0xFF)
        }
        units[0] = encodeUnit(0, 0, root.leafVal != null, root.base)
        fun fill(n: Node) {
            if (n.leafVal != null) {
                units[n.base] = (1 shl 31) or (n.leafVal!! and 0x7FFFFFFF)
            }
            for ((bi, child) in n.children) {
                val cPos = n.base xor bi
                child.pos = cPos
                val childBase = if (child.children.isNotEmpty() || child.leafVal != null) child.base else cPos
                units[cPos] = encodeUnit(cPos, bi, child.leafVal != null, childBase)
                fill(child)
            }
        }
        fill(root)

        val tmpDir = java.nio.file.Files.createTempDirectory("moran_gram_test_").toFile()
        try {
            val gramFile = java.io.File(tmpDir, "zh-hans-t-essay-bgw.gram")
            val bb = java.nio.ByteBuffer.allocate(44 + arrSize * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            val magic = "Rime::Grammar/1.0".toByteArray(Charsets.US_ASCII)
            bb.put(magic)
            bb.position(32)
            bb.putInt(0)       // db_checksum
            bb.putInt(arrSize) // double_array_size
            bb.putInt(4)       // relative offset from byte 40 -> byte 44
            for (u in units) bb.putInt(u)
            gramFile.writeBytes(bb.array())

            // 验证 discoverGramFile 优先选择词级 bgw 而非字级 bgc
            val bgcDummy = java.io.File(tmpDir, "zh-hans-t-essay-bgc.gram").apply { writeBytes(ByteArray(128)) }
            assertEquals(gramFile.name, MoranOctagramScorer.discoverGramFile(tmpDir)?.name)
            // 损坏/截断文件必须安全返回 null 绝不崩溃
            assertNull(MoranOctagramScorer.open(bgcDummy))

            MoranOctagramScorer.open(gramFile)!!.use { scorer ->
                assertFalse(scorer.isCharLevelGram)
                // 原版前缀 max 会被 "不在"(15.2751) 盖平；整词优先必须精确拉开 +3.658 分！
                val rawYi = scorer.queryRaw("我不", "在意")
                val rawYu = scorer.queryRaw("我不", "在于")
                assertEquals(rawYi, rawYu, 1e-4)

                val wwYi = scorer.queryWholeWord("我不", "在意", minColloc = 3)
                val wwYu = scorer.queryWholeWord("我不", "在于", minColloc = 3)
                assertEquals(0.6364, wwYi, 1e-3)
                assertEquals(-3.0219, wwYu, 1e-3)
                assertTrue("Whole-word priority must separate 在意 vs 在于 by ~3.66", wwYi - wwYu > 3.5)

                // 胶着声学分（差 0.40）经 .gram 跨码重排翻盘选对「在意」；同时禁止单字「看」靠高搭配反杀双字词
                val tied = listOf(
                    MoranSwipeCandidate("zayu", "在于", -5.00, -6.00, 0),
                    MoranSwipeCandidate("zayi", "在意", -5.40, -6.40, 0),
                    MoranSwipeCandidate("kj", "看", -5.20, -6.20, 0)
                )
                val reranked = scorer.rerankCandidates(tied, "我不", marginGate = 2.5, gramWeight = 0.22)
                assertEquals("Context '我不' must promote '在意' over '在于' and block single-char '看'", "zayi", reranked[0].code)

                // 声学分差超过门控 (>= 2.5) 时严禁干预原排序
                val clear = listOf(
                    MoranSwipeCandidate("zayu", "在于", -2.00, -3.00, 0),
                    MoranSwipeCandidate("zayi", "在意", -5.00, -6.00, 0)
                )
                val kept = scorer.rerankCandidates(clear, "我不", marginGate = 2.5, gramWeight = 0.22)
                assertEquals("zayu", kept[0].code)
            }
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun testCleanEnglishTrieAndOpenEnglishFreeSwipe() {
        val enTrieFile = resolveM3File("m3/assets/moran_en_trie.bin")
        val enTrie = enTrieFile.inputStream().use { MoranBinaryTrie.load(it) }

        // 1) 脏两字母缩写与法/德/西外语污染词必须彻底清零
        for (garbage in listOf("se", "de", "ar", "sa", "te", "wo", "ca", "la", "el", "ilo", "notre", "nos", "ser", "des", "les", "une", "von", "mit")) {
            assertNull("Garbage token '$garbage' must be stripped from English trie", enTrie.lookupPreview(garbage))
        }
        // 2) 纯正英语常用词、屈折变化与现代词必须完好
        assertEquals("see", enTrie.lookupPreview("see"))
        assertEquals("note", enTrie.lookupPreview("note"))
        assertEquals("now", enTrie.lookupPreview("now"))
        assertEquals("years", enTrie.lookupPreview("years"))
        assertEquals("problems", enTrie.lookupPreview("problems"))
        assertEquals("don't", enTrie.lookupPreview("dont"))
        assertEquals("Gboard", enTrie.lookupPreview("gboard"))
        assertEquals("cin", enTrie.lookupPreview("cin"))
        assertNull("OOV probe 'myvar' should not be in dictionary", enTrie.lookupPreview("myvar"))

        // 3) 门控无词典英文自由拼写副轨：遇到词表外生词 "myvar" 声学碾压时必须直出 Top-1
        val kc = standardQwertyNormalizedCenters()
        val seqLen = 64
        val vocabSize = 27
        val lp = FloatArray(seqLen * vocabSize) { -14f }
        for (t in 0 until seqLen) lp[t * vocabSize + 26] = -0.005f
        val target = "myvar"
        val frames = intArrayOf(6, 18, 30, 42, 54)
        for (i in target.indices) {
            val f = frames[i]
            val c = target[i] - 'a'
            lp[f * vocabSize + 26] = -10f
            lp[f * vocabSize + c] = -0.02f
        }
        val res = enTrie.decode(
            logEmissions = lp,
            seqLen = seqLen,
            vocabSize = vocabSize,
            startX = kc[('m' - 'a') * 2],
            startY = kc[('m' - 'a') * 2 + 1],
            endX = kc[('r' - 'a') * 2],
            endY = kc[('r' - 'a') * 2 + 1],
            keyCenters = kc,
            beamWidth = 64,
            topK = 4,
            enableOpenSyllable = false,
            enableOpenEnglish = true
        )
        assertTrue(res.isNotEmpty())
        assertEquals("Open English free-swipe should rescue OOV word 'myvar' at Top-1", "myvar", res[0].preview)
    }

    @Test
    fun testFourEdgeCancelZoneHysteresisAndLongPressLockGuard() {
        // 模拟 77% 单手靠右键盘字母区：left=250, top=0, right=1080, bottom=540, keyW=83, keyH=180
        val left = 250f; val top = 0f; val right = 1080f; val bottom = 540f
        val kw = 83f; val kh = 180f

        // 1) 字母区内部与边缘微飘绝不误取消
        assertFalse(MoranSwipeGestureController.computeCancelArmed(600f, 270f, left, top, right, bottom, kw, kh, false))
        assertFalse(MoranSwipeGestureController.computeCancelArmed(left - 20f, 100f, left, top, right, bottom, kw, kh, false))
        assertFalse(MoranSwipeGestureController.computeCancelArmed(600f, bottom + 40f, left, top, right, bottom, kw, kh, false))

        // 2) 四周越界（上工具栏 / 下空格行 / 左留白 / 右越界）全部自动触发取消
        assertTrue(MoranSwipeGestureController.computeCancelArmed(600f, top - kh * 0.30f, left, top, right, bottom, kw, kh, false))
        assertTrue(MoranSwipeGestureController.computeCancelArmed(600f, bottom + kh * 0.40f, left, top, right, bottom, kw, kh, false))
        assertTrue(MoranSwipeGestureController.computeCancelArmed(left - kw * 0.45f, 250f, left, top, right, bottom, kw, kh, false))
        assertTrue(MoranSwipeGestureController.computeCancelArmed(right + kw * 0.45f, 250f, left, top, right, bottom, kw, kh, false))

        // 3) 迟滞防抖：已取消后稍微缩回但仍贴边保持取消态，真正退回安全内框才恢复
        assertTrue(MoranSwipeGestureController.computeCancelArmed(600f, top - kh * 0.15f, left, top, right, bottom, kw, kh, true))
        assertFalse(MoranSwipeGestureController.computeCancelArmed(600f, top + 10f, left, top, right, bottom, kw, kh, true))

        // 4) 长按锁：快速起滑（90ms）不锁定；原地长按接近 Fcitx5 longPressDelay（300ms）立刻锁定防打断
        assertFalse(MoranSwipeGestureController.shouldLockLongPress(90L, 300L))
        assertTrue(MoranSwipeGestureController.shouldLockLongPress(285L, 300L))
        assertTrue(MoranSwipeGestureController.shouldLockLongPress(350L, 300L))
    }

    @Test
    fun testPersonalLexiconAndSwipeBiasResetIndependently() {
        val lex = MoranPersonalLexicon()
        val tapBias = MoranOnlineBiasTracker()
        val swipeBias = MoranSwipeBiasTracker()
        val kc = standardQwertyNormalizedCenters()

        lex.observeAltSelected("lznk", isOov = true)
        tapBias.observeCleanTap(TapBiasBucket.Right, 0.10, 0.08)
        swipeBias.observeConfirmedSwipe(
            TapBiasBucket.Right, "womn",
            kc[('w' - 'a') * 2] + 0.04, kc[('w' - 'a') * 2 + 1],
            kc[('n' - 'a') * 2] + 0.04, kc[('n' - 'a') * 2 + 1],
            kc, doubleArrayOf(0.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 0.0)
        )

        // 只重置偏置 -> 活词典必须完好无损
        tapBias.resetAll()
        swipeBias.resetAll()
        assertEquals(0, tapBias.get(TapBiasBucket.Right).sampleCount)
        assertEquals(0, swipeBias.get(TapBiasBucket.Right).sampleCount)
        assertTrue(lex.isKnownOovWord("lznk"))
        assertEquals(1, lex.size())

        // 单独清空活词典
        lex.resetAll()
        assertEquals(0, lex.size())
    }

    @Test
    fun testZeroGcFlatBeamDecodeThroughput() {
        val trieFile = resolveM3File("m3/assets/moran_trie_public.bin")
        val trie = trieFile.inputStream().use { MoranBinaryTrie.load(it) }
        val kc = standardQwertyNormalizedCenters()
        val seqLen = 64
        val vocabSize = 27
        val lp = FloatArray(seqLen * vocabSize) { -12f }
        for (t in 0 until seqLen) lp[t * vocabSize + 26] = -0.02f
        val target = "womn"
        val frames = intArrayOf(6, 20, 38, 54)
        for (i in target.indices) {
            val f = frames[i]
            val c = target[i] - 'a'
            lp[f * vocabSize + 26] = -6f
            lp[f * vocabSize + c] = -0.15f
            lp[f * vocabSize + ((c + 1) % 26)] = -2.2f
            lp[f * vocabSize + ((c + 25) % 26)] = -2.4f
        }
        // 预热 JIT
        repeat(40) {
            val res = trie.decode(
                logEmissions = lp,
                seqLen = seqLen,
                vocabSize = vocabSize,
                startX = kc[('w' - 'a') * 2],
                startY = kc[('w' - 'a') * 2 + 1],
                endX = kc[('n' - 'a') * 2],
                endY = kc[('n' - 'a') * 2 + 1],
                keyCenters = kc,
                beamWidth = 64,
                topK = 5,
                enableOpenSyllable = true
            )
            assertTrue(res.isNotEmpty())
            assertEquals("womn", res[0].code)
        }
        val runs = 120
        val t0 = System.nanoTime()
        repeat(runs) {
            trie.decode(
                logEmissions = lp,
                seqLen = seqLen,
                vocabSize = vocabSize,
                startX = kc[('w' - 'a') * 2],
                startY = kc[('w' - 'a') * 2 + 1],
                endX = kc[('n' - 'a') * 2],
                endY = kc[('n' - 'a') * 2 + 1],
                keyCenters = kc,
                beamWidth = 64,
                topK = 5,
                enableOpenSyllable = true
            )
        }
        val avgMs = (System.nanoTime() - t0) / 1_000_000.0 / runs
        println("ZERO_GC_FLAT_BEAM_AVG_MS=${"%.3f".format(avgMs)}")
        assertTrue("Flat zero-GC beam decode should stay fast (< 15ms on CI JVM), got $avgMs", avgMs < 15.0)
    }

    @Test
    fun testSyllableBigramPriorForOpenSyllables() {
        val trieFile = resolveM3File("m3/assets/moran_trie_public.bin")
        val trie = trieFile.inputStream().use { MoranBinaryTrie.load(it) }
        assertTrue("Chinese Moran trie must build non-empty syllable bigram table", trie.syllableBigramNonZeroPairs > 40_000)
        // 真实口语/自由短语的音节转移分必须显著高于胡拼双拼
        val scoreReal1 = trie.syllableBigramBonus("kjzixi") // 看仔细
        val scoreReal2 = trie.syllableBigramBonus("xnwfqu") // 新闻区
        val scoreJunk1 = trie.syllableBigramBonus("qzqp")
        val scoreJunk2 = trie.syllableBigramBonus("vzzq")
        assertTrue("Real phrase 'kjzixi' ($scoreReal1) must outrank nonsense 'qzqp' ($scoreJunk1)", scoreReal1 > scoreJunk1 + 0.25)
        assertTrue("Real phrase 'xnwfqu' ($scoreReal2) must outrank nonsense 'vzzq' ($scoreJunk2)", scoreReal2 > scoreJunk2 + 0.25)

        // 英文前缀树 numSyllables == 0，不构建音节表，零内存开销
        val enTrieFile = resolveM3File("m3/assets/moran_en_trie.bin")
        if (enTrieFile.isFile) {
            val enTrie = enTrieFile.inputStream().use { MoranBinaryTrie.load(it) }
            assertEquals(0, enTrie.syllableBigramNonZeroPairs)
            assertEquals(0.0, enTrie.syllableBigramBonus("hello"), 1e-9)
        }
    }

    @Test
    fun testPersonalLexiconBigramContextAndTsvCompat() {
        val lex = MoranPersonalLexicon()
        // 1) 向后兼容旧版无 B 前缀 TSV
        lex.loadTsv("womn\t2.500\t0\t10\nlznk\t1.800\t1\t11\n")
        assertEquals(2, lex.size())
        assertEquals(0, lex.bigramSize())
        assertTrue(lex.isKnownOovWord("lznk"))

        // 2) 连续提交同一上下文窗口（10s 内）形成个人双词搭配
        val t0 = 1_000_000L
        lex.observeAccepted("jntm", isOov = false, nowMs = t0)
        lex.observeAccepted("tmqi", isOov = false, nowMs = t0 + 3_000L)
        assertEquals(1, lex.bigramSize())

        // 刚提交 jntm 后，tmqi 享受一元 + 二元上下文双重加分；超时 30s 或 resetContext 后二元加分自动撤回
        lex.observeAccepted("jntm", isOov = false, nowMs = t0 + 40_000L)
        val withCtx = lex.scoreBonus("tmqi", nowMs = t0 + 45_000L)
        val afterTimeout = lex.scoreBonus("tmqi", nowMs = t0 + 70_000L)
        assertTrue("Context bigram must boost score ($withCtx > $afterTimeout)", withCtx > afterTimeout + 0.20)

        lex.resetContext()
        val afterResetCtx = lex.scoreBonus("tmqi", nowMs = t0 + 45_000L)
        assertEquals(afterTimeout, afterResetCtx, 1e-6)

        // 3) TSV 持久化往返保留一元与二元，一键 resetAll 彻底清零
        val tsv = lex.serializeTsv()
        assertTrue(tsv.contains("B\tjntm\ttmqi\t"))
        val lex2 = MoranPersonalLexicon()
        lex2.loadTsv(tsv)
        assertEquals(lex.size(), lex2.size())
        assertEquals(1, lex2.bigramSize())
        lex2.resetAll()
        assertEquals(0, lex2.size())
        assertEquals(0, lex2.bigramSize())
    }

    @Test
    fun testPackageImporterZipStripsPrefixFiltersJunkAndWritesDefault() {
        val tmpDir = java.nio.file.Files.createTempDirectory("moran_zip_test_").toFile()
        try {
            val zipFile = java.io.File(tmpDir, "moran-zrm.zip")
            java.util.zip.ZipOutputStream(zipFile.outputStream()).use { zos ->
                fun put(name: String, body: String) {
                    zos.putNextEntry(java.util.zip.ZipEntry(name))
                    zos.write(body.toByteArray(Charsets.UTF_8))
                    zos.closeEntry()
                }
                put("rime-moran-main/moran.schema.yaml", "schema:\n  schema_id: moran\n")
                put("rime-moran-main/moran.base.dict.yaml", "name: moran.base\n...\n")
                put("rime-moran-main/lua/moran_aux.lua", "-- lua\n")
                put("rime-moran-main/weasel.custom.yaml", "patch: {}\n")
                put("rime-moran-main/installation.yaml", "distribution_code_name: Weasel\n")
                put("rime-moran-main/build/moran.prism.bin", "stale")
                put("rime-moran-main/moran.userdb/000001.ldb", "userdb")
                put("../evil_escape.yaml", "zip slip attempt")
                put("__MACOSX/._moran.schema.yaml", "junk")
            }

            val rimeDir = java.io.File(tmpDir, "rime")
            val staleBuild = java.io.File(rimeDir, "build")
            staleBuild.mkdirs()
            java.io.File(staleBuild, "old.bin").writeText("old")

            val res = MoranPackageImporter.importFromTempFile(
                displayName = "moran-zrm.zip",
                tempFile = zipFile,
                rimeDir = rimeDir,
                swipeDir = java.io.File(tmpDir, "swipe")
            )
            assertEquals(MoranPackageImporter.ImportKind.MORAN_ZIP, res.kind)
            assertEquals(3, res.importedFiles)
            assertTrue(res.hasMoranSchema)
            assertTrue(res.wroteDefaultCustom)
            assertTrue(java.io.File(rimeDir, "moran.schema.yaml").isFile)
            assertTrue(java.io.File(rimeDir, "lua/moran_aux.lua").isFile)
            assertTrue(java.io.File(rimeDir, "default.custom.yaml").readText().contains("schema: moran"))
            assertFalse(java.io.File(rimeDir, "weasel.custom.yaml").exists())
            assertFalse(java.io.File(rimeDir, "installation.yaml").exists())
            assertFalse(java.io.File(rimeDir, "build").exists())
            assertFalse(java.io.File(tmpDir, "evil_escape.yaml").exists())
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun testPackageImporterGramOnnxAndTriesMagicValidation() {
        val tmpDir = java.nio.file.Files.createTempDirectory("moran_asset_test_").toFile()
        try {
            val rimeDir = java.io.File(tmpDir, "rime")
            val swipeDir = java.io.File(tmpDir, "swipe")

            // 1) .gram 语法模型原名导入
            val gram = java.io.File(tmpDir, "wanxiang-lts-zh-hans.gram")
            gram.writeBytes(ByteArray(2048) { 0x42 })
            val gramRes = MoranPackageImporter.importFromTempFile(gram.name, gram, rimeDir, swipeDir)
            assertEquals(MoranPackageImporter.ImportKind.GRAM_MODEL, gramRes.kind)
            assertTrue(java.io.File(rimeDir, "wanxiang-lts-zh-hans.gram").isFile)

            // 2) 真实中/英 MRTRIE01 自动分流
            val cnTrieSrc = resolveM3File("m3/assets/moran_trie_public.bin")
            val cnRes = MoranPackageImporter.importFromTempFile("custom_any_name.bin", cnTrieSrc, rimeDir, swipeDir)
            assertEquals(MoranPackageImporter.ImportKind.CN_TRIE, cnRes.kind)
            assertEquals("moran_trie.bin", cnRes.targetFileName)
            assertTrue(java.io.File(swipeDir, "moran_trie.bin").isFile)

            val enTrieSrc = resolveM3File("m3/assets/moran_en_trie.bin")
            if (enTrieSrc.isFile) {
                val enRes = MoranPackageImporter.importFromTempFile("any_en.bin", enTrieSrc, rimeDir, swipeDir)
                assertEquals(MoranPackageImporter.ImportKind.EN_TRIE, enRes.kind)
                assertEquals("en_trie.bin", enRes.targetFileName)
                assertTrue(java.io.File(swipeDir, "en_trie.bin").isFile)
            }

            // 3) 非法魔数 .bin 必须拒绝
            val badBin = java.io.File(tmpDir, "bad.bin")
            badBin.writeBytes(ByteArray(128) { 0x11 })
            var rejected = false
            try {
                MoranPackageImporter.importFromTempFile("bad.bin", badBin, rimeDir, swipeDir)
            } catch (_: IllegalArgumentException) {
                rejected = true
            }
            assertTrue("Invalid magic .bin must be rejected", rejected)
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun testPackageImporterMobileCustomYamlBackupAndApply() {
        val tmpDir = java.nio.file.Files.createTempDirectory("moran_custom_test_").toFile()
        try {
            val rimeDir = java.io.File(tmpDir, "rime")
            rimeDir.mkdirs()
            val existing = java.io.File(rimeDir, "moran.custom.yaml")
            existing.writeText("patch:\n  custom_user_opt: true\n", Charsets.UTF_8)
            val buildDir = java.io.File(rimeDir, "build").apply { mkdirs() }
            java.io.File(buildDir, "moran.schema.yaml").writeText("stale")

            val backup = MoranPackageImporter.applyMobileMoranCustomYaml(rimeDir)
            assertNotNull("Existing user moran.custom.yaml must be backed up first", backup)
            assertTrue(backup!!.isFile)
            assertTrue(backup.readText().contains("custom_user_opt: true"))
            assertTrue(existing.readText().contains("enable_word_filter"))
            assertFalse("Stale build cache must be cleared", buildDir.exists())
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun testLandscapeAndTabletOneHandedLayout() {
        // 1) 竖屏下限保持 60% 不退化
        val portPad = MoranOneHandedLayout.computePaddingPx(
            screenWidthPx = 1080,
            mode = org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Right,
            widthPercent = 40,
            horizontalBiasPercent = 100,
            defaultSidePaddingPx = 0,
            minSideBarWidthPx = 100,
            isLandscape = false
        )
        assertEquals(432, portPad.leftPadPx) // 1080 * (1 - 0.60)
        assertEquals(0, portPad.rightPadPx)
        assertTrue(portPad.showLeftSideBar)

        // 2) 平板横屏 2560px 允许缩窄至 32%（靠右 / 居中 / 靠左），侧边栏自动匹配留白侧
        val tabRight = MoranOneHandedLayout.computePaddingPx(
            screenWidthPx = 2560,
            mode = org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Right,
            widthPercent = 42,
            horizontalBiasPercent = 100,
            defaultSidePaddingPx = 0,
            minSideBarWidthPx = 88,
            isLandscape = true
        )
        val expectedKbd = Math.round(2560 * 0.42f)
        assertEquals(2560 - expectedKbd, tabRight.leftPadPx)
        assertEquals(0, tabRight.rightPadPx)
        assertTrue(tabRight.showLeftSideBar)
        assertFalse(tabRight.showRightSideBar)

        val tabMin = MoranOneHandedLayout.computePaddingPx(
            screenWidthPx = 2560,
            mode = org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Left,
            widthPercent = 20, // 钳制在 32%
            horizontalBiasPercent = 0,
            defaultSidePaddingPx = 0,
            minSideBarWidthPx = 88,
            isLandscape = true
        )
        assertEquals(0, tabMin.leftPadPx)
        assertEquals(2560 - Math.round(2560 * 0.32f), tabMin.rightPadPx)
        assertTrue(tabMin.showRightSideBar)

        // 3) 横屏拖拽矩形反推几何参数：支持 38% 宽度与 62% 横屏高度
        val geom = MoranOneHandedLayout.rectToGeometry(
            left = 2560f * 0.62f,
            right = 2560f,
            top = 1600f - (1600f * 0.62f + 120f),
            bottom = 1600f,
            screenWidthPx = 2560,
            heightBasePx = 1600,
            barHeightPx = 120,
            bottomAnchorY = 1600f,
            density = 2.0f,
            isLandscape = true
        )
        assertEquals(org.fcitx.fcitx5.android.input.keyboard.OneHandedMode.Right, geom.mode)
        assertEquals(38, geom.widthPercent)
        assertEquals(62, geom.heightPercent)
        assertEquals(100, geom.horizontalBiasPercent)
    }
}
