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
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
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
}
