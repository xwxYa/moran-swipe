/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4 — 单手自由布局数学模型（宽度/高度/水平偏移/底部抬升、左右镜像与边缘磁吸）
 */
package org.fcitx.fcitx5.android.input.moran

import org.fcitx.fcitx5.android.input.keyboard.OneHandedMode
import kotlin.math.abs
import kotlin.math.roundToInt

data class OneHandedGeometry(
    val mode: OneHandedMode,
    val widthPercent: Int,
    val heightPercent: Int,
    val horizontalBiasPercent: Int,
    val bottomPaddingDp: Int
)

data class OneHandedPaddingPx(
    val leftPadPx: Int,
    val rightPadPx: Int,
    val showLeftSideBar: Boolean,
    val showRightSideBar: Boolean
)

data class SnapResult(
    val left: Float,
    val right: Float,
    val top: Float,
    val bottom: Float,
    val snappedEdgeId: Int
)

object MoranOneHandedLayout {

    const val DEFAULT_WIDTH_PERCENT = 83
    const val DEFAULT_HEIGHT_PERCENT = 30
    const val DEFAULT_LANDSCAPE_WIDTH_PERCENT = 52
    const val DEFAULT_LANDSCAPE_HEIGHT_PERCENT = 55
    const val DEFAULT_HORIZONTAL_BIAS_RIGHT = 100
    const val DEFAULT_HORIZONTAL_BIAS_LEFT = 0
    const val DEFAULT_BOTTOM_PADDING_DP = 0

    const val MIN_WIDTH_PERCENT = 60
    const val MIN_LANDSCAPE_WIDTH_PERCENT = 32
    const val MAX_ONE_HANDED_WIDTH_PERCENT = 97
    const val FULL_WIDTH_SNAP_PERCENT = 98

    const val MIN_HEIGHT_PERCENT = 18
    const val MAX_HEIGHT_PERCENT = 52
    const val MIN_LANDSCAPE_HEIGHT_PERCENT = 28
    const val MAX_LANDSCAPE_HEIGHT_PERCENT = 72

    const val MIN_BOTTOM_PADDING_DP = 0
    const val MAX_BOTTOM_PADDING_DP = 100

    const val SNAP_NONE = 0
    const val SNAP_LEFT = 1
    const val SNAP_RIGHT = 2
    const val SNAP_CENTER_X = 3
    const val SNAP_FULL_WIDTH = 4
    const val SNAP_BOTTOM_ZERO = 5

    fun minWidthPercent(isLandscape: Boolean): Int =
        if (isLandscape) MIN_LANDSCAPE_WIDTH_PERCENT else MIN_WIDTH_PERCENT

    fun minHeightPercent(isLandscape: Boolean): Int =
        if (isLandscape) MIN_LANDSCAPE_HEIGHT_PERCENT else MIN_HEIGHT_PERCENT

    fun maxHeightPercent(isLandscape: Boolean): Int =
        if (isLandscape) MAX_LANDSCAPE_HEIGHT_PERCENT else MAX_HEIGHT_PERCENT

    fun defaultWidthPercent(isLandscape: Boolean): Int =
        if (isLandscape) DEFAULT_LANDSCAPE_WIDTH_PERCENT else DEFAULT_WIDTH_PERCENT

    fun defaultGeometry(isLandscape: Boolean = false): OneHandedGeometry = OneHandedGeometry(
        mode = OneHandedMode.Right,
        widthPercent = defaultWidthPercent(isLandscape),
        heightPercent = if (isLandscape) DEFAULT_LANDSCAPE_HEIGHT_PERCENT else DEFAULT_HEIGHT_PERCENT,
        horizontalBiasPercent = DEFAULT_HORIZONTAL_BIAS_RIGHT,
        bottomPaddingDp = DEFAULT_BOTTOM_PADDING_DP
    )

    fun computePaddingPx(
        screenWidthPx: Int,
        mode: OneHandedMode,
        widthPercent: Int,
        horizontalBiasPercent: Int,
        defaultSidePaddingPx: Int,
        minSideBarWidthPx: Int,
        isLandscape: Boolean = false
    ): OneHandedPaddingPx {
        if (screenWidthPx <= 0 || mode == OneHandedMode.Off) {
            return OneHandedPaddingPx(
                leftPadPx = defaultSidePaddingPx,
                rightPadPx = defaultSidePaddingPx,
                showLeftSideBar = false,
                showRightSideBar = false
            )
        }
        val clampedW = widthPercent.coerceIn(minWidthPercent(isLandscape), MAX_ONE_HANDED_WIDTH_PERCENT)
        val kbdW = (screenWidthPx * clampedW / 100f).roundToInt().coerceIn(1, screenWidthPx)
        val freeW = (screenWidthPx - kbdW).coerceAtLeast(0)
        val bias = horizontalBiasPercent.coerceIn(0, 100)
        val leftPad = (freeW * bias / 100f).roundToInt().coerceIn(0, freeW)
        val rightPad = (freeW - leftPad).coerceAtLeast(0)

        val showLeft = leftPad >= minSideBarWidthPx && leftPad >= rightPad
        val showRight = !showLeft && rightPad >= minSideBarWidthPx
        return OneHandedPaddingPx(
            leftPadPx = leftPad,
            rightPadPx = rightPad,
            showLeftSideBar = showLeft,
            showRightSideBar = showRight
        )
    }

    fun flipHand(mode: OneHandedMode, horizontalBiasPercent: Int): Pair<OneHandedMode, Int> {
        val flippedBias = (100 - horizontalBiasPercent.coerceIn(0, 100)).coerceIn(0, 100)
        return when (mode) {
            OneHandedMode.Right -> OneHandedMode.Left to flippedBias.coerceAtMost(49)
            OneHandedMode.Left -> OneHandedMode.Right to flippedBias.coerceAtLeast(51)
            OneHandedMode.Off -> OneHandedMode.Right to DEFAULT_HORIZONTAL_BIAS_RIGHT
        }
    }

    /** 从全宽一键恢复单手时，依据上次记录的水平偏移自动还原左手或右手模式。 */
    fun restoreOneHandedMode(horizontalBiasPercent: Int): OneHandedMode {
        return if (horizontalBiasPercent.coerceIn(0, 100) < 50) {
            OneHandedMode.Left
        } else {
            OneHandedMode.Right
        }
    }

    fun rectToGeometry(
        left: Float,
        right: Float,
        top: Float,
        bottom: Float,
        screenWidthPx: Int,
        heightBasePx: Int,
        barHeightPx: Int,
        bottomAnchorY: Float,
        density: Float,
        isLandscape: Boolean = false
    ): OneHandedGeometry {
        val minW = minWidthPercent(isLandscape)
        val minH = minHeightPercent(isLandscape)
        val maxH = maxHeightPercent(isLandscape)
        val sw = screenWidthPx.coerceAtLeast(1).toFloat()
        val rawWidthPct = ((right - left) / sw * 100f).roundToInt().coerceIn(minW, 100)

        val bodyH = (bottom - top - barHeightPx).coerceAtLeast(1f)
        val hb = heightBasePx.coerceAtLeast(1).toFloat()
        val heightPct = (bodyH / hb * 100f).roundToInt().coerceIn(minH, maxH)

        val bottomOffsetPx = (bottomAnchorY - bottom).coerceAtLeast(0f)
        val bottomDp = (bottomOffsetPx / density.coerceAtLeast(0.5f)).roundToInt()
            .coerceIn(MIN_BOTTOM_PADDING_DP, MAX_BOTTOM_PADDING_DP)

        if (rawWidthPct >= FULL_WIDTH_SNAP_PERCENT) {
            return OneHandedGeometry(
                mode = OneHandedMode.Off,
                widthPercent = defaultWidthPercent(isLandscape),
                heightPercent = heightPct,
                horizontalBiasPercent = DEFAULT_HORIZONTAL_BIAS_RIGHT,
                bottomPaddingDp = bottomDp
            )
        }

        val widthPct = rawWidthPct.coerceIn(minW, MAX_ONE_HANDED_WIDTH_PERCENT)
        val freeW = (sw - (right - left)).coerceAtLeast(1f)
        val biasPct = (left.coerceIn(0f, freeW) / freeW * 100f).roundToInt().coerceIn(0, 100)
        val mode = if (biasPct >= 50) OneHandedMode.Right else OneHandedMode.Left
        return OneHandedGeometry(
            mode = mode,
            widthPercent = widthPct,
            heightPercent = heightPct,
            horizontalBiasPercent = biasPct,
            bottomPaddingDp = bottomDp
        )
    }

    fun applyMagneticSnap(
        left: Float,
        right: Float,
        top: Float,
        bottom: Float,
        screenWidthPx: Float,
        bottomAnchorY: Float,
        edgeSnapPx: Float,
        isMovingWhole: Boolean
    ): SnapResult {
        var l = left
        var r = right
        var t = top
        var b = bottom
        val w = r - l
        val h = b - t
        var snapId = SNAP_NONE

        if (!isMovingWhole && w >= screenWidthPx * (FULL_WIDTH_SNAP_PERCENT / 100f)) {
            l = 0f
            r = screenWidthPx
            snapId = SNAP_FULL_WIDTH
        } else if (isMovingWhole) {
            val centerDiff = abs((l + r) * 0.5f - screenWidthPx * 0.5f)
            when {
                l <= edgeSnapPx -> {
                    l = 0f
                    r = w
                    snapId = SNAP_LEFT
                }
                screenWidthPx - r <= edgeSnapPx -> {
                    r = screenWidthPx
                    l = screenWidthPx - w
                    snapId = SNAP_RIGHT
                }
                centerDiff <= edgeSnapPx -> {
                    l = (screenWidthPx - w) * 0.5f
                    r = l + w
                    snapId = SNAP_CENTER_X
                }
            }
        } else {
            if (l <= edgeSnapPx) {
                l = 0f
                snapId = SNAP_LEFT
            }
            if (screenWidthPx - r <= edgeSnapPx) {
                r = screenWidthPx
                snapId = SNAP_RIGHT
            }
        }

        if (abs(bottomAnchorY - b) <= edgeSnapPx) {
            b = bottomAnchorY
            if (isMovingWhole) {
                t = b - h
            }
            if (snapId == SNAP_NONE) snapId = SNAP_BOTTOM_ZERO
        }

        return SnapResult(l, r, t, b, snapId)
    }

    fun formatBadgeText(
        mode: OneHandedMode,
        widthPercent: Int,
        heightPercent: Int,
        horizontalBiasPercent: Int,
        bottomPaddingDp: Int
    ): String {
        val pos = when {
            mode == OneHandedMode.Off -> "全宽"
            horizontalBiasPercent >= 96 -> "靠右"
            horizontalBiasPercent <= 4 -> "靠左"
            abs(horizontalBiasPercent - 50) <= 4 -> "居中"
            else -> "偏${horizontalBiasPercent}%"
        }
        val wStr = if (mode == OneHandedMode.Off) "100%" else "${widthPercent}%"
        val lift = if (bottomPaddingDp > 0) " · +${bottomPaddingDp}dp" else ""
        return "$wStr × ${heightPercent}% · $pos$lift"
    }
}
