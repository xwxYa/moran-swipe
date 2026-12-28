/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4 — Gboard 级 120Hz 零重排可视化自由单手调整浮层
 *
 * 性能与视觉设计：
 *   1. 拖动中（ACTION_MOVE）绝对不调用 requestLayout() 与磁盘偏好写入，
 *      仅通过 GPU 硬件矩阵（scaleX/scaleY/translationX/translationY）实时同步预览目标视图，
 *      同时本轻量 OverlayView 以 120Hz 零分配绘制圆角边框、四角/四边把手与实时尺寸读数；
 *   2. 配色基于当前键盘主题强调色做 Material 3 Tonal HSL 柔化（压稳高饱和荧光色为沉稳雾面质感，
 *      深浅主题及 Monet 动态壁纸色自动协调）；
 *   3. 手指松开（ACTION_UP）瞬间一次性回调 onCommitGeometry 更新真实布局并归零硬件矩阵，
 *      保证连调多边时按键文字始终保持 1:1 清晰度。
 */
package org.fcitx.fcitx5.android.input.moran

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Region
import android.os.Build
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import androidx.core.graphics.ColorUtils
import org.fcitx.fcitx5.android.data.theme.Theme
import splitties.dimensions.dp
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

@SuppressLint("ViewConstructor")
class MoranOneHandedResizeOverlayView(
    context: Context,
    private val theme: Theme,
    private val getHeightBasePx: () -> Int,
    private val getBarHeightPx: () -> Int,
    private val getBottomAnchorY: () -> Float,
    private val onPreviewTransform: (baseRect: RectF, curRect: RectF) -> Unit,
    private val onClearPreviewTransform: () -> Unit,
    private val onCommitGeometry: (OneHandedGeometry) -> Unit,
    private val onResetGeometry: () -> Unit,
    private val onFinishResize: () -> Unit,
    private val isLandscapeProvider: () -> Boolean = { false }
) : View(context) {

    private enum class DragMode {
        NONE,
        MOVE,
        LEFT,
        RIGHT,
        TOP,
        BOTTOM,
        TOP_LEFT,
        TOP_RIGHT,
        BOTTOM_LEFT,
        BOTTOM_RIGHT,
        BTN_RESET,
        BTN_DONE
    }

    private val density = resources.displayMetrics.density
    private val cornerRadius = dp(22f)
    private val hitSlop = dp(28f)
    private val edgeSnapPx = dp(10f)

    // 基于当前主题强调色构造低饱和 Material 3 柔化色阶（告别刺眼荧光蓝，自动适配任意深浅/动态主题）
    private val tonalFrameColor: Int = deriveTonalAccent(theme.accentKeyBackgroundColor, theme.isDark, isContainer = false)
    private val tonalPillBgColor: Int = deriveTonalAccent(theme.accentKeyBackgroundColor, theme.isDark, isContainer = true)
    private val tonalPillPressedColor: Int = ColorUtils.blendARGB(
        tonalPillBgColor,
        tonalFrameColor,
        if (theme.isDark) 0.28f else 0.18f
    )
    private val tonalBoxFill: Int = ColorUtils.setAlphaComponent(tonalFrameColor, if (theme.isDark) 18 else 11)
    private val scrimColor: Int = ColorUtils.setAlphaComponent(
        if (theme.isDark) Color.BLACK else Color.rgb(18, 24, 32),
        if (theme.isDark) 72 else 18
    )
    private val pillTextColor: Int = if (theme.isDark) Color.rgb(236, 242, 248) else Color.rgb(26, 36, 46)
    private val centerDiskColor: Int = if (theme.isDark) {
        ColorUtils.setAlphaComponent(Color.WHITE, 34)
    } else {
        ColorUtils.setAlphaComponent(tonalFrameColor, 26)
    }
    private val badgeBgColor: Int = run {
        val hsl = FloatArray(3)
        ColorUtils.colorToHSL(theme.accentKeyBackgroundColor, hsl)
        hsl[1] = min(hsl[1], 0.28f)
        hsl[2] = if (theme.isDark) 0.24f else 0.22f
        ColorUtils.setAlphaComponent(ColorUtils.HSLToColor(hsl), 226)
    }

    private val scrimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = scrimColor
    }
    private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = tonalBoxFill
    }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2.0f)
        color = tonalFrameColor
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(4.0f)
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = tonalFrameColor
    }
    private val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val pillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = pillTextColor
        textSize = dp(14.5f)
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }
    private val iconPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.85f)
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = pillTextColor
    }
    private val centerDiskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = centerDiskColor
    }
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = badgeBgColor
    }
    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = dp(12f)
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    private val baseRect = RectF()
    private val curRect = RectF()
    private val resetBtnRect = RectF()
    private val doneBtnRect = RectF()
    private val centerMoveRect = RectF()
    private val badgeRect = RectF()
    private val arcRect = RectF()
    private val tmpPath = Path()

    private var dragMode = DragMode.NONE
    private var downX = 0f
    private var downY = 0f
    private val dragStartRect = RectF()
    private var lastSnapId = MoranOneHandedLayout.SNAP_NONE
    private var showBadge = true
    private var badgeText = ""

    private val hideBadgeRunnable = Runnable {
        showBadge = false
        invalidate()
    }

    init {
        isClickable = true
        isFocusable = true
        visibility = GONE
    }

    fun syncToTargetRect(targetRect: RectF, geometry: OneHandedGeometry) {
        baseRect.set(targetRect)
        curRect.set(targetRect)
        badgeText = MoranOneHandedLayout.formatBadgeText(
            geometry.mode,
            geometry.widthPercent,
            geometry.heightPercent,
            geometry.horizontalBiasPercent,
            geometry.bottomPaddingDp
        )
        showBadge = true
        removeCallbacks(hideBadgeRunnable)
        postDelayed(hideBadgeRunnable, 1400L)
        invalidate()
    }

    private fun updateButtonRects() {
        val cx = curRect.centerX()
        val cy = curRect.centerY()
        val btnW = min(dp(112f), curRect.width() * 0.42f)
        val btnH = dp(38f)
        // 为中央十字圆盘留足舒适呼吸间距，绝不贴边拥挤
        val gap = min(dp(56f), max(dp(46f), curRect.height() * 0.25f))

        resetBtnRect.set(cx - btnW * 0.5f, cy - gap - btnH * 0.5f, cx + btnW * 0.5f, cy - gap + btnH * 0.5f)
        doneBtnRect.set(cx - btnW * 0.5f, cy + gap - btnH * 0.5f, cx + btnW * 0.5f, cy + gap + btnH * 0.5f)
        val moveR = dp(20f)
        centerMoveRect.set(cx - moveR, cy - moveR, cx + moveR, cy + moveR)
    }

    override fun onDraw(canvas: Canvas) {
        if (curRect.width() <= 1f || curRect.height() <= 1f) return
        updateButtonRects()

        // 1) 轻柔背景压暗（避开框内部，保持画面通透，兼容 API 24+）
        canvas.save()
        tmpPath.reset()
        tmpPath.addRoundRect(curRect, cornerRadius, cornerRadius, Path.Direction.CW)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            canvas.clipOutPath(tmpPath)
        } else {
            @Suppress("DEPRECATION")
            canvas.clipPath(tmpPath, Region.Op.DIFFERENCE)
        }
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), scrimPaint)
        canvas.restore()

        // 2) 圆角外框与极淡高亮底
        canvas.drawRoundRect(curRect, cornerRadius, cornerRadius, boxFillPaint)
        canvas.drawRoundRect(curRect, cornerRadius, cornerRadius, borderPaint)

        // 3) 四角圆弧把手
        val inset = dp(8.5f)
        val rArc = dp(13.5f)
        val dArc = rArc * 2f
        val l = curRect.left + inset
        val t = curRect.top + inset
        val r = curRect.right - inset
        val b = curRect.bottom - inset

        arcRect.set(l, t, l + dArc, t + dArc)
        canvas.drawArc(arcRect, 180f, 90f, false, handlePaint)
        arcRect.set(r - dArc, t, r, t + dArc)
        canvas.drawArc(arcRect, 270f, 90f, false, handlePaint)
        arcRect.set(r - dArc, b - dArc, r, b)
        canvas.drawArc(arcRect, 0f, 90f, false, handlePaint)
        arcRect.set(l, b - dArc, l + dArc, b)
        canvas.drawArc(arcRect, 90f, 90f, false, handlePaint)

        // 4) 四边居中短条把手
        val hBarHalf = min(dp(20f), curRect.width() * 0.11f)
        val vBarHalf = min(dp(22f), curRect.height() * 0.13f)
        val cx = curRect.centerX()
        val cy = curRect.centerY()
        canvas.drawLine(cx - hBarHalf, t, cx + hBarHalf, t, handlePaint)
        canvas.drawLine(cx - hBarHalf, b, cx + hBarHalf, b, handlePaint)
        canvas.drawLine(l, cy - vBarHalf, l, cy + vBarHalf, handlePaint)
        canvas.drawLine(r, cy - vBarHalf, r, cy + vBarHalf, handlePaint)

        // 5) 正中央圆形四向移动抓手
        canvas.drawCircle(cx, cy, dp(19.5f), centerDiskPaint)
        drawCrossArrows(canvas, cx, cy, dp(9.5f))

        // 6) 上「重置」与下「完成」纯净无硬描边圆角胶囊按钮
        drawCapsuleButton(canvas, resetBtnRect, "重置", isReset = true, pressed = dragMode == DragMode.BTN_RESET)
        drawCapsuleButton(canvas, doneBtnRect, "完成", isReset = false, pressed = dragMode == DragMode.BTN_DONE)

        // 7) 顶部迷你同色系雾面实时读数胶囊
        if (showBadge && badgeText.isNotEmpty()) {
            val textW = badgeTextPaint.measureText(badgeText)
            val bw = textW + dp(22f)
            val bh = dp(25f)
            val byBottom = max(bh + dp(8f), curRect.top - dp(10f))
            val bx = cx.coerceIn(bw * 0.5f + dp(8f), max(bw * 0.5f + dp(8f), width - bw * 0.5f - dp(8f)))
            badgeRect.set(bx - bw * 0.5f, byBottom - bh, bx + bw * 0.5f, byBottom)
            canvas.drawRoundRect(badgeRect, bh * 0.5f, bh * 0.5f, badgeBgPaint)
            val fm = badgeTextPaint.fontMetrics
            val ty = badgeRect.centerY() - (fm.ascent + fm.descent) * 0.5f
            canvas.drawText(badgeText, badgeRect.centerX(), ty, badgeTextPaint)
        }
    }

    private fun drawCrossArrows(canvas: Canvas, cx: Float, cy: Float, arm: Float) {
        val head = arm * 0.36f
        canvas.drawLine(cx - arm, cy, cx + arm, cy, iconPaint)
        canvas.drawLine(cx, cy - arm, cx, cy + arm, iconPaint)
        tmpPath.reset()
        tmpPath.moveTo(cx - head, cy - arm + head)
        tmpPath.lineTo(cx, cy - arm)
        tmpPath.lineTo(cx + head, cy - arm + head)
        tmpPath.moveTo(cx - head, cy + arm - head)
        tmpPath.lineTo(cx, cy + arm)
        tmpPath.lineTo(cx + head, cy + arm - head)
        tmpPath.moveTo(cx - arm + head, cy - head)
        tmpPath.lineTo(cx - arm, cy)
        tmpPath.lineTo(cx - arm + head, cy + head)
        tmpPath.moveTo(cx + arm - head, cy - head)
        tmpPath.lineTo(cx + arm, cy)
        tmpPath.lineTo(cx + arm - head, cy + head)
        canvas.drawPath(tmpPath, iconPaint)
    }

    private fun drawCapsuleButton(canvas: Canvas, rect: RectF, label: String, isReset: Boolean, pressed: Boolean) {
        val rad = rect.height() * 0.5f
        pillPaint.color = if (pressed) tonalPillPressedColor else tonalPillBgColor
        canvas.drawRoundRect(rect, rad, rad, pillPaint)

        val iconX = rect.centerX() - dp(21f)
        val iconY = rect.centerY()
        if (isReset) {
            val ir = dp(6.2f)
            arcRect.set(iconX - ir, iconY - ir, iconX + ir, iconY + ir)
            canvas.drawArc(arcRect, -50f, 290f, false, iconPaint)
            tmpPath.reset()
            tmpPath.moveTo(iconX + ir * 0.2f, iconY - ir * 1.15f)
            tmpPath.lineTo(iconX + ir * 0.85f, iconY - ir * 0.55f)
            tmpPath.lineTo(iconX + ir * 0.1f, iconY - ir * 0.35f)
            canvas.drawPath(tmpPath, iconPaint)
        } else {
            val s = dp(6.0f)
            tmpPath.reset()
            tmpPath.moveTo(iconX - s, iconY + s * 0.05f)
            tmpPath.lineTo(iconX - s * 0.25f, iconY + s * 0.78f)
            tmpPath.lineTo(iconX + s * 1.05f, iconY - s * 0.7f)
            canvas.drawPath(tmpPath, iconPaint)
        }

        val fm = pillTextPaint.fontMetrics
        val ty = rect.centerY() - (fm.ascent + fm.descent) * 0.5f
        canvas.drawText(label, rect.centerX() + dp(10f), ty, pillTextPaint)
    }

    private fun hitTest(x: Float, y: Float): DragMode {
        updateButtonRects()
        if (resetBtnRect.contains(x, y)) return DragMode.BTN_RESET
        if (doneBtnRect.contains(x, y)) return DragMode.BTN_DONE

        val dTL = hypot((x - curRect.left).toDouble(), (y - curRect.top).toDouble()).toFloat()
        val dTR = hypot((x - curRect.right).toDouble(), (y - curRect.top).toDouble()).toFloat()
        val dBL = hypot((x - curRect.left).toDouble(), (y - curRect.bottom).toDouble()).toFloat()
        val dBR = hypot((x - curRect.right).toDouble(), (y - curRect.bottom).toDouble()).toFloat()
        val cornerHit = hitSlop * 1.25f
        if (dTL <= cornerHit) return DragMode.TOP_LEFT
        if (dTR <= cornerHit) return DragMode.TOP_RIGHT
        if (dBL <= cornerHit) return DragMode.BOTTOM_LEFT
        if (dBR <= cornerHit) return DragMode.BOTTOM_RIGHT

        val nearL = abs(x - curRect.left) <= hitSlop && y in (curRect.top - hitSlop)..(curRect.bottom + hitSlop)
        val nearR = abs(x - curRect.right) <= hitSlop && y in (curRect.top - hitSlop)..(curRect.bottom + hitSlop)
        val nearT = abs(y - curRect.top) <= hitSlop && x in (curRect.left - hitSlop)..(curRect.right + hitSlop)
        val nearB = abs(y - curRect.bottom) <= hitSlop && x in (curRect.left - hitSlop)..(curRect.right + hitSlop)

        if (nearL) return DragMode.LEFT
        if (nearR) return DragMode.RIGHT
        if (nearT) return DragMode.TOP
        if (nearB) return DragMode.BOTTOM
        if (curRect.contains(x, y)) return DragMode.MOVE
        return DragMode.NONE
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        val x = event.x
        val y = event.y
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                dragMode = hitTest(x, y)
                downX = x
                downY = y
                dragStartRect.set(curRect)
                lastSnapId = MoranOneHandedLayout.SNAP_NONE
                if (dragMode == DragMode.NONE) {
                    performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                    onFinishResize()
                    return true
                }
                if (dragMode != DragMode.BTN_RESET && dragMode != DragMode.BTN_DONE) {
                    showBadge = true
                    removeCallbacks(hideBadgeRunnable)
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                }
                invalidate()
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (dragMode == DragMode.NONE || dragMode == DragMode.BTN_RESET || dragMode == DragMode.BTN_DONE) {
                    return true
                }
                handleDragMove(x - downX, y - downY)
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val finishedMode = dragMode
                dragMode = DragMode.NONE
                when (finishedMode) {
                    DragMode.BTN_RESET -> {
                        if (event.actionMasked == MotionEvent.ACTION_UP && resetBtnRect.contains(x, y)) {
                            performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                            onClearPreviewTransform()
                            onResetGeometry()
                        } else {
                            invalidate()
                        }
                    }
                    DragMode.BTN_DONE -> {
                        if (event.actionMasked == MotionEvent.ACTION_UP && doneBtnRect.contains(x, y)) {
                            performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                            onClearPreviewTransform()
                            onFinishResize()
                        } else {
                            invalidate()
                        }
                    }
                    DragMode.NONE -> invalidate()
                    else -> {
                        val geom = computeCurrentGeometry()
                        onClearPreviewTransform()
                        onCommitGeometry(geom)
                        postDelayed(hideBadgeRunnable, 1200L)
                    }
                }
                return true
            }
        }
        return true
    }

    private fun handleDragMove(dx: Float, dy: Float) {
        val sw = width.coerceAtLeast(1).toFloat()
        val hb = getHeightBasePx().coerceAtLeast(1).toFloat()
        val barH = getBarHeightPx().toFloat()
        val bottomAnchorY = getBottomAnchorY()

        val isLand = isLandscapeProvider()
        val minW = sw * (MoranOneHandedLayout.minWidthPercent(isLand) / 100f)
        val minH = hb * (MoranOneHandedLayout.minHeightPercent(isLand) / 100f) + barH
        val maxH = hb * (MoranOneHandedLayout.maxHeightPercent(isLand) / 100f) + barH
        val maxLiftPx = MoranOneHandedLayout.MAX_BOTTOM_PADDING_DP * density
        val minBottomY = (bottomAnchorY - maxLiftPx).coerceAtLeast(minH + dp(24f))

        var l = dragStartRect.left
        var r = dragStartRect.right
        var t = dragStartRect.top
        var b = dragStartRect.bottom
        val isMove = dragMode == DragMode.MOVE

        when (dragMode) {
            DragMode.MOVE -> {
                val w = dragStartRect.width()
                val h = dragStartRect.height()
                l = (dragStartRect.left + dx).coerceIn(0f, max(0f, sw - w))
                r = l + w
                b = (dragStartRect.bottom + dy).coerceIn(max(minBottomY, h + dp(20f)), bottomAnchorY)
                t = b - h
            }
            DragMode.LEFT -> {
                l = (dragStartRect.left + dx).coerceIn(0f, r - minW)
            }
            DragMode.RIGHT -> {
                r = (dragStartRect.right + dx).coerceIn(l + minW, sw)
            }
            DragMode.TOP -> {
                t = (dragStartRect.top + dy).coerceIn(max(dp(20f), b - maxH), b - minH)
            }
            DragMode.BOTTOM -> {
                val maxB = bottomAnchorY
                val minB = max(minBottomY, t + minH)
                b = (dragStartRect.bottom + dy).coerceIn(minB, min(maxB, t + maxH))
            }
            DragMode.TOP_LEFT -> {
                l = (dragStartRect.left + dx).coerceIn(0f, r - minW)
                t = (dragStartRect.top + dy).coerceIn(max(dp(20f), b - maxH), b - minH)
            }
            DragMode.TOP_RIGHT -> {
                r = (dragStartRect.right + dx).coerceIn(l + minW, sw)
                t = (dragStartRect.top + dy).coerceIn(max(dp(20f), b - maxH), b - minH)
            }
            DragMode.BOTTOM_LEFT -> {
                l = (dragStartRect.left + dx).coerceIn(0f, r - minW)
                b = (dragStartRect.bottom + dy).coerceIn(max(minBottomY, t + minH), min(bottomAnchorY, t + maxH))
            }
            DragMode.BOTTOM_RIGHT -> {
                r = (dragStartRect.right + dx).coerceIn(l + minW, sw)
                b = (dragStartRect.bottom + dy).coerceIn(max(minBottomY, t + minH), min(bottomAnchorY, t + maxH))
            }
            else -> return
        }

        val snapped = MoranOneHandedLayout.applyMagneticSnap(
            left = l,
            right = r,
            top = t,
            bottom = b,
            screenWidthPx = sw,
            bottomAnchorY = bottomAnchorY,
            edgeSnapPx = edgeSnapPx,
            isMovingWhole = isMove
        )
        val clampedW = (snapped.right - snapped.left).coerceIn(minW, sw)
        val clampedH = (snapped.bottom - snapped.top).coerceIn(minH, maxH)
        val fl = snapped.left.coerceIn(0f, sw - clampedW)
        val fr = fl + clampedW
        val fb = snapped.bottom.coerceIn(minBottomY, bottomAnchorY)
        val ft = (fb - clampedH).coerceAtLeast(dp(16f))

        if (snapped.snappedEdgeId != MoranOneHandedLayout.SNAP_NONE && snapped.snappedEdgeId != lastSnapId) {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
        lastSnapId = snapped.snappedEdgeId

        curRect.set(fl, ft, fr, fb)
        val geom = computeCurrentGeometry()
        badgeText = MoranOneHandedLayout.formatBadgeText(
            geom.mode,
            geom.widthPercent,
            geom.heightPercent,
            geom.horizontalBiasPercent,
            geom.bottomPaddingDp
        )
        onPreviewTransform(baseRect, curRect)
        invalidate()
    }

    private fun computeCurrentGeometry(): OneHandedGeometry {
        return MoranOneHandedLayout.rectToGeometry(
            left = curRect.left,
            right = curRect.right,
            top = curRect.top,
            bottom = curRect.bottom,
            screenWidthPx = width,
            heightBasePx = getHeightBasePx(),
            barHeightPx = getBarHeightPx(),
            bottomAnchorY = getBottomAnchorY(),
            density = density,
            isLandscape = isLandscapeProvider()
        )
    }

    companion object {
        /**
         * 将任意主题强调色柔化为 Material 3 Tonal 莫兰迪色阶：
         * 保留原主题色相，压低刺眼高饱和，同时根据深浅主题校准明度。
         */
        fun deriveTonalAccent(accentColor: Int, isDark: Boolean, isContainer: Boolean): Int {
            val hsl = FloatArray(3)
            ColorUtils.colorToHSL(accentColor, hsl)
            if (isContainer) {
                hsl[1] = min(hsl[1], if (isDark) 0.34f else 0.42f)
                hsl[2] = if (isDark) 0.29f else 0.88f
            } else {
                hsl[1] = min(hsl[1], if (isDark) 0.50f else 0.46f)
                hsl[2] = if (isDark) 0.68f else 0.36f
            }
            return ColorUtils.HSLToColor(hsl)
        }
    }
}
