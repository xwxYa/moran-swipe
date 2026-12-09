/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4-A — 动态按键热区调试可视化浮层（默认关闭）
 *
 * 开启后在键盘上方叠加极轻量半透明热区高亮框 + 真实物理落点红点 + 吸附目标连线，
 * 便于全宽与单手窄屏双态肉眼验收与超参调试；不拦截任何触摸事件。
 */
package org.fcitx.fcitx5.android.input.moran

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import android.view.MotionEvent
import android.view.View

class MoranTapDebugOverlayView(context: Context) : View(context) {

    private var enabledDebug: Boolean = false
    private val keyRects = Array(26) { RectF() }
    private var hasGeometry = false
    private val keyWeights = FloatArray(26)

    // 最近一次单点物理落点与吸附视觉记录
    private var lastTapRawX = 0f
    private var lastTapRawY = 0f
    private var lastTapTgtX = 0f
    private var lastTapTgtY = 0f
    private var lastTapAbsorbed = false
    private var lastTapLabel = ""
    private var lastTapAtMs = 0L
    private var statusBadge = ""

    private val density = context.resources.displayMetrics.density

    private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val boxStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.4f * density
    }
    private val rawDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0xEEFF3B30.toInt()
    }
    private val tgtDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0xEE00C853.toInt()
    }
    private val linkLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.0f * density
        color = 0xDD00E676.toInt()
    }
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0x99121418.toInt()
    }
    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt()
        textSize = 10.5f * density
    }

    init {
        isClickable = false
        isFocusable = false
        visibility = GONE
    }

    override fun onTouchEvent(event: MotionEvent?): Boolean = false

    fun setDebugEnabled(enabled: Boolean) {
        if (enabledDebug == enabled) return
        enabledDebug = enabled
        visibility = if (enabled) VISIBLE else GONE
        if (enabled) invalidate()
    }

    fun updateHeatState(
        rects: Array<RectF>,
        weights: FloatArray,
        badge: String
    ) {
        if (!enabledDebug) return
        if (rects.size >= 26) {
            for (i in 0 until 26) keyRects[i].set(rects[i])
            hasGeometry = true
        }
        val n = minOf(26, weights.size)
        for (i in 0 until n) keyWeights[i] = weights[i].coerceIn(0f, 1f)
        statusBadge = badge
        invalidate()
    }

    fun recordTapEvent(
        rawX: Float,
        rawY: Float,
        tgtX: Float,
        tgtY: Float,
        absorbed: Boolean,
        label: String
    ) {
        if (!enabledDebug) return
        lastTapRawX = rawX
        lastTapRawY = rawY
        lastTapTgtX = tgtX
        lastTapTgtY = tgtY
        lastTapAbsorbed = absorbed
        lastTapLabel = label
        lastTapAtMs = SystemClock.uptimeMillis()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        if (!enabledDebug) return
        val corner = 5f * density

        if (hasGeometry) {
            for (i in 0 until 26) {
                val w = keyWeights[i]
                if (w <= 0.04f) continue
                val r = keyRects[i]
                if (r.isEmpty) continue
                val alphaFill = (w * 78f).toInt().coerceIn(8, 86)
                val alphaStroke = (w * 195f).toInt().coerceIn(30, 210)
                boxFillPaint.color = (alphaFill shl 24) or 0x007C4DFF
                boxStrokePaint.color = (alphaStroke shl 24) or 0x007C4DFF
                val expand = w * 2.5f * density
                canvas.drawRoundRect(
                    r.left - expand,
                    r.top - expand * 0.6f,
                    r.right + expand,
                    r.bottom + expand * 0.6f,
                    corner,
                    corner,
                    boxFillPaint
                )
                canvas.drawRoundRect(
                    r.left - expand,
                    r.top - expand * 0.6f,
                    r.right + expand,
                    r.bottom + expand * 0.6f,
                    corner,
                    corner,
                    boxStrokePaint
                )
            }
        }

        val now = SystemClock.uptimeMillis()
        val age = now - lastTapAtMs
        if (lastTapAtMs > 0L && age in 0..1000) {
            val fade = (1f - age / 1000f).coerceIn(0f, 1f)
            val a = (fade * 235f).toInt()
            rawDotPaint.alpha = a
            tgtDotPaint.alpha = a
            linkLinePaint.alpha = a
            if (lastTapAbsorbed) {
                canvas.drawLine(lastTapRawX, lastTapRawY, lastTapTgtX, lastTapTgtY, linkLinePaint)
                canvas.drawCircle(lastTapTgtX, lastTapTgtY, 4.5f * density, tgtDotPaint)
            }
            canvas.drawCircle(lastTapRawX, lastTapRawY, 4.0f * density, rawDotPaint)
            postInvalidateOnAnimation()
        }

        val text = buildString {
            if (statusBadge.isNotEmpty()) append(statusBadge)
            if (lastTapAtMs > 0L && age in 0..1500 && lastTapLabel.isNotEmpty()) {
                if (isNotEmpty()) append(" | ")
                append(lastTapLabel)
            }
        }
        if (text.isNotEmpty()) {
            val padH = 6f * density
            val padV = 3f * density
            val tw = badgeTextPaint.measureText(text)
            val th = badgeTextPaint.textSize
            val x = (width - tw - padH * 2 - 4f * density).coerceAtLeast(4f * density)
            val y = 4f * density
            canvas.drawRoundRect(x, y, x + tw + padH * 2, y + th + padV * 2, 4f * density, 4f * density, badgeBgPaint)
            canvas.drawText(text, x + padH, y + padV + th * 0.85f, badgeTextPaint)
        }
    }
}
