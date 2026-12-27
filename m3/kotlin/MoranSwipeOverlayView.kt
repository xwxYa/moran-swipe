/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — 无缝锥形流星丝带滑行轨迹浮层
 *
 * 美学升级：
 *   1. 按时间窗 (250 ms) 实时流星消退：边滑边自然收回纤细尾尖，不再残留满屏长线。
 *   2. Catmull-Rom 平滑重采样 + 单一闭合锥形多边形填充 (Tapered Ribbon)：
 *      用整块闭合 Path 配合 LinearGradient 一次性填充，彻底杜绝半透明圆头段叠加产生的“毛毛虫圆疙瘩”。
 *   3. 支持四档实时切换（读取 Fcitx5 当前 Theme 自动适配亮暗/莫奈配色）：
 *      - ThemeRibbon: 跟随当前键盘回车键强调色 (theme.accentKeyBackgroundColor)
 *      - Ink: 极简半透明水墨灰/柔白 (theme.keyTextColor)
 *      - Aurora: 低饱和雾霾蓝 -> 薰衣草紫纤细柔光丝带
 *      - Hidden: 极简无痕隐藏
 */
package org.fcitx.fcitx5.android.input.moran

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.SystemClock
import android.view.View
import org.fcitx.fcitx5.android.data.prefs.AppPrefs
import org.fcitx.fcitx5.android.data.theme.Theme
import org.fcitx.fcitx5.android.input.keyboard.SwipeTrailStyle
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

class MoranSwipeOverlayView(
    context: Context,
    private val theme: Theme
) : View(context) {

    private data class TrailPt(val x: Float, val y: Float, val tMs: Long)

    private val rawPoints = ArrayList<TrailPt>(128)
    private val smoothX = FloatArray(512)
    private val smoothY = FloatArray(512)
    private val smoothAge = FloatArray(512)
    private val leftX = FloatArray(512)
    private val leftY = FloatArray(512)
    private val rightX = FloatArray(512)
    private val rightY = FloatArray(512)

    private var active = false
    private var fadeStartMs = 0L
    private var cancelArmed = false
    private var livePreviewText: String? = null
    private var lastAnchorX = 0f
    private var lastAnchorY = 0f

    private val trailWindowMs = 380L
    private val fadeDurationMs = 190L
    private val density = context.resources.displayMetrics.density

    private val stylePref = AppPrefs.getInstance().keyboard.swipeTrailStyle

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val previewBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val previewStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.25f * density
    }

    private val previewTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 15f * density
        textAlign = Paint.Align.CENTER
        typeface = Typeface.DEFAULT_BOLD
    }

    private val previewRect = RectF()
    private val ribbonPath = Path()
    private val glowPath = Path()

    init {
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    fun startTrail(x: Float, y: Float) {
        rawPoints.clear()
        lastAnchorX = x
        lastAnchorY = y
        cancelArmed = false
        livePreviewText = null
        active = true
        fadeStartMs = 0L
        if (stylePref.getValue() != SwipeTrailStyle.Hidden) {
            rawPoints.add(TrailPt(x, y, SystemClock.uptimeMillis()))
        }
        invalidate()
    }

    fun appendPoint(x: Float, y: Float) {
        if (!active) return
        lastAnchorX = x
        lastAnchorY = y
        if (stylePref.getValue() == SwipeTrailStyle.Hidden) {
            if (cancelArmed || !livePreviewText.isNullOrEmpty()) invalidate()
            return
        }
        val now = SystemClock.uptimeMillis()
        if (rawPoints.isNotEmpty()) {
            val last = rawPoints[rawPoints.size - 1]
            val dx = x - last.x
            val dy = y - last.y
            val minStep = 2.0f * density
            if (dx * dx + dy * dy < minStep * minStep && now - last.tMs < 10L) return
        }
        rawPoints.add(TrailPt(x, y, now))
        pruneExpired(now)
        invalidate()
    }

    fun setCancelArmed(armed: Boolean) {
        if (cancelArmed == armed) return
        cancelArmed = armed
        invalidate()
    }

    fun setLivePreview(text: String?) {
        val clean = text?.takeIf { it.isNotBlank() }
        if (livePreviewText == clean) return
        livePreviewText = clean
        invalidate()
    }

    fun finishTrail() {
        if (!active) return
        active = false
        cancelArmed = false
        livePreviewText = null
        fadeStartMs = SystemClock.uptimeMillis()
        invalidate()
    }

    fun clearTrail() {
        active = false
        cancelArmed = false
        livePreviewText = null
        fadeStartMs = 0L
        rawPoints.clear()
        invalidate()
    }

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        clearTrail()
    }

    private fun pruneExpired(nowMs: Long) {
        val cutoff = nowMs - trailWindowMs - 40L
        var drop = 0
        while (drop < rawPoints.size - 2 && rawPoints[drop].tMs < cutoff) {
            drop++
        }
        if (drop > 0) {
            rawPoints.subList(0, drop).clear()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val style = stylePref.getValue()
        val shouldDrawPreview = active && (cancelArmed || !livePreviewText.isNullOrEmpty())
        if (style == SwipeTrailStyle.Hidden || rawPoints.size < 2) {
            if (shouldDrawPreview) drawPreviewPill(canvas)
            return
        }

        val now = SystemClock.uptimeMillis()
        val globalAlpha: Float
        val refTimeMs: Long
        if (active) {
            pruneExpired(now)
            if (rawPoints.size < 2) {
                if (shouldDrawPreview) drawPreviewPill(canvas)
                return
            }
            globalAlpha = 1f
            refTimeMs = now
        } else {
            val elapsed = now - fadeStartMs
            if (elapsed >= fadeDurationMs) {
                rawPoints.clear()
                return
            }
            val remain = 1f - elapsed.toFloat() / fadeDurationMs.toFloat()
            globalAlpha = remain * remain
            refTimeMs = now
        }

        // 1) Catmull-Rom 轻量平滑重采样（消除采样折角）
        val count = buildSmoothedCurve(refTimeMs)
        if (count < 2) {
            if (!active) rawPoints.clear()
            if (shouldDrawPreview) drawPreviewPill(canvas)
            return
        }

        val maxHalfW: Float
        val tailColor: Int
        val headColor: Int
        val drawGlow: Boolean

        if (cancelArmed && active) {
            maxHalfW = 2.5f * density
            val muted = 0x9E9E9E
            tailColor = muted
            headColor = (165 shl 24) or muted
            drawGlow = false
        } else when (style) {
            SwipeTrailStyle.ThemeRibbon -> {
                maxHalfW = 3.0f * density
                val base = theme.accentKeyBackgroundColor and 0x00FFFFFF
                tailColor = base // alpha = 0
                headColor = ((210 * globalAlpha).toInt().coerceIn(0, 255) shl 24) or base
                drawGlow = false
            }
            SwipeTrailStyle.Ink -> {
                maxHalfW = 2.6f * density
                val base = theme.keyTextColor and 0x00FFFFFF
                tailColor = base
                headColor = ((125 * globalAlpha).toInt().coerceIn(0, 255) shl 24) or base
                drawGlow = false
            }
            SwipeTrailStyle.Aurora -> {
                maxHalfW = 2.35f * density
                val blue = 0x60A5FA
                val purple = 0xA78BFA
                tailColor = blue // alpha = 0
                headColor = ((210 * globalAlpha).toInt().coerceIn(0, 255) shl 24) or purple
                drawGlow = true
            }
            SwipeTrailStyle.Hidden -> return
        }

        if (Color.alpha(headColor) <= 0) {
            if (!active) rawPoints.clear()
            return
        }

        val sx0 = smoothX[0]
        val sy0 = smoothY[0]
        val ex = smoothX[count - 1]
        val ey = smoothY[count - 1]
        val sameEnds = hypot((ex - sx0).toDouble(), (ey - sy0).toDouble()) < 1.0

        // 2) Aurora 模式先画一层极轻柔光底带
        if (drawGlow) {
            buildRibbonPath(glowPath, count, maxHalfW * 1.85f)
            val glowHead = ((52 * globalAlpha).toInt().coerceIn(0, 255) shl 24) or 0x8B5CF6
            val glowMid = ((28 * globalAlpha).toInt().coerceIn(0, 255) shl 24) or 0x60A5FA
            applyTrailPaint(
                useShader = !sameEnds,
                solidColor = glowHead,
                setShaderEnabled = { enabled ->
                    glowPaint.shader = if (enabled) {
                        LinearGradient(
                            sx0, sy0, ex, ey,
                            intArrayOf(0x0060A5FA, glowMid, glowHead),
                            floatArrayOf(0f, 0.5f, 1f),
                            Shader.TileMode.CLAMP
                        )
                    } else {
                        null
                    }
                },
                setColor = { glowPaint.color = it }
            )
            canvas.drawPath(glowPath, glowPaint)
        }

        // 3) 单一闭合无缝锥形多边形 + 指尖半圆帽（零接头叠色、零圆疙瘩！）
        buildRibbonPath(ribbonPath, count, maxHalfW)
        applyTrailPaint(
            useShader = !sameEnds,
            solidColor = headColor,
            setShaderEnabled = { enabled ->
                fillPaint.shader = if (enabled) {
                    if (style == SwipeTrailStyle.Aurora) {
                        val midColor = ((145 * globalAlpha).toInt().coerceIn(0, 255) shl 24) or 0x60A5FA
                        LinearGradient(
                            sx0, sy0, ex, ey,
                            intArrayOf(tailColor, midColor, headColor),
                            floatArrayOf(0f, 0.45f, 1f),
                            Shader.TileMode.CLAMP
                        )
                    } else {
                        val midAlpha = ((Color.alpha(headColor) * 0.56f).toInt()).coerceIn(0, 255)
                        val midColor = (midAlpha shl 24) or (headColor and 0x00FFFFFF)
                        LinearGradient(
                            sx0, sy0, ex, ey,
                            intArrayOf(tailColor, midColor, headColor),
                            floatArrayOf(0f, 0.42f, 1f),
                            Shader.TileMode.CLAMP
                        )
                    }
                } else {
                    null
                }
            },
            setColor = { fillPaint.color = it }
        )
        canvas.drawPath(ribbonPath, fillPaint)
        if (shouldDrawPreview) {
            drawPreviewPill(canvas)
        }

        // 持续刷新以驱动流星彗尾自然收回与抬手淡出（手指久停已全消时停止空转）
        if (!active || smoothAge[count - 1] > 0.01f) {
            postInvalidateOnAnimation()
        }
    }

    private fun drawPreviewPill(canvas: Canvas) {
        val label = if (cancelArmed) "× 松手取消" else (livePreviewText ?: return)
        val padH = 12f * density
        val pillH = 30f * density
        val textW = previewTextPaint.measureText(label)
        val pillW = max(56f * density, textW + padH * 2f)

        val viewW = width.toFloat().coerceAtLeast(pillW + 8f * density)
        val margin = 6f * density
        val cx = lastAnchorX.coerceIn(pillW * 0.5f + margin, viewW - pillW * 0.5f - margin)
        val cy = max(pillH * 0.5f + 4f * density, min(lastAnchorY - 56f * density, pillH * 0.5f + 12f * density))

        previewRect.set(cx - pillW * 0.5f, cy - pillH * 0.5f, cx + pillW * 0.5f, cy + pillH * 0.5f)
        val corner = pillH * 0.5f

        val bgRgb = theme.popupBackgroundColor and 0x00FFFFFF
        previewBgPaint.color = (232 shl 24) or bgRgb
        if (cancelArmed) {
            previewStrokePaint.color = 0xDDE53935.toInt()
            previewTextPaint.color = 0xFFE53935.toInt()
        } else {
            val accentRgb = theme.accentKeyBackgroundColor and 0x00FFFFFF
            previewStrokePaint.color = (185 shl 24) or accentRgb
            previewTextPaint.color = theme.popupTextColor
        }

        canvas.drawRoundRect(previewRect, corner, corner, previewBgPaint)
        canvas.drawRoundRect(previewRect, corner, corner, previewStrokePaint)
        val fm = previewTextPaint.fontMetrics
        val baseline = cy - (fm.ascent + fm.descent) * 0.5f
        canvas.drawText(label, cx, baseline, previewTextPaint)
    }

    private fun buildSmoothedCurve(refTimeMs: Long): Int {
        val n = rawPoints.size
        if (n < 2) return 0
        var outCount = 0
        val maxOut = smoothX.size - 1
        val segSamples = if (n > 28) 3 else 5

        for (i in 0 until n - 1) {
            val p0 = rawPoints[max(0, i - 1)]
            val p1 = rawPoints[i]
            val p2 = rawPoints[i + 1]
            val p3 = rawPoints[min(n - 1, i + 2)]

            for (s in 0 until segSamples) {
                if (outCount >= maxOut) break
                val t = s.toFloat() / segSamples.toFloat()
                val t2 = t * t
                val t3 = t2 * t
                val x = 0.5f * (
                    (2f * p1.x) +
                        (-p0.x + p2.x) * t +
                        (2f * p0.x - 5f * p1.x + 4f * p2.x - p3.x) * t2 +
                        (-p0.x + 3f * p1.x - 3f * p2.x + p3.x) * t3
                    )
                val y = 0.5f * (
                    (2f * p1.y) +
                        (-p0.y + p2.y) * t +
                        (2f * p0.y - 5f * p1.y + 4f * p2.y - p3.y) * t2 +
                        (-p0.y + 3f * p1.y - 3f * p2.y + p3.y) * t3
                    )
                val tInterp = p1.tMs + ((p2.tMs - p1.tMs) * t).toLong()
                val ageMs = (refTimeMs - tInterp).coerceAtLeast(0L)
                val life = (1f - ageMs.toFloat() / trailWindowMs.toFloat()).coerceIn(0f, 1f)
                smoothX[outCount] = x
                smoothY[outCount] = y
                smoothAge[outCount] = life
                outCount++
            }
        }

        // 末尾最新触控点
        val last = rawPoints[n - 1]
        val lastAge = (refTimeMs - last.tMs).coerceAtLeast(0L)
        smoothX[outCount] = last.x
        smoothY[outCount] = last.y
        smoothAge[outCount] = (1f - lastAge.toFloat() / trailWindowMs.toFloat()).coerceIn(0f, 1f)
        outCount++

        // 跳过头部已经完全消散的点，确保丝带尾尖始终丝滑从 0 起步
        var firstVisible = 0
        while (firstVisible < outCount - 2 && smoothAge[firstVisible] <= 0.01f) {
            firstVisible++
        }
        if (firstVisible > 0) {
            val remain = outCount - firstVisible
            System.arraycopy(smoothX, firstVisible, smoothX, 0, remain)
            System.arraycopy(smoothY, firstVisible, smoothY, 0, remain)
            System.arraycopy(smoothAge, firstVisible, smoothAge, 0, remain)
            outCount = remain
        }
        return outCount
    }

    private fun buildRibbonPath(path: Path, count: Int, maxHalfW: Float) {
        path.reset()
        if (count < 2) return

        var lastNx = 0f
        var lastNy = 1f
        for (i in 0 until count) {
            val prev = max(0, i - 1)
            val next = min(count - 1, i + 1)
            val tx = smoothX[next] - smoothX[prev]
            val ty = smoothY[next] - smoothY[prev]
            val len = hypot(tx.toDouble(), ty.toDouble()).toFloat()
            val nx: Float
            val ny: Float
            if (len > 0.001f) {
                nx = -ty / len
                ny = tx / len
                lastNx = nx
                lastNy = ny
            } else {
                nx = lastNx
                ny = lastNy
            }

            // 结合空间位置进度与时间生命值，保证尾尖永远收尖到 0、头部饱满圆润
            val posFrac = i.toFloat() / (count - 1).toFloat()
            val factor = min(posFrac, smoothAge[i]).coerceIn(0f, 1f)
            val hw = maxHalfW * factor.toDouble().pow(1.12).toFloat()

            leftX[i] = smoothX[i] + nx * hw
            leftY[i] = smoothY[i] + ny * hw
            rightX[i] = smoothX[i] - nx * hw
            rightY[i] = smoothY[i] - ny * hw
        }

        path.moveTo(leftX[0], leftY[0])
        for (i in 1 until count) {
            path.lineTo(leftX[i], leftY[i])
        }

        // 指尖圆润端帽（沿切线向前凸出半圆，无缝衔接左右边界）
        val tipX = smoothX[count - 1]
        val tipY = smoothY[count - 1]
        val tipHw = maxHalfW * smoothAge[count - 1].toDouble().pow(1.12).toFloat()
        if (tipHw > 0.5f) {
            val dirX = lastNy // 切线方向 = (lastNy, -lastNx)
            val dirY = -lastNx
            val ctrlX = tipX + dirX * tipHw * 1.35f
            val ctrlY = tipY + dirY * tipHw * 1.35f
            path.quadTo(ctrlX, ctrlY, rightX[count - 1], rightY[count - 1])
        } else {
            path.lineTo(rightX[count - 1], rightY[count - 1])
        }

        for (i in count - 2 downTo 0) {
            path.lineTo(rightX[i], rightY[i])
        }
        path.close()
    }

    internal companion object {
        /**
         * 配置轨迹画笔：启用 LinearGradient Shader 时强制把 paint.color 复位为不透明白 (alpha = 255)，
         * 避免上一帧 sameEnds 淡出末帧将 paint.alpha 写为 0 后，经 Skia 乘法永久污染后续滑行渐变（“没墨”缺陷），
         * 也避免 Aurora 柔光层被 glowHead 的 alpha 二次乘算衰减。
         */
        inline fun applyTrailPaint(
            useShader: Boolean,
            solidColor: Int,
            setShaderEnabled: (Boolean) -> Unit,
            setColor: (Int) -> Unit
        ) {
            if (useShader) {
                setShaderEnabled(true)
                setColor(0xFFFFFFFF.toInt())
            } else {
                setShaderEnabled(false)
                setColor(solidColor)
            }
        }
    }
}
