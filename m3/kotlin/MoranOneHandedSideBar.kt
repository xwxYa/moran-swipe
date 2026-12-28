/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4 — 单手模式留白侧边快捷栏（展开全宽 / 切换左右手 / 进入自由调整框）与自绘锐利矢量图标
 */
package org.fcitx.fcitx5.android.input.moran

import android.annotation.SuppressLint
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import androidx.core.graphics.ColorUtils
import org.fcitx.fcitx5.android.data.theme.Theme
import splitties.dimensions.dp
import kotlin.math.min

enum class MoranSideIconKind {
    EXPAND_FULL,
    FLIP_LEFT,
    FLIP_RIGHT,
    RESIZE_FREE,
    ONE_HANDED_QUICK
}

class MoranVectorIconDrawable(
    private val kind: MoranSideIconKind,
    private val color: Int,
    private val strokeWidthPx: Float,
    private val intrinsicSizePx: Int = -1,
    private val radiusRatio: Float = 0.22f
) : Drawable() {

    override fun getIntrinsicWidth(): Int = intrinsicSizePx

    override fun getIntrinsicHeight(): Int = intrinsicSizePx

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        this.color = this@MoranVectorIconDrawable.color
        strokeWidth = strokeWidthPx
    }

    private val dashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        this.color = ColorUtils.setAlphaComponent(this@MoranVectorIconDrawable.color, 175)
        strokeWidth = strokeWidthPx * 0.85f
    }

    private val path = Path()
    private val rect = RectF()

    override fun draw(canvas: Canvas) {
        val b = bounds
        val size = min(b.width(), b.height()).toFloat()
        if (size <= 0f) return
        val cx = b.exactCenterX()
        val cy = b.exactCenterY()
        val r = size * radiusRatio

        when (kind) {
            MoranSideIconKind.EXPAND_FULL -> {
                val a = r * 0.48f
                val inner = r * 0.28f
                for (sx in intArrayOf(-1, 1)) {
                    for (sy in intArrayOf(-1, 1)) {
                        val ex = cx + sx * r
                        val ey = cy + sy * r
                        canvas.drawLine(cx + sx * inner, cy + sy * inner, ex, ey, strokePaint)
                        path.reset()
                        path.moveTo(ex - sx * a, ey)
                        path.lineTo(ex, ey)
                        path.lineTo(ex, ey - sy * a)
                        canvas.drawPath(path, strokePaint)
                    }
                }
            }
            MoranSideIconKind.FLIP_LEFT -> {
                path.reset()
                path.moveTo(cx + r * 0.30f, cy - r * 0.64f)
                path.lineTo(cx - r * 0.36f, cy)
                path.lineTo(cx + r * 0.30f, cy + r * 0.64f)
                canvas.drawPath(path, strokePaint)
            }
            MoranSideIconKind.FLIP_RIGHT -> {
                path.reset()
                path.moveTo(cx - r * 0.30f, cy - r * 0.64f)
                path.lineTo(cx + r * 0.36f, cy)
                path.lineTo(cx - r * 0.30f, cy + r * 0.64f)
                canvas.drawPath(path, strokePaint)
            }
            MoranSideIconKind.RESIZE_FREE -> {
                val pad = r * 0.94f
                rect.set(cx - pad, cy - pad, cx + pad, cy + pad)
                val dash = pad * 0.42f
                dashPaint.pathEffect = DashPathEffect(floatArrayOf(dash, dash * 0.72f), 0f)
                canvas.drawRoundRect(rect, pad * 0.30f, pad * 0.30f, dashPaint)
                val arm = pad * 0.54f
                path.reset()
                path.moveTo(rect.left, rect.top + arm)
                path.lineTo(rect.left, rect.top)
                path.lineTo(rect.left + arm, rect.top)
                path.moveTo(rect.right - arm, rect.bottom)
                path.lineTo(rect.right, rect.bottom)
                path.lineTo(rect.right, rect.bottom - arm)
                canvas.drawPath(path, strokePaint)
            }
            MoranSideIconKind.ONE_HANDED_QUICK -> {
                // 极简手机框 + 右下角单手键盘区域示意，一眼识别「一键单手」
                val halfW = r * 0.84f
                val halfH = r * 1.02f
                rect.set(cx - halfW, cy - halfH, cx + halfW, cy + halfH)
                canvas.drawRoundRect(rect, r * 0.24f, r * 0.24f, strokePaint)
                // 右下缩进小键盘块
                val kbL = cx - halfW * 0.18f
                val kbT = cy + halfH * 0.08f
                val kbR = cx + halfW * 0.78f
                val kbB = cy + halfH * 0.78f
                rect.set(kbL, kbT, kbR, kbB)
                canvas.drawRoundRect(rect, r * 0.12f, r * 0.12f, strokePaint)
                // 左中一个小向右箭头暗示靠边缩进
                val ax = cx - halfW * 0.56f
                val ay = cy + halfH * 0.43f
                val asz = r * 0.20f
                path.reset()
                path.moveTo(ax - asz * 0.4f, ay - asz)
                path.lineTo(ax + asz * 0.6f, ay)
                path.lineTo(ax - asz * 0.4f, ay + asz)
                canvas.drawPath(path, strokePaint)
            }
        }
    }

    override fun setAlpha(alpha: Int) {
        strokePaint.alpha = alpha
        dashPaint.alpha = (alpha * 0.68f).toInt()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        strokePaint.colorFilter = colorFilter
        dashPaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

@SuppressLint("ViewConstructor")
class MoranOneHandedSideBar(
    context: Context,
    private val theme: Theme,
    private val isLeftSide: Boolean,
    private val onExpandFull: () -> Unit,
    private val onFlipHand: () -> Unit,
    private val onEnterResize: () -> Unit
) : FrameLayout(context) {

    private val maxColumnWidthPx = context.dp(68)
    private val edgeMarginPx = context.dp(4)

    private val buttonsColumn = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER_HORIZONTAL
    }

    init {
        isClickable = true
        // 与键盘辅助功能键（?123 / 地球 / 退格）保持一致的柔和灰阶与纤细笔触
        val iconColor = ColorUtils.setAlphaComponent(theme.altKeyTextColor, 225)
        val circleBg = if (theme.isDark) {
            ColorUtils.blendARGB(theme.keyBackgroundColor, Color.WHITE, 0.08f)
        } else {
            ColorUtils.setAlphaComponent(Color.WHITE, 238)
        }
        val rippleColor = ColorUtils.setAlphaComponent(theme.accentKeyBackgroundColor, 48)
        val strokeW = context.dp(1.55f)

        fun makeCircleBtn(kind: MoranSideIconKind, desc: String, onClick: () -> Unit): ImageView {
            val bg = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(circleBg)
            }
            val ripple = RippleDrawable(ColorStateList.valueOf(rippleColor), bg, null)
            return ImageView(context).apply {
                contentDescription = desc
                background = ripple
                scaleType = ImageView.ScaleType.CENTER_INSIDE
                elevation = if (theme.isDark) context.dp(1f) else context.dp(1.2f)
                setImageDrawable(MoranVectorIconDrawable(kind, iconColor, strokeW, radiusRatio = 0.215f))
                setOnClickListener { v ->
                    v.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                    onClick()
                }
            }
        }

        val btnExpand = makeCircleBtn(MoranSideIconKind.EXPAND_FULL, "展开全宽", onExpandFull)
        val btnFlip = makeCircleBtn(
            if (isLeftSide) MoranSideIconKind.FLIP_LEFT else MoranSideIconKind.FLIP_RIGHT,
            "切换单手方向",
            onFlipHand
        )
        val btnResize = makeCircleBtn(MoranSideIconKind.RESIZE_FREE, "自由调整键盘", onEnterResize)

        val btnSize = context.dp(38)
        val vPad = context.dp(8)
        buttonsColumn.setPadding(0, vPad, 0, vPad)

        fun addWeightedSlot(btn: View) {
            val slot = FrameLayout(context)
            slot.addView(btn, LayoutParams(btnSize, btnSize, Gravity.CENTER))
            buttonsColumn.addView(
                slot,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    0,
                    1f
                )
            )
        }

        addWeightedSlot(btnExpand)
        addWeightedSlot(btnFlip)
        addWeightedSlot(btnResize)

        addView(
            buttonsColumn,
            LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT, Gravity.CENTER)
        )
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val availW = MeasureSpec.getSize(widthMeasureSpec)
        val lp = buttonsColumn.layoutParams as LayoutParams
        if (availW > maxColumnWidthPx) {
            val dockGravity = if (isLeftSide) {
                Gravity.END or Gravity.CENTER_VERTICAL
            } else {
                Gravity.START or Gravity.CENTER_VERTICAL
            }
            val startMargin = if (isLeftSide) 0 else edgeMarginPx
            val endMargin = if (isLeftSide) edgeMarginPx else 0
            if (lp.width != maxColumnWidthPx || lp.gravity != dockGravity ||
                lp.marginStart != startMargin || lp.marginEnd != endMargin
            ) {
                lp.width = maxColumnWidthPx
                lp.gravity = dockGravity
                lp.marginStart = startMargin
                lp.marginEnd = endMargin
                buttonsColumn.layoutParams = lp
            }
        } else if (lp.width != LayoutParams.MATCH_PARENT || lp.gravity != Gravity.CENTER ||
            lp.marginStart != 0 || lp.marginEnd != 0
        ) {
            lp.width = LayoutParams.MATCH_PARENT
            lp.gravity = Gravity.CENTER
            lp.marginStart = 0
            lp.marginEnd = 0
            buttonsColumn.layoutParams = lp
        }
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }

    fun setButtonsVisible(visible: Boolean) {
        buttonsColumn.visibility = if (visible) View.VISIBLE else View.GONE
    }
}
