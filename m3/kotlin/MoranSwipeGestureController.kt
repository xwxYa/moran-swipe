/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — TextKeyboard 字母区滑行手势捕获、三行字母包围盒归一化与轨迹绘制桥接
 *
 * 工程契约：
 *   1. 起点不在 26 字母键上（如空格/退格/回车/符号）立刻放行，100% 保留原生空格移光标与退格左滑选词。
 *   2. 移动距离未越过判定阈值前放行原事件，单点按键零延迟、双指滚键快打零干扰。
 *   3. 严格按 Q/A/Z 三行 26 字母 KeyView 的实时包围盒归一化 (x, y) 与 26 键心到 [0, 1]（不含第 4 行空格栏），
 *      与训练分布像素级一致，天然适配 83% 右手/左手单手模式与任意键盘高度。
 */
package org.fcitx.fcitx5.android.input.moran

import android.content.Context
import android.graphics.Rect
import android.os.Handler
import android.os.Looper
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import org.fcitx.fcitx5.android.input.keyboard.KeyView
import org.fcitx.fcitx5.android.input.keyboard.TextKeyView
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

class MoranSwipeGestureController(
    private val context: Context,
    private val keyboardRoot: ViewGroup,
    private val onCancelNativeTouch: (MotionEvent) -> Unit,
    private val onSwipeDecoded: (List<MoranSwipeCandidate>) -> Unit
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val engine by lazy { MoranOnnxEngine.getInstance(context) }

    var enabled: Boolean = true
    var overlayView: MoranSwipeOverlayView? = null

    private var tracking = false
    private var swiping = false
    private var activePointerId = MotionEvent.INVALID_POINTER_ID
    private var startX = 0f
    private var startY = 0f

    private val rawX = ArrayList<Float>(128)
    private val rawY = ArrayList<Float>(128)
    private val rawT = ArrayList<Double>(128)

    // 26 字母 KeyView 实时索引（a..z -> View），布局变更时动态刷新坐标
    private val letterViews = arrayOfNulls<View>(26)
    private val letterRects = Array(26) { Rect() }
    private var alphaLeft = 0f
    private var alphaTop = 0f
    private var alphaWidth = 1f
    private var alphaHeight = 1f
    private var avgKeyWidth = 0f
    private val normalizedKeyCenters = DoubleArray(52)
    private var geometryReady = false

    fun warmup() {
        if (enabled) {
            engine.warmupAsync()
        }
    }

    /** 扫描 TextKeyboard 中的 26 个字母键并计算三行字母区真实包围盒与归一化键心。 */
    private fun refreshLetterGeometry(): Boolean {
        if (keyboardRoot.width <= 0 || keyboardRoot.height <= 0) return false
        var foundCount = 0
        for (i in 0 until 26) {
            if (letterViews[i] != null) foundCount++
        }
        if (foundCount < 26) {
            findLetterViewsRecursive(keyboardRoot)
        }

        var minL = Int.MAX_VALUE
        var minT = Int.MAX_VALUE
        var maxR = Int.MIN_VALUE
        var maxB = Int.MIN_VALUE
        var sumW = 0f
        var valid = 0
        val tmpRect = Rect()

        for (i in 0 until 26) {
            val v = letterViews[i] ?: continue
            if (v.width <= 0 || v.height <= 0) continue
            tmpRect.set(0, 0, v.width, v.height)
            try {
                keyboardRoot.offsetDescendantRectToMyCoords(v, tmpRect)
            } catch (_: Throwable) {
                continue
            }
            letterRects[i].set(tmpRect)
            if (tmpRect.left < minL) minL = tmpRect.left
            if (tmpRect.top < minT) minT = tmpRect.top
            if (tmpRect.right > maxR) maxR = tmpRect.right
            if (tmpRect.bottom > maxB) maxB = tmpRect.bottom
            sumW += tmpRect.width()
            valid++
        }

        if (valid < 26 || maxR <= minL || maxB <= minT) {
            geometryReady = false
            return false
        }

        alphaLeft = minL.toFloat()
        alphaTop = minT.toFloat()
        alphaWidth = (maxR - minL).toFloat()
        alphaHeight = (maxB - minT).toFloat()
        avgKeyWidth = sumW / 26f

        for (i in 0 until 26) {
            val r = letterRects[i]
            val cx = (r.left + r.right) * 0.5
            val cy = (r.top + r.bottom) * 0.5
            normalizedKeyCenters[i * 2] = (cx - alphaLeft) / alphaWidth
            normalizedKeyCenters[i * 2 + 1] = (cy - alphaTop) / alphaHeight
        }
        geometryReady = true
        return true
    }

    private fun findLetterViewsRecursive(group: ViewGroup) {
        for (i in 0 until group.childCount) {
            val child = group.getChildAt(i)
            if (child is TextKeyView) {
                val txt = child.mainText.text?.toString()?.trim()
                if (txt != null && txt.length == 1) {
                    val ch = txt[0].lowercaseChar()
                    if (ch in 'a'..'z') {
                        letterViews[ch - 'a'] = child
                    }
                }
            } else if (child is ViewGroup && child !is KeyView) {
                findLetterViewsRecursive(child)
            }
        }
    }

    private fun isPointInLetterKey(x: Float, y: Float): Boolean {
        val xi = x.toInt()
        val yi = y.toInt()
        for (i in 0 until 26) {
            if (letterRects[i].contains(xi, yi)) return true
        }
        return false
    }

    /**
     * 在 TextKeyboard.dispatchTouchEvent 入口调用。
     * 返回 true 表示当前事件已被滑行控制器消费，无需再派发给子 KeyView。
     */
    fun onDispatchTouchEvent(ev: MotionEvent): Boolean {
        if (!enabled) {
            resetTracking()
            return false
        }

        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                resetTracking()
                if (ev.pointerCount == 1 && refreshLetterGeometry()) {
                    val x = ev.x
                    val y = ev.y
                    if (isPointInLetterKey(x, y)) {
                        tracking = true
                        swiping = false
                        activePointerId = ev.getPointerId(0)
                        startX = x
                        startY = y
                        rawX.add(x)
                        rawY.add(y)
                        rawT.add(ev.eventTime.toDouble())
                        engine.warmupAsync()
                    }
                }
                return false
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                // 双指同时落屏（高速双手打字）：若尚未进入滑行态则立刻放弃追踪，让双指滚键零延迟通过
                if (tracking && !swiping) {
                    resetTracking()
                    return false
                }
                return swiping
            }

            MotionEvent.ACTION_MOVE -> {
                if (!tracking) return false
                val pIdx = ev.findPointerIndex(activePointerId)
                if (pIdx < 0) return swiping

                // 收集全部历史高刷触控点，避免高速划词丢拐点
                val hist = ev.historySize
                for (h in 0 until hist) {
                    appendRawPoint(
                        ev.getHistoricalX(pIdx, h),
                        ev.getHistoricalY(pIdx, h),
                        ev.getHistoricalEventTime(h).toDouble()
                    )
                }
                val curX = ev.getX(pIdx)
                val curY = ev.getY(pIdx)
                appendRawPoint(curX, curY, ev.eventTime.toDouble())

                if (!swiping) {
                    val dist = hypot((curX - startX).toDouble(), (curY - startY).toDouble()).toFloat()
                    val density = context.resources.displayMetrics.density
                    val threshold = max(avgKeyWidth * 0.58f, 18f * density)
                    if (dist >= threshold) {
                        swiping = true
                        // 向原生键盘发送 ACTION_CANCEL 彻底取消按键单点与长按预览气泡
                        val cancelEv = MotionEvent.obtain(ev).apply {
                            action = MotionEvent.ACTION_CANCEL
                        }
                        try {
                            onCancelNativeTouch(cancelEv)
                        } finally {
                            cancelEv.recycle()
                        }
                        overlayView?.let { ov ->
                            ov.startTrail(rawX[0], rawY[0])
                            for (i in 1 until rawX.size) {
                                ov.appendPoint(rawX[i], rawY[i])
                            }
                        }
                        return true
                    }
                    return false
                } else {
                    overlayView?.appendPoint(curX, curY)
                    return true
                }
            }

            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> {
                if (!tracking) return false
                val actIdx = ev.actionIndex
                if (ev.getPointerId(actIdx) != activePointerId) {
                    return swiping
                }
                if (swiping) {
                    val endX = ev.getX(actIdx)
                    val endY = ev.getY(actIdx)
                    appendRawPoint(endX, endY, ev.eventTime.toDouble())
                    overlayView?.appendPoint(endX, endY)
                    overlayView?.finishTrail()

                    submitDecode()
                    resetTracking()
                    return true
                } else {
                    resetTracking()
                    return false
                }
            }

            MotionEvent.ACTION_CANCEL -> {
                val wasSwiping = swiping
                overlayView?.clearTrail()
                resetTracking()
                return wasSwiping
            }
        }
        return false
    }

    private fun appendRawPoint(x: Float, y: Float, tMs: Double) {
        val n = rawX.size
        if (n > 0) {
            val dx = x - rawX[n - 1]
            val dy = y - rawY[n - 1]
            if (dx * dx + dy * dy < 1.5f && tMs - rawT[n - 1] < 8.0) return
        }
        rawX.add(x)
        rawY.add(y)
        rawT.add(tMs)
    }

    private fun submitDecode() {
        val n = rawX.size
        if (n < 2 || !geometryReady || alphaWidth <= 1f || alphaHeight <= 1f) return
        val xs = DoubleArray(n) { i ->
            min(1.35, max(-0.35, ((rawX[i] - alphaLeft) / alphaWidth).toDouble()))
        }
        val ys = DoubleArray(n) { i ->
            min(1.45, max(-0.35, ((rawY[i] - alphaTop) / alphaHeight).toDouble()))
        }
        val ts = DoubleArray(n) { i -> rawT[i] }
        val centersCopy = normalizedKeyCenters.copyOf()

        engine.decodeAsync(xs, ys, ts, centersCopy, topK = 5) { result ->
            if (result.candidates.isNotEmpty()) {
                mainHandler.post {
                    onSwipeDecoded(result.candidates)
                }
            }
        }
    }

    fun resetTracking() {
        tracking = false
        swiping = false
        activePointerId = MotionEvent.INVALID_POINTER_ID
        rawX.clear()
        rawY.clear()
        rawT.clear()
    }
}
