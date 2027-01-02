/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3/M4-A — TextKeyboard 字母区滑行手势捕获 + 全尺寸单点动态热区吸附 + 轨迹/热区浮层桥接
 *
 * 工程契约：
 *   1. 起点不在 26 字母键上（如空格/退格/回车/符号）立刻放行，100% 保留原生空格移光标与退格左滑选词。
 *   2. 移动距离未越过判定阈值前保持单点态；若在安全核外命中动态热区吸附，锁定稳定 (shiftX, shiftY)
 *      贯穿整个 DOWN -> MOVE -> UP 周期派发偏移副本（用毕立即 recycle），防漂出键帽或打乱上滑符号。
 *   3. 滑行起滑阈值判定、滑行轨迹与采样器始终使用未经修改的原始物理坐标，与滑行/双指滚键零冲突。
 *   4. 严格按 Q/A/Z 三行 26 字母 KeyView 的实时包围盒归一化 (x, y) 与 26 键心到 [0, 1]，
 *      天然适配 100% 全宽、60%~97% 单手窄屏、左右手及任意屏幕分辨率。
 */
package org.fcitx.fcitx5.android.input.moran

import android.content.Context
import android.graphics.Rect
import android.graphics.RectF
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

data class RecordedTapPoint(
    val rawCh: Char,
    val finalCh: Char,
    val normX: Double,
    val normY: Double,
    val dxKw: Double,
    val dyKh: Double,
    val absorbed: Boolean,
    val bucket: TapBiasBucket
)

class MoranSwipeGestureController(
    private val context: Context,
    private val keyboardRoot: ViewGroup,
    private val onDispatchNativeTouch: (MotionEvent) -> Boolean,
    private val onSwipeDecoded: (
        List<MoranSwipeCandidate>,
        MoranSwipeTrace?,
        MoranSwipeCoordinator.PendingAdaptMeta?
    ) -> Unit
) {
    companion object {
        /**
         * 全四周字母区外自动取消判定（含迟滞防抖）：
         * 正常滑行落点始终在 Q~P / A~L / Z~M 三行字母包围盒内；
         * 手指拖入上方工具栏、左右单手留白或底部空格/符号行即进入取消武装态，
         * 需缩回更靠里的安全内框才解除取消，彻底杜绝边缘闪烁。
         */
        fun computeCancelArmed(
            x: Float,
            y: Float,
            alphaLeft: Float,
            alphaTop: Float,
            alphaRight: Float,
            alphaBottom: Float,
            avgKeyWidth: Float,
            avgKeyHeight: Float,
            currentlyArmed: Boolean
        ): Boolean {
            if (avgKeyWidth <= 1f || avgKeyHeight <= 1f || alphaRight <= alphaLeft || alphaBottom <= alphaTop) {
                return false
            }
            return if (!currentlyArmed) {
                y < alphaTop - avgKeyHeight * 0.25f ||
                    y > alphaBottom + avgKeyHeight * 0.32f ||
                    x < alphaLeft - avgKeyWidth * 0.35f ||
                    x > alphaRight + avgKeyWidth * 0.35f
            } else {
                val backInside = y >= alphaTop - avgKeyHeight * 0.08f &&
                    y <= alphaBottom + avgKeyHeight * 0.14f &&
                    x >= alphaLeft - avgKeyWidth * 0.15f &&
                    x <= alphaRight + avgKeyWidth * 0.15f
                !backInside
            }
        }

        /** 原地按住接近 Fcitx5 长按弹窗时长即锁定为长按选符号态，后续大幅左右拖动绝不打断。 */
        fun shouldLockLongPress(holdMs: Long, configuredLongPressDelayMs: Long): Boolean {
            val threshold = (configuredLongPressDelayMs - 20L).coerceIn(180L, 600L)
            return holdMs >= threshold
        }
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    val engine: MoranOnnxEngine by lazy { MoranOnnxEngine.getInstance(context) }

    var enabled: Boolean = true
    var englishSwipeEnabled: Boolean = true
    var mixedEnglishSwipeEnabled: Boolean = true
    var grammarRerankEnabled: Boolean = true
    var openSyllableEnabled: Boolean = true
    var livePreviewEnabled: Boolean = true
    var personalAdaptEnabled: Boolean = true
    var cancelAboveTopEnabled: Boolean = true
    var captureTrace: Boolean = false
    var tapHeatmapStrength: TapHeatmapStrength = TapHeatmapStrength.Standard
    var tapAdaptiveBiasEnabled: Boolean = true
    var tapDebugOverlayEnabled: Boolean = false
    var brokenCodeMode: BrokenCodeCorrectionMode = BrokenCodeCorrectionMode.ChipOnly

    // 由 Fcitx5 真实状态广播实时更新的输入上下文
    @Volatile
    var isPasswordSuspended: Boolean = false
        set(value) {
            if (value && !field) engine.resetPersonalContext()
            field = value
        }
    @Volatile
    var isAsciiMode: Boolean = false
        set(value) {
            if (value && !field) engine.resetPersonalContext()
            field = value
        }
    @Volatile
    var currentRawPreedit: String = ""
    @Volatile
    var isAuxGuardedAfterSwipe: Boolean = false

    var layoutContextProvider: ((alphaW: Float, alphaH: Float) -> MoranKeyboardContext)? = null
    var oneHandedBucketProvider: (() -> TapBiasBucket)? = null
    var capsModeProvider: (() -> Int)? = null
    var longPressDelayProvider: (() -> Long)? = null
    var textBeforeCursorProvider: (() -> CharSequence?)? = null
    var onEnglishSwipeDecoded: ((List<MoranSwipeCandidate>, Int) -> Unit)? = null
    var onLivePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null
    var onLetterTapSample: ((MoranTapSample) -> Unit)? = null
    var onLetterTapCommitted: ((RecordedTapPoint) -> Unit)? = null
    var overlayView: MoranSwipeOverlayView? = null
    var debugOverlayView: MoranTapDebugOverlayView? = null

    private var tracking = false
    private var swiping = false
    private var swipeIsEnglish = false
    private var swipeCapsMode = MoranEnglishSwipeHelper.CAPS_NONE
    private var longPressLocked = false
    private var downTimeMs = 0L
    private var swipeStartTimeMs = 0L
    private var cancelArmed = false
    private var lastPreviewText: String? = null
    private var swipeSeqId = 0L
    private var lastPreviewAtMs = 0L
    private var activePointerId = MotionEvent.INVALID_POINTER_ID
    private var startX = 0f
    private var startY = 0f

    // 全生命周期单点热区吸附状态（保证 DOWN -> MOVE -> UP 坐标一致且零泄漏）
    private var tapShiftActive = false
    private var tapShiftX = 0f
    private var tapShiftY = 0f
    private var tapRawKeyIdx = -1
    private var tapTargetKeyIdx = -1

    private val rawX = ArrayList<Float>(128)
    private val rawY = ArrayList<Float>(128)
    private val rawT = ArrayList<Double>(128)

    // 26 字母 KeyView 实时索引（a..z -> View），布局变更时动态刷新坐标
    private val letterViews = arrayOfNulls<View>(26)
    private val letterRects = Array(26) { Rect() }
    private val letterRectFs = Array(26) { RectF() }
    private var alphaLeft = 0f
    private var alphaTop = 0f
    private var alphaWidth = 1f
    private var alphaHeight = 1f
    private var avgKeyWidth = 0f
    private var avgKeyHeight = 0f
    private val normalizedKeyCenters = DoubleArray(52)
    private val pixelKeyCenters = FloatArray(52)
    private val debugWeights = FloatArray(26)
    private var geometryReady = false

    fun warmup() {
        if (enabled || tapHeatmapStrength != TapHeatmapStrength.Off || brokenCodeMode != BrokenCodeCorrectionMode.Off) {
            engine.warmupAsync()
        }
    }

    fun currentKeyWidthNorm(): Double = if (alphaWidth > 1f) (avgKeyWidth / alphaWidth).toDouble() else 0.10
    fun currentKeyHeightNorm(): Double = if (alphaHeight > 1f) (avgKeyHeight / alphaHeight).toDouble() else (1.0 / 3.0)
    fun currentKeyWidthPx(): Double = avgKeyWidth.toDouble().coerceAtLeast(18.0)
    fun currentKeyHeightPx(): Double = avgKeyHeight.toDouble().coerceAtLeast(28.0)
    fun copyNormalizedKeyCenters(): DoubleArray = normalizedKeyCenters.copyOf()
    fun hasGeometryReady(): Boolean = geometryReady

    /** 当真实 preedit / 布局 / 设置变化时刷新调试热区浮层。 */
    fun refreshDebugHeatmap() {
        val dbg = debugOverlayView ?: return
        val activeDbg = tapDebugOverlayEnabled && !isPasswordSuspended
        dbg.setDebugEnabled(activeDbg)
        if (!activeDbg) return
        if (!geometryReady && !refreshLetterGeometry()) return
        val corrector = engine.tapCorrector ?: return
        val (ctxActive, prefix) = MoranInputContextGuard.extractMoranPrefix(
            currentRawPreedit, isAsciiMode, isPasswordSuspended
        )
        val bucket = oneHandedBucketProvider?.invoke() ?: TapBiasBucket.Full
        val bias = if (tapAdaptiveBiasEnabled) engine.tapBiasTracker.get(bucket) else TapBiasVector()
        if (ctxActive && tapHeatmapStrength != TapHeatmapStrength.Off) {
            corrector.computeDebugHeatWeights(prefix, isAuxGuardedAfterSwipe, debugWeights)
        } else {
            debugWeights.fill(0f)
        }
        val modeTag = if (!ctxActive) "SILENT" else "${tapHeatmapStrength.name}/${bucket.name}"
        val badge = String.format(
            "%s p='%s' b=(%+.2f,%+.2f)",
            modeTag,
            prefix.takeLast(6),
            bias.biasXKw,
            bias.biasYKh
        )
        dbg.updateHeatState(letterRectFs, debugWeights, badge)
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
        var sumH = 0f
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
            letterRectFs[i].set(tmpRect)
            if (tmpRect.left < minL) minL = tmpRect.left
            if (tmpRect.top < minT) minT = tmpRect.top
            if (tmpRect.right > maxR) maxR = tmpRect.right
            if (tmpRect.bottom > maxB) maxB = tmpRect.bottom
            sumW += tmpRect.width()
            sumH += tmpRect.height()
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
        avgKeyHeight = sumH / 26f

        for (i in 0 until 26) {
            val r = letterRects[i]
            val cx = (r.left + r.right) * 0.5
            val cy = (r.top + r.bottom) * 0.5
            normalizedKeyCenters[i * 2] = (cx - alphaLeft) / alphaWidth
            normalizedKeyCenters[i * 2 + 1] = (cy - alphaTop) / alphaHeight
            pixelKeyCenters[i * 2] = cx.toFloat()
            pixelKeyCenters[i * 2 + 1] = cy.toFloat()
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

    private fun findLetterKeyIndex(x: Float, y: Float): Int {
        val xi = x.toInt()
        val yi = y.toInt()
        for (i in 0 until 26) {
            if (letterRects[i].contains(xi, yi)) return i
        }
        return -1
    }

    private fun dispatchShiftedNative(ev: MotionEvent, sx: Float, sy: Float): Boolean {
        val copy = MotionEvent.obtain(ev)
        copy.offsetLocation(sx, sy)
        return try {
            onDispatchNativeTouch(copy)
        } finally {
            copy.recycle()
        }
    }

    private fun buildLayoutContext(): MoranKeyboardContext {
        val custom = layoutContextProvider?.invoke(alphaWidth, alphaHeight)
        if (custom != null) return custom
        val dm = context.resources.displayMetrics
        return MoranKeyboardContext(
            screenW = dm.widthPixels,
            screenH = dm.heightPixels,
            density = dm.density,
            alphaW = alphaWidth,
            alphaH = alphaHeight,
            oneHandedMode = "Unknown",
            widthPercent = 100,
            heightPercent = 0,
            horizontalBias = 50,
            bottomPaddingDp = 0
        )
    }

    /**
     * 在 TextKeyboard.dispatchTouchEvent 入口调用。
     * 返回 true 表示当前事件已被控制器消费（含已通过偏移副本派发给子 KeyView），无需再调用 super.dispatchTouchEvent(ev)。
     */
    fun onDispatchTouchEvent(ev: MotionEvent): Boolean {
        val needTrack = enabled || captureTrace || tapHeatmapStrength != TapHeatmapStrength.Off ||
            brokenCodeMode != BrokenCodeCorrectionMode.Off || tapDebugOverlayEnabled
        if (!needTrack) {
            resetTracking()
            return false
        }

        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                resetTracking()
                if (ev.pointerCount == 1 && refreshLetterGeometry()) {
                    val x = ev.x
                    val y = ev.y
                    val hitIdx = findLetterKeyIndex(x, y)
                    if (hitIdx >= 0) {
                        tracking = true
                        swiping = false
                        longPressLocked = false
                        downTimeMs = ev.eventTime
                        activePointerId = ev.getPointerId(0)
                        startX = x
                        startY = y
                        tapRawKeyIdx = hitIdx
                        tapTargetKeyIdx = hitIdx
                        rawX.add(x)
                        rawY.add(y)
                        rawT.add(ev.eventTime.toDouble())
                        engine.warmupAsync()

                        // M4-A: 全尺寸单点动态热区吸附评估（微秒级，安全核内 100% 放行）
                        val (ctxActive, prefix) = MoranInputContextGuard.extractMoranPrefix(
                            currentRawPreedit, isAsciiMode, isPasswordSuspended
                        )
                        val corrector = engine.tapCorrector
                        if (ctxActive && tapHeatmapStrength != TapHeatmapStrength.Off && corrector != null) {
                            val nx = ((x - alphaLeft) / alphaWidth).toDouble()
                            val ny = ((y - alphaTop) / alphaHeight).toDouble()
                            val bucket = oneHandedBucketProvider?.invoke() ?: TapBiasBucket.Full
                            val decision = corrector.evaluateTap(
                                tapXNorm = nx,
                                tapYNorm = ny,
                                rawKeyIdx = hitIdx,
                                prefix = prefix,
                                keyCentersNorm = normalizedKeyCenters,
                                keyCentersPx = pixelKeyCenters,
                                keyWidthNorm = currentKeyWidthNorm(),
                                keyHeightNorm = currentKeyHeightNorm(),
                                keyWidthPx = currentKeyWidthPx(),
                                keyHeightPx = currentKeyHeightPx(),
                                density = context.resources.displayMetrics.density.toDouble(),
                                strength = tapHeatmapStrength,
                                bucket = bucket,
                                useAdaptiveBias = tapAdaptiveBiasEnabled,
                                auxGuarded = isAuxGuardedAfterSwipe
                            )
                            if (decision.absorbed) {
                                tapShiftActive = true
                                tapShiftX = decision.shiftPxX
                                tapShiftY = decision.shiftPxY
                                tapTargetKeyIdx = decision.correctedKeyIdx
                                dispatchShiftedNative(ev, tapShiftX, tapShiftY)
                                return true
                            }
                        }
                    }
                }
                return false
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                // 双指同时落屏（高速双手滚键）：尚未进入滑行态时立刻放弃追踪与吸附，让双指滚键零延迟通过
                if (tracking && !swiping) {
                    val wasShift = tapShiftActive
                    val sx = tapShiftX
                    val sy = tapShiftY
                    resetTracking()
                    if (wasShift) {
                        // 结束之前那一指偏移后的状态并把当前双指事件正常交回原生
                        val cancelPrev = MotionEvent.obtain(ev).apply {
                            action = MotionEvent.ACTION_CANCEL
                            offsetLocation(sx, sy)
                        }
                        try {
                            onDispatchNativeTouch(cancelPrev)
                        } finally {
                            cancelPrev.recycle()
                        }
                    }
                    return false
                }
                return swiping
            }

            MotionEvent.ACTION_MOVE -> {
                if (!tracking) return false
                val pIdx = ev.findPointerIndex(activePointerId)
                if (pIdx < 0) return swiping

                // 始终收集未经修改的原始高刷物理坐标，保证滑行起滑与轨迹精度零污染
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
                    if (!longPressLocked) {
                        val lpDelay = longPressDelayProvider?.invoke() ?: 300L
                        if (shouldLockLongPress(ev.eventTime - downTimeMs, lpDelay)) {
                            longPressLocked = true
                        }
                    }
                    val allowStartSwipe = enabled && !isPasswordSuspended && !longPressLocked && (!isAsciiMode || englishSwipeEnabled)
                    if (allowStartSwipe) {
                        val dist = hypot((curX - startX).toDouble(), (curY - startY).toDouble()).toFloat()
                        val density = context.resources.displayMetrics.density
                        val threshold = max(avgKeyWidth * 0.58f, 18f * density)
                        if (dist >= threshold) {
                            swiping = true
                            swipeStartTimeMs = ev.eventTime
                            swipeIsEnglish = isAsciiMode
                            swipeCapsMode = if (swipeIsEnglish) {
                                capsModeProvider?.invoke() ?: MoranEnglishSwipeHelper.CAPS_NONE
                            } else {
                                MoranEnglishSwipeHelper.CAPS_NONE
                            }
                            cancelArmed = false
                            lastPreviewText = null
                            swipeSeqId++
                            lastPreviewAtMs = 0L
                            val cancelEv = MotionEvent.obtain(ev).apply {
                                action = MotionEvent.ACTION_CANCEL
                                if (tapShiftActive) offsetLocation(tapShiftX, tapShiftY)
                            }
                            tapShiftActive = false
                            try {
                                onDispatchNativeTouch(cancelEv)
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
                    }
                    if (tapShiftActive) {
                        dispatchShiftedNative(ev, tapShiftX, tapShiftY)
                        return true
                    }
                    return false
                } else {
                    overlayView?.appendPoint(curX, curY)
                    updateCancelAndLivePreview(curX, curY, ev.eventTime)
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
                    val cancelled = cancelArmed || (
                        cancelAboveTopEnabled && computeCancelArmed(
                            x = endX,
                            y = endY,
                            alphaLeft = alphaLeft,
                            alphaTop = alphaTop,
                            alphaRight = alphaLeft + alphaWidth,
                            alphaBottom = alphaTop + alphaHeight,
                            avgKeyWidth = avgKeyWidth,
                            avgKeyHeight = avgKeyHeight,
                            currentlyArmed = false
                        )
                    )
                    swipeSeqId++
                    engine.cancelPendingPreview()
                    onLivePreviewChanged?.invoke(null, false)
                    if (cancelled) {
                        overlayView?.clearTrail()
                        resetTracking()
                        return true
                    }
                    appendRawPoint(endX, endY, ev.eventTime.toDouble())
                    overlayView?.appendPoint(endX, endY)
                    overlayView?.finishTrail()

                    submitDecode()
                    resetTracking()
                    return true
                } else {
                    val wasShift = tapShiftActive
                    val sx = tapShiftX
                    val sy = tapShiftY
                    val rawIdxSnap = tapRawKeyIdx
                    val tgtIdxSnap = tapTargetKeyIdx

                    val endX = ev.getX(actIdx)
                    val endY = ev.getY(actIdx)
                    val consumedByShift = if (wasShift) {
                        dispatchShiftedNative(ev, sx, sy)
                        true
                    } else {
                        false
                    }

                    // 记录单点样本、推送调试浮层并回传原始落点供断码纠错与 Online EMA 学习
                    if (geometryReady && alphaWidth > 1f && alphaHeight > 1f) {
                        val physicalIdx = findLetterKeyIndex(endX, endY).takeIf { it >= 0 }
                            ?: rawIdxSnap.takeIf { it >= 0 }
                            ?: findLetterKeyIndex(startX, startY)
                        if (physicalIdx in 0..25) {
                            val finalIdx = if (wasShift && tgtIdxSnap in 0..25) tgtIdxSnap else physicalIdx
                            val rawCh = ('a'.code + physicalIdx).toChar()
                            val finalCh = ('a'.code + finalIdx).toChar()
                            val nx = ((endX - alphaLeft) / alphaWidth).toDouble()
                            val ny = ((endY - alphaTop) / alphaHeight).toDouble()
                            val cx = normalizedKeyCenters[finalIdx * 2]
                            val cy = normalizedKeyCenters[finalIdx * 2 + 1]
                            val dx = nx - cx
                            val dy = ny - cy
                            val bucket = oneHandedBucketProvider?.invoke() ?: TapBiasBucket.Full

                            if (tapDebugOverlayEnabled && !isPasswordSuspended) {
                                val tgtPxX = if (wasShift) endX + sx else endX
                                val tgtPxY = if (wasShift) endY + sy else endY
                                val label = if (wasShift && rawCh != finalCh) "$rawCh->$finalCh" else "$finalCh"
                                debugOverlayView?.recordTapEvent(endX, endY, tgtPxX, tgtPxY, wasShift && rawCh != finalCh, label)
                            }

                            onLetterTapCommitted?.invoke(
                                RecordedTapPoint(
                                    rawCh = rawCh,
                                    finalCh = finalCh,
                                    normX = nx,
                                    normY = ny,
                                    dxKw = dx / max(currentKeyWidthNorm(), 1e-4),
                                    dyKh = dy / max(currentKeyHeightNorm(), 1e-4),
                                    absorbed = wasShift && rawCh != finalCh,
                                    bucket = bucket
                                )
                            )

                            if (captureTrace && !isPasswordSuspended && !isAsciiMode) {
                                onLetterTapSample?.invoke(
                                    MoranTapSample(
                                        ch = finalCh,
                                        x = nx,
                                        y = ny,
                                        dx = dx,
                                        dy = dy,
                                        layout = buildLayoutContext(),
                                        rawCh = rawCh,
                                        absorbed = wasShift && rawCh != finalCh
                                    )
                                )
                            }
                        }
                    }
                    resetTracking()
                    return consumedByShift
                }
            }

            MotionEvent.ACTION_CANCEL -> {
                val wasSwiping = swiping
                val wasShift = tapShiftActive
                val sx = tapShiftX
                val sy = tapShiftY
                overlayView?.clearTrail()
                onLivePreviewChanged?.invoke(null, false)
                resetTracking()
                if (!wasSwiping && wasShift) {
                    dispatchShiftedNative(ev, sx, sy)
                    return true
                }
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
            if (dx * dx + dy * dy < 0.25f && tMs <= rawT[n - 1]) return
        }
        rawX.add(x)
        rawY.add(y)
        rawT.add(tMs)
    }

    private fun updateCancelAndLivePreview(curX: Float, curY: Float, eventTimeMs: Long) {
        if (!geometryReady || avgKeyHeight <= 1f || alphaWidth <= 1f || alphaHeight <= 1f) return
        if (cancelAboveTopEnabled) {
            val nextArmed = computeCancelArmed(
                x = curX,
                y = curY,
                alphaLeft = alphaLeft,
                alphaTop = alphaTop,
                alphaRight = alphaLeft + alphaWidth,
                alphaBottom = alphaTop + alphaHeight,
                avgKeyWidth = avgKeyWidth,
                avgKeyHeight = avgKeyHeight,
                currentlyArmed = cancelArmed
            )
            if (nextArmed != cancelArmed) {
                cancelArmed = nextArmed
                overlayView?.setCancelArmed(cancelArmed)
                if (cancelArmed) {
                    engine.cancelPendingPreview()
                    onLivePreviewChanged?.invoke(null, true)
                    return
                } else {
                    onLivePreviewChanged?.invoke(lastPreviewText, false)
                }
            }
        }
        if (cancelArmed) return
        if (!livePreviewEnabled || isPasswordSuspended) return
        if (swipeIsEnglish && !englishSwipeEnabled) return
        val n = rawX.size
        if (n < 6 || eventTimeMs - swipeStartTimeMs < 75L || eventTimeMs - lastPreviewAtMs < 65L) return
        lastPreviewAtMs = eventTimeMs

        val seq = swipeSeqId
        val isEn = swipeIsEnglish
        val capsSnap = swipeCapsMode
        val xs = DoubleArray(n)
        val ys = DoubleArray(n)
        val ts = DoubleArray(n)
        val t0 = rawT[0]
        for (i in 0 until n) {
            xs[i] = ((rawX[i] - alphaLeft) / alphaWidth).toDouble()
            ys[i] = ((rawY[i] - alphaTop) / alphaHeight).toDouble()
            ts[i] = max(0.0, rawT[i] - t0)
        }
        val kcSnapshot = normalizedKeyCenters.copyOf()
        val bucket = oneHandedBucketProvider?.invoke() ?: TapBiasBucket.Full
        val useAdapt = personalAdaptEnabled && !isPasswordSuspended
        val cjkContext = if (!isEn && grammarRerankEnabled && !isPasswordSuspended) {
            MoranOctagramScorer.extractTrailingCjkContext(textBeforeCursorProvider?.invoke(), 6)
        } else {
            ""
        }
        engine.decodePreviewAsync(
            xs = xs,
            ys = ys,
            tsMs = ts,
            keyCenters = kcSnapshot,
            bucket = bucket,
            usePersonalAdaptation = useAdapt,
            enableOpenSyllable = openSyllableEnabled,
            englishMode = isEn,
            enableMixedEnglish = !isEn && mixedEnglishSwipeEnabled && !isPasswordSuspended,
            cjkContext = cjkContext
        ) { preview ->
            val shown = if (isEn && preview != null) {
                MoranEnglishSwipeHelper.applyCaps(preview, capsSnap)
            } else {
                preview
            }
            mainHandler.post {
                if (swiping && !cancelArmed && swipeSeqId == seq) {
                    lastPreviewText = shown
                    onLivePreviewChanged?.invoke(shown, false)
                }
            }
        }
    }

    private fun submitDecode() {
        if (!geometryReady || rawX.size < 2 || alphaWidth <= 1f || alphaHeight <= 1f) return

        val n = rawX.size
        val xs = DoubleArray(n)
        val ys = DoubleArray(n)
        val ts = DoubleArray(n)
        val t0 = rawT[0]
        for (i in 0 until n) {
            xs[i] = ((rawX[i] - alphaLeft) / alphaWidth).toDouble()
            ys[i] = ((rawY[i] - alphaTop) / alphaHeight).toDouble()
            ts[i] = max(0.0, rawT[i] - t0)
        }
        val kcSnapshot = normalizedKeyCenters.copyOf()
        val bucket = oneHandedBucketProvider?.invoke() ?: TapBiasBucket.Full
        val isEn = swipeIsEnglish
        val capsSnap = swipeCapsMode
        val useAdapt = personalAdaptEnabled && !isPasswordSuspended

        if (isEn) {
            if (!englishSwipeEnabled) return
            engine.decodeAsync(
                xs, ys, ts, kcSnapshot,
                topK = 5,
                enableOpenSyllable = openSyllableEnabled,
                bucket = bucket,
                usePersonalAdaptation = useAdapt,
                englishMode = true
            ) { res ->
                if (res.candidates.isNotEmpty()) {
                    mainHandler.post {
                        onEnglishSwipeDecoded?.invoke(res.candidates, capsSnap)
                    }
                }
            }
            return
        }

        val traceSnapshot = if (captureTrace && !isPasswordSuspended && !isAsciiMode) {
            MoranSwipeTrace(
                xs = xs.copyOf(),
                ys = ys.copyOf(),
                tsMs = ts.copyOf(),
                keyCenters = kcSnapshot.copyOf(),
                layout = buildLayoutContext()
            )
        } else {
            null
        }
        val adaptMeta = if (useAdapt && !isAsciiMode) {
            MoranSwipeCoordinator.PendingAdaptMeta(
                startX = xs.first(),
                startY = ys.first(),
                endX = xs.last(),
                endY = ys.last(),
                keyCenters = kcSnapshot.copyOf(),
                bucket = bucket
            )
        } else {
            null
        }

        val cjkContext = if (grammarRerankEnabled && !isPasswordSuspended && !isAsciiMode) {
            MoranOctagramScorer.extractTrailingCjkContext(textBeforeCursorProvider?.invoke(), 6)
        } else {
            ""
        }
        engine.decodeAsync(
            xs, ys, ts, kcSnapshot,
            topK = 5,
            enableOpenSyllable = openSyllableEnabled,
            bucket = bucket,
            usePersonalAdaptation = useAdapt,
            englishMode = false,
            enableMixedEnglish = mixedEnglishSwipeEnabled && !isPasswordSuspended && !isAsciiMode,
            cjkContext = cjkContext
        ) { res ->
            if (res.candidates.isNotEmpty()) {
                mainHandler.post {
                    onSwipeDecoded(res.candidates, traceSnapshot, adaptMeta)
                }
            }
        }
    }

    /** 外部模式接管（如语音录音）时，立即清空进行中的滑行轨迹与预览，防止残留误触。 */
    fun cancelActiveGesture() {
        resetTracking()
        overlayView?.clearTrail()
        onLivePreviewChanged?.invoke(null, false)
    }

    private fun resetTracking() {
        if (swiping) {
            swipeSeqId++
            engine.cancelPendingPreview()
        }
        tracking = false
        swiping = false
        swipeIsEnglish = false
        swipeCapsMode = MoranEnglishSwipeHelper.CAPS_NONE
        longPressLocked = false
        downTimeMs = 0L
        swipeStartTimeMs = 0L
        cancelArmed = false
        lastPreviewText = null
        lastPreviewAtMs = 0L
        activePointerId = MotionEvent.INVALID_POINTER_ID
        tapShiftActive = false
        tapShiftX = 0f
        tapShiftY = 0f
        tapRawKeyIdx = -1
        tapTargetKeyIdx = -1
        rawX.clear()
        rawY.clear()
        rawT.clear()
    }
}
